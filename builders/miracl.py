#!/usr/bin/env python3
"""Exact, streaming MIRACL dev retrieval with the BEIR v5 encoding protocol.

Local inputs: <topics_dir>/<lang>/{queries,qrels}.jsonl and
<corpus_dir>/<lang>/corpus.jsonl (or ordered *.jsonl[.gz] shards).
A language directory itself is also accepted. Without local inputs, stream
miracl/miracl (dev) and miracl/miracl-corpus (train) from Hugging Face.
"""
import argparse
import gzip
import importlib.util
import json
import os
import re
from pathlib import Path
import tempfile
import time

import torch

LANGS = 'ar bn de en es fa fi fr hi id ja ko ru sw te th yo zh'.split()
INSTRUCTION = 'Given a question, retrieve Wikipedia passages that answer the question'
FIRST_STAGE = 'jina-embeddings-v5-text-small'

import common as _beir
from common import configure_cache, write_jsonl


def json_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def language_dir(root, lang):
    root = Path(root)
    return root / lang if (root / lang).is_dir() else root


def load_topics(lang, topics_dir=None, miracl_root=None, stats=None):
    queries, qrels = {}, {}
    if miracl_root:
        root = Path(miracl_root) / f'miracl-v1.0-{lang}'
        with open(root / 'topics' / f'topics.miracl-v1.0-{lang}-dev.tsv', encoding='utf-8') as f:
            for line in f:
                qid, query = line.rstrip('\n').split('\t', 1)
                queries[qid] = query
        with open(root / 'qrels' / f'qrels.miracl-v1.0-{lang}-dev.tsv', encoding='utf-8') as f:
            for line in f:
                qid, _, docid, rel = line.split()
                if float(rel) > 0:
                    qrels.setdefault(qid, {})[docid] = float(rel)
    elif topics_dir:
        root = language_dir(topics_dir, lang)
        for r in json_rows(root / 'queries.jsonl'):
            queries[str(r['qid'])] = r['query']
        for r in json_rows(root / 'qrels.jsonl'):
            if float(r['score']) > 0:
                qrels.setdefault(str(r['qid']), {})[str(r['doc_id'])] = float(r['score'])
    else:
        from datasets import load_dataset
        for r in load_dataset('miracl/miracl', lang, split='dev', streaming=True):
            qid = str(r['query_id'])
            queries[qid] = r['query']
            for p in r['positive_passages']:
                qrels.setdefault(qid, {})[str(p['docid'])] = 1
    dropped = sum(not qrels.get(q) for q in queries)
    if stats is not None:
        stats['n_queries_dropped_no_relevant_qrel'] = dropped
    queries = {q: text for q, text in queries.items() if qrels.get(q)}
    if not queries:
        raise ValueError('No dev queries found')
    return queries, {q: qrels.get(q, {}) for q in queries}


def corpus_rows(lang, corpus_dir=None, corpus_root=None):
    if corpus_dir or corpus_root:
        root = (Path(corpus_root) / f'miracl-corpus-v1.0-{lang}' if corpus_root
                else language_dir(corpus_dir, lang))
        files = sorted([*root.glob('*.jsonl'), *root.glob('*.jsonl.gz')],
                       key=lambda p: [int(x) if x.isdigit() else x
                                      for x in re.split(r'(\d+)', p.name)])
        if not files:
            raise FileNotFoundError(f'No corpus JSONL files in {root}')
        for path in files:
            yield from json_rows(path)
    else:
        from datasets import load_dataset
        yield from load_dataset('miracl/miracl-corpus', lang, split='train', streaming=True)


def document(row):
    return str(row.get('docid', row.get('doc_id'))), (row.get('title') or '') + ' ' + (row.get('text') or '')


def assigned_rows(rows, shard, num_shards):
    if num_shards < 1 or not 0 <= shard < num_shards:
        raise ValueError('Require num_shards > 0 and 0 <= shard < num_shards')
    for index, row in enumerate(rows):
        if index % num_shards == shard:
            yield row


def atomic_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        torch.save(data, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


class V5Embedder:
    def __init__(self, model, batch, max_length):
        self.model = _beir.load_model(model, v5=True)
        self.batch = batch
        self.max_length = max_length
        self.device = torch.device('cuda')

    def __call__(self, texts, query=False):
        return _beir.embed(self.model, texts, 'retrieval', self.batch,
                           512 if query else self.max_length, 'query' if query else 'document')


def queries_step(args, embedder=None):
    path = Path(args.work) / args.lang / 'queries.pt'
    if path.exists():
        print(f'Skip existing {path}', flush=True)
        return path
    stats = {}
    queries, qrels = load_topics(args.lang, args.topics_dir, getattr(args, 'miracl_root', None), stats)
    qids = sorted(queries)
    embedder = embedder or V5Embedder(args.model, args.batch, args.max_length)
    embeddings = embedder([queries[q] for q in qids], query=True)
    atomic_save(dict(qids=qids, queries=queries, qrels=qrels, embeddings=embeddings.cpu(),
                     model=args.model, lang=args.lang, **stats), path)
    return path


def topk_indices(scores, indices, depth):
    """Tensor-only selection; resolve boundary ties before discarding rows."""
    scores = scores.float()
    k = min(depth, scores.shape[1])
    if not k:
        return scores[:, :0], indices[:, :0]
    threshold = torch.topk(scores, k, dim=1).values[:, -1:]
    # Better scores must survive; boundary ties prefer the lowest row index.
    limit = torch.iinfo(torch.int64).max
    priority = torch.where(scores > threshold, -1, indices)
    priority = priority.masked_fill(scores < threshold, limit)
    selected = torch.topk(priority, k, dim=1, largest=False).indices
    kept, rows = scores.gather(1, selected), indices.gather(1, selected)
    order = torch.argsort(rows, dim=1, stable=True)
    kept, rows = kept.gather(1, order), rows.gather(1, order)
    order = torch.argsort(kept, dim=1, descending=True, stable=True)
    return kept.gather(1, order), rows.gather(1, order)


def topk_rows(scores, docids, depth):
    """Merge shard candidates using score descending, docid ascending."""
    vocabulary = sorted({d for row in docids for d in row})
    ranks = {d: i for i, d in enumerate(vocabulary)}
    indices = torch.tensor([[ranks[d] for d in row] for row in docids],
                           device=scores.device, dtype=torch.int64)
    kept, indices = topk_indices(scores, indices, depth)
    return kept, [[vocabulary[i] for i in row] for row in indices.cpu().tolist()]


def shard_path(args, shard):
    return Path(args.work) / args.lang / f'shard_{shard}_of_{args.num_shards}.pt'


@torch.no_grad()
def shard_step(args, embedder=None):
    path = shard_path(args, args.shard)
    if path.exists():
        print(f'Skip existing {path}', flush=True)
        return path
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError('Invalid shard assignment')
    block_size = getattr(args, 'block', 32768)
    if block_size < 1:
        raise ValueError('block must be positive')
    saved = read_checkpoint(Path(args.work) / args.lang / 'queries.pt')
    if saved['model'] != args.model:
        raise ValueError('Query checkpoint model differs from --model')
    embedder = embedder or V5Embedder(args.model, args.batch, args.max_length)
    Q = saved['embeddings'].to(embedder.device).float()
    scores = torch.empty((len(Q), 0), device=Q.device, dtype=torch.float32)
    indices = torch.empty((len(Q), 0), device=Q.device, dtype=torch.int64)
    docids = []
    block, offsets, count = [], [], 0
    started = time.perf_counter()

    def consume(block, offsets, scores, indices):
        D = embedder(block).to(Q.device).float()
        block_indices = torch.tensor(offsets, device=Q.device, dtype=torch.int64)
        chunks, out_indices = [], []
        for start in range(0, len(Q), 256):
            end = start + 256
            combined = torch.cat((scores[start:end], Q[start:end] @ D.T), dim=1)
            rows = torch.cat((indices[start:end], block_indices.expand(len(combined), -1)), dim=1)
            sc, ix = topk_indices(combined, rows, args.depth)
            chunks.append(sc)
            out_indices.append(ix)
        result = torch.cat(chunks), torch.cat(out_indices)
        # Include completed GPU work in the cumulative throughput.
        if Q.device.type == 'cuda':
            torch.cuda.synchronize(Q.device)
        elapsed = time.perf_counter() - started
        print(f'{args.lang} shard {args.shard}: {count} rows, '
              f'{count / elapsed:.1f} rows/s cumulative', flush=True)
        return result

    for local_index, row in enumerate(assigned_rows(corpus_rows(args.lang, args.corpus_dir,
                             getattr(args, 'corpus_root', None)), args.shard, args.num_shards)):
        did, text = document(row)
        docids.append(did)
        block.append(text)
        offsets.append(args.shard + local_index * args.num_shards)
        count += 1
        if len(block) == block_size:
            scores, indices = consume(block, offsets, scores, indices)
            block, offsets = [], []
    if block:
        scores, indices = consume(block, offsets, scores, indices)
    ids = [[docids[(i - args.shard) // args.num_shards] for i in row]
           for row in indices.cpu().tolist()]
    # Only completed shards are checkpoints; interrupted shards restart in full.
    atomic_save(dict(qids=saved['qids'], scores=scores.cpu(), docids=ids, n_corpus=count,
                     shard=args.shard, num_shards=args.num_shards, depth=args.depth,
                     model=args.model, max_length=args.max_length), path)
    return path




def merge_step(args):
    paths = [shard_path(args, i) for i in range(args.num_shards)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing shards: ' + ', '.join(missing))
    saved = read_checkpoint(Path(args.work) / args.lang / 'queries.pt')
    qids = saved['qids']
    scores = torch.empty((len(qids), 0), dtype=torch.float32)
    ids = [[] for _ in qids]
    total = 0
    for i, path in enumerate(paths):
        part = read_checkpoint(path)
        expected = dict(qids=qids, shard=i, num_shards=args.num_shards,
                        model=args.model, max_length=args.max_length)
        if any(part.get(k) != v for k, v in expected.items()) or part['depth'] < args.depth:
            raise ValueError(f'Incompatible shard: {path}')
        scores, ids = topk_rows(torch.cat((scores, part['scores']), dim=1),
                               [a + b for a, b in zip(ids, part['docids'])], args.depth)
        total += part['n_corpus']
    run = {q: sorted(zip(ds, sc), key=lambda hit: (-hit[1], hit[0]))
           for q, ds, sc in zip(qids, ids, scores.tolist())}
    candidates = {d for hits in run.values() for d, _ in hits}
    out = Path(args.out) / args.lang
    out.mkdir(parents=True, exist_ok=True)
    # Re-stream the corpus: keep only a set of candidate IDs, never corpus text/embeddings.
    remaining = set(candidates)
    def candidate_rows():
        for row in corpus_rows(args.lang, args.corpus_dir, getattr(args, 'corpus_root', None)):
            did, text = document(row)
            if did in remaining:
                remaining.remove(did)
                yield dict(doc_id=did, text=text)
    write_jsonl(out / 'corpus.jsonl', candidate_rows())
    if remaining:
        raise ValueError(f'{len(remaining)} candidate documents missing from corpus')
    write_jsonl(out / 'queries.jsonl', (dict(qid=q, query=saved['queries'][q]) for q in qids))
    write_jsonl(out / 'qrels.jsonl', (dict(qid=q, doc_id=d, score=g)
                for q in qids for d, g in saved['qrels'][q].items() if g > 0))
    with open(out / 'run.trec', 'w', encoding='utf-8') as f:
        for q in qids:
            for rank, (d, score) in enumerate(run[q], 1):
                f.write(f'{q} Q0 {d} {rank} {score:.9g} jinaembv5s\n')
    ndcg = sum(_beir.ndcg10([d for d, _ in run[q]], saved['qrels'][q]) for q in qids) / len(qids)
    recall = sum(len({d for d, _ in run[q][:100]} & set(saved['qrels'][q])) /
                 len(saved['qrels'][q]) if saved['qrels'][q] else 0 for q in qids) / len(qids)
    meta = dict(instruction=INSTRUCTION, task=f'MIRACL_{args.lang}', lang=args.lang,
                split='dev', first_stage=FIRST_STAGE, depth=args.depth, n_queries=len(qids),
                n_corpus=len(candidates), n_corpus_total=total,
                n_queries_dropped_no_relevant_qrel=saved.get('n_queries_dropped_no_relevant_qrel', 0),
                tie_breaking='Within shard: score desc, corpus row index asc; merge: score desc, docid asc',
                document_text='title + " " + text (empty string for missing fields; no stripping)',
                query_task='retrieval', doc_task='retrieval', query_prompt='Query: ',
                doc_prompt='Document: ', query_max_length=512, max_length=args.max_length,
                first_stage_metrics={'ndcg@10': ndcg, 'recall@100': recall})
    with open(out / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f'{args.lang}: first-stage nDCG@10 {100 * ndcg:.2f}, recall@100 {100 * recall:.2f} -> {out}', flush=True)
    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--step', choices=['queries', 'shard', 'merge'], required=True)
    ap.add_argument('--lang', choices=LANGS, required=True)
    ap.add_argument('--model', default='jinaai/jina-embeddings-v5-text-small')
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--depth', type=int, default=100)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--block', type=int, default=32768,
                    help='Shard rows per length-sorted embedding call (default: 32768)')
    ap.add_argument('--max_length', type=int, default=1024)
    ap.add_argument('--miracl_root')
    ap.add_argument('--corpus_root')
    ap.add_argument('--corpus_dir')
    ap.add_argument('--topics_dir')
    ap.add_argument("--cache_dir", help="Hugging Face cache directory")
    ap.add_argument('--src', help='Local root with topics/<lang> and corpus/<lang>')
    args = ap.parse_args(argv)
    configure_cache(args.cache_dir)
    if args.src:
        args.topics_dir = args.topics_dir or str(Path(args.src) / 'topics')
        args.corpus_dir = args.corpus_dir or str(Path(args.src) / 'corpus')
    if min(args.depth, args.batch, args.block, args.max_length, args.num_shards) < 1:
        ap.error('depth, batch, block, max_length and num_shards must be positive')
    if not 0 <= args.shard < args.num_shards:
        ap.error('shard must be in [0, num_shards)')
    return {'queries': queries_step, 'shard': shard_step, 'merge': merge_step}[args.step](args)


if __name__ == '__main__':
    main()
