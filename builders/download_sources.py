#!/usr/bin/env python3
"""Download Route B source snapshots and prepare local builder layouts."""
import argparse
from pathlib import Path
import shutil
import zipfile

FAMILIES = 'beir mteb_r bright rteb miracl structir stark coreb shoprank'.split()
BEIR = 'arguana climate-fever dbpedia-entity fever fiqa hotpotqa nfcorpus nq quora scidocs scifact trec-covid webis-touche2020'.split()
MTEB_COPIES = 'AILA_casedocs AILA_statutes AppsRetrieval FreshStackRetrieval WikiSQLRetrieval legal_summarization'.split()
EMBEDDING_COPIES = 'ChatDoctor_HealthCareMagic DS1000 FinQA FinanceBench HC3Finance HumanEval LegalQuAD MBPP'.split()
LANGS = 'ar bn fa fi hi id ko sw te th yo zh'.split()


def plan(families):
    for family in families:
        if family == 'beir':
            for name in BEIR:
                for suffix in ('', '-qrels'):
                    yield f'BeIR/{name}{suffix}', f'beir/{name}{suffix}', None
        elif family == 'rteb':
            for name in MTEB_COPIES:
                yield f'mteb/{name}', f'rteb/mteb_{name}', None
            for name in EMBEDDING_COPIES:
                yield f'embedding-benchmark/{name}', f'rteb/{name}', None
            yield 'mteb/CUREv1', 'rteb/mteb_CUREv1', ['README.md', '*/all-*']
        elif family == 'miracl':
            yield 'miracl/miracl', 'miracl/topics', [p for lang in LANGS for p in (
                f'miracl-v1.0-{lang}/topics/*dev*', f'miracl-v1.0-{lang}/qrels/*dev*')]
            yield 'miracl/miracl-corpus', 'miracl/corpus', [f'miracl-corpus-v1.0-{lang}/*' for lang in LANGS]
        elif family == 'structir':
            yield 'vec-ai/struct-ir', 'struct-ir', None
            yield 'vec-ai/struct-ir-qrels', 'struct-ir-qrels', None
        elif family == 'stark':
            yield 'snap-stanford/stark', 'stark', ['qa/*', 'skb/amazon/*', 'skb/mag/*', 'skb/prime/processed.zip', 'README.md']
        elif family == 'coreb':
            # Keep the repo's release_v2603 directory under ROOT/coreb.
            yield 'hq-bench/CoREB', 'coreb', ['README.md', 'release_v2603/*']
        elif family == 'bright':
            yield 'xlangai/BRIGHT', 'bright', None
        elif family == 'shoprank':
            yield 'srpone/zoowork-shoprank-bench', 'shoprank', None
        # MTEB-R task sources are resolved by pinned mteb in the Qwen launcher.


def prepare(root, families):
    if 'structir' in families:
        qroot = root / 'struct-ir-qrels'
        files = sorted(qroot.rglob('*.qrels.test.jsonl'))
        if not files:
            raise FileNotFoundError(f'No Struct-IR test qrels in {qroot}')
        for source in files:
            target = root / 'struct-ir' / source.relative_to(qroot)
            if not target.with_name(target.name.replace('.qrels.test.jsonl', '.corpus.jsonl')).is_file():
                raise FileNotFoundError(f'No matching Struct-IR corpus for {source}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    if 'stark' in families:
        for archive in sorted((root / 'stark' / 'skb').rglob('processed.zip')):
            marker = archive.with_suffix('.extracted')
            stamp = f'{archive.stat().st_size}:{archive.stat().st_mtime_ns}'
            if marker.exists() and marker.read_text() == stamp:
                continue
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    dest = (archive.parent / info.filename).resolve()
                    if not dest.is_relative_to(archive.parent.resolve()):
                        raise ValueError(f'Unsafe ZIP member: {info.filename}')
                zf.extractall(archive.parent)
            marker.write_text(stamp)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--families', nargs='+', default=['all'], help='all or space/comma-separated family names')
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--cache_dir', help='HF cache root (hub snapshots use its hub/ directory)')
    ap.add_argument('--dry_run', action='store_true', help='Print downloads and preparation without importing HF or using the network')
    args = ap.parse_args()
    families = list(dict.fromkeys(' '.join(args.families).replace(',', ' ').split()))
    if families == ['all']:
        families = FAMILIES
    if set(families) - set(FAMILIES):
        ap.error(f'Unknown families: {set(families) - set(FAMILIES)}')
    downloads = list(plan(families))
    for repo, local, patterns in downloads:
        print(f'{repo} -> {args.src / local} allow_patterns={patterns or ["*"]}', flush=True)
        if not args.dry_run:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo, repo_type='dataset', local_dir=str(args.src / local),
                              cache_dir=str(Path(args.cache_dir) / 'hub') if args.cache_dir else None,
                              allow_patterns=patterns)
    if 'structir' in families:
        print('Prepare: copy Struct-IR test qrels alongside matching corpus files')
    if 'stark' in families:
        print('Prepare: extract STaRK skb/*/processed.zip beside each archive (resume via markers)')
    if 'mteb_r' in families:
        print('MTEB-R: task datasets downloaded by pinned MTEB via mteb_r_first_stage.sh')
    if not args.dry_run:
        prepare(args.src, families)
    print(f'{"Planned" if args.dry_run else "Completed"}: {len(downloads)} snapshots; families={",".join(families)}')


if __name__ == '__main__':
    main()
