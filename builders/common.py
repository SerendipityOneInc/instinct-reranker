"""Shared reference IO and Jina v5 encoding; CUDA and remote model code required.

The model's retrieval encode API applies Query: / Document: prompts and last-token
pooling. Keep float32 normalization followed by fp16 storage, including BEIR's
fp16 matmul versus MIRACL's explicit fp32 matmul. Do not substitute mean pooling.
"""
import gzip
import json
import math
import os
from pathlib import Path

def configure_cache(cache_dir):
    if cache_dir:
        os.environ["HF_HOME"] = str(Path(cache_dir).resolve())
        os.environ["HF_HUB_CACHE"] = str(Path(cache_dir).resolve() / "hub")
        os.environ["HF_DATASETS_CACHE"] = str(Path(cache_dir).resolve() / "datasets")

def ndcg10(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
    return dcg / idcg if idcg else 0.0

def embed(model, texts, task, batch, max_length, prompt_name=None):
    import torch

    with torch.no_grad():
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # length-sorted batches
        out = torch.empty(len(texts), model.config.hidden_size, dtype=torch.float16, device="cuda")
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            if prompt_name:  # jina-embeddings-v5: encode(texts, task, prompt_name, max_length) -> normalised tensor
                e = model.encode([texts[i] for i in idx], task=task, prompt_name=prompt_name, max_length=max_length)
                e = torch.stack(list(e)) if isinstance(e, (list, tuple)) else e
            else:
                e = model.encode([texts[i] for i in idx], task=task, batch_size=len(idx), max_length=max_length,
                                 convert_to_tensor=True, show_progress_bar=False)
            out[torch.tensor(idx, device="cuda")] = torch.nn.functional.normalize(e.float().cuda(), dim=-1).half()
            if (s // batch) % 200 == 0:
                print(f"  {task}: {s + len(idx)}/{len(texts)}", flush=True)
        return out

def load_model(model_path, v5=True):
    """Load the BEIR embedder, including the v5 PEFT/AWQ compatibility workaround."""
    import torch
    from transformers import AutoModel

    if v5:  # v5 loads its task adapters with peft, whose LoRA dispatch imports autoawq -- broken against the
        # transformers in reranker_training_v2.sif (PytorchGELUTanh removed); AWQ is not used here
        try:
            import peft.tuners.lora.awq as peft_awq
            peft_awq.is_auto_awq_available = lambda: False
        except ImportError:
            pass
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    return model

def jl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def doc_text(r):
    title, text = (r.get("title") or "").strip(), (r.get("text") or "").strip()
    return f"{title} {text}".strip()

def embed_budget(model, texts, prompt_name, max_length, token_budget):
    """jina-embeddings-v5 encode(), length-sorted batches of at most token_budget (estimated) tokens."""
    import torch

    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out = torch.empty(len(texts), model.config.hidden_size, dtype=torch.float16, device="cuda")
    s, nb = 0, 0
    while s < len(order):
        est = min(max_length, len(texts[order[s]]) // 3 + 8)  # ~3 chars per token: an overestimate for prose
        n = max(1, min(512, token_budget // max(est, 1)))
        idx = order[s:s + n]
        with torch.no_grad():
            e = model.encode([texts[i] for i in idx], task="retrieval", prompt_name=prompt_name, max_length=max_length)
        e = torch.stack(list(e)) if isinstance(e, (list, tuple)) else e
        out[torch.tensor(idx, device="cuda")] = torch.nn.functional.normalize(e.float().cuda(), dim=-1).half()
        s += len(idx)
        nb += 1
        if nb % 200 == 0:
            print(f"  {prompt_name}: {s}/{len(texts)}", flush=True)
    return out

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_json(path, value):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)

def query_metrics(ranked, rel):
    """Diagnostic metrics only; nDCG uses the refs' linear graded gain."""
    hits = [i + 1 for i, d in enumerate(ranked) if d in rel]
    return {"ndcg@10": ndcg10(ranked, rel),
            "recall@5": len(set(ranked[:5]) & set(rel)) / len(rel) if rel else 0,
            "hit@1": float(bool(hits and hits[0] == 1)),
            "hit@5": float(bool(hits and hits[0] <= 5)),
            "mrr": 1 / hits[0] if hits else 0}
