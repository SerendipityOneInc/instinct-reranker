import io
import json
import math
from pathlib import Path
import tarfile

import pytest

from instinct_reranker.scorer import SYSTEM, build_prompt, prompt_messages, truncate, yes_no_ids
from eval.download import safe_extract, selected_rows
from eval.make_table import aggregate, markdown
from eval.metrics import evaluate, query_metrics, load_run
from eval.run_rerank import load_data, rerank, resolve_family
from eval.shoprank import score as shop_score


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_reference_prompt():
    expected_system = ('Judge whether the Document meets the requirements based on the Query and '
                       'the Instruct provided. Note that the answer can only be "yes" or "no".')
    assert SYSTEM == expected_system
    assert prompt_messages("q", "d", "i") == [
        {"role": "system", "content": expected_system},
        {"role": "user", "content": "<Instruct>: i\n<Query>: q\n<Document>: d"}]

    class Renderer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<assistant>"
    assert build_prompt(Renderer(), "q", "d", "i") == (
        f"<|im_start|>system\n{expected_system}<|im_end|>\n"
        "<|im_start|>user\n<Instruct>: i\n<Query>: q\n<Document>: d<|im_end|>\n<assistant>")


def test_truncation_preserves_uncut_string():
    class Tokenizer:
        def encode(self, text, **kwargs):
            assert kwargs == {"add_special_tokens": False}
            return list(range(len(text)))
        def decode(self, ids):
            return "decoded:" + str(len(ids))
    assert truncate(Tokenizer(), "abc", 3) == "abc"
    assert truncate(Tokenizer(), "abcd", 3) == "decoded:3"


def test_yes_no_includes_case_and_space():
    words = ["yes", " yes", "Yes", " Yes", "no", " no", "No", " No"]
    class Tokenizer:
        def encode(self, text, **kwargs):
            return [words.index(text)]
    assert yes_no_ids(Tokenizer()) == ([0, 1, 2, 3], [4, 5, 6, 7])


def test_graded_ndcg_and_empty_policy():
    rel = {"a": 3, "b": 1}
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert query_metrics(["b", "a"], rel) == pytest.approx({"ndcg@10": expected, "recall@5": 1, "hit@1": 1, "hit@5": 1, "mrr": 1})
    assert query_metrics(["b", "b", "a"], rel)["ndcg@10"] == pytest.approx(
        (1 + 1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3)))
    run = {"q": ["b", "a"], "empty": [], "no_gold": ["x"]}
    metrics, _ = evaluate(run, {"q": rel, "empty": rel})
    assert metrics["n_queries"] == 1
    metrics, _ = evaluate(run, {"q": rel, "empty": rel}, include_empty=True)
    assert metrics["ndcg@10"] == pytest.approx(100 * expected / 3)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "set/../../escape", "C:/escape", "set\\escape"])
def test_safe_extract_rejects_paths(tmp_path, name):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        member = tarfile.TarInfo(name)
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    data.seek(0)
    with tarfile.open(fileobj=data) as archive, pytest.raises(ValueError):
        safe_extract(archive, tmp_path)


def test_safe_extract_rejects_links_and_extracts_files(tmp_path):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        member = tarfile.TarInfo("set/file")
        member.size = 2
        archive.addfile(member, io.BytesIO(b"ok"))
    data.seek(0)
    with tarfile.open(fileobj=data, mode="r|") as archive:
        safe_extract(archive, tmp_path, "set")
    assert (tmp_path / "set/file").read_bytes() == b"ok"
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        member = tarfile.TarInfo("set/link")
        member.type = tarfile.SYMTYPE
        member.linkname = "../../escape"
        archive.addfile(member)
    data.seek(0)
    with tarfile.open(fileobj=data) as archive, pytest.raises(ValueError):
        safe_extract(archive, tmp_path)


def test_manifest_filters():
    rows = [{"family": "beir", "set": "nq"}, {"family": "bright", "set": "biology"}]
    assert selected_rows(rows, ["beir"], ["beir/nq"]) == rows[:1]
    with pytest.raises(ValueError):
        selected_rows(rows, ["missing"])


def test_table_equal_set_means_and_official_columns(tmp_path):
    families = {"beir": ["a", "b"], "stark": ["prime"], "shoprank": ["preference_structured"]}
    for family, sets in families.items():
        for i, name in enumerate(sets):
            path = tmp_path / family / name
            path.mkdir(parents=True)
            (path / "metrics.json").write_text(json.dumps(
                {"ndcg@10": 20 + 60 * i, "hit@1": 70, "acc": 90, "n_queries": 1 + i * 999}))
    result, missing = aggregate(tmp_path, families)
    assert not missing
    assert result == {"beir": 50, "stark": 70, "shoprank": 90}
    assert "Δ run − paper" in markdown(result, paper_row="ours-0.8b")
    (tmp_path / "beir/b/metrics.json").unlink()
    result, missing = aggregate(tmp_path, families)
    assert result["beir"] is None
    assert missing == ["beir/b"]


def test_pool_order_exclusions_rendering_and_rerank(tmp_path):
    data = tmp_path / "beir/toy"
    data.mkdir(parents=True)
    write_jsonl(data / "queries.jsonl", [{"qid": "q", "query": "query", "exclude": ["exclude"]}])
    write_jsonl(data / "corpus.jsonl", [{"doc_id": d, "title": "title", "text": d}
                                       for d in ("q", "a", "b b", "exclude")])
    write_jsonl(data / "qrels.jsonl", [{"qid": "q", "doc_id": "a", "score": 3}])
    (data / "meta.json").write_text(json.dumps({"instruction": {"query": "task", "passage": "unused"}}))
    (data / "run.trec").write_text("q Q0 a 5 2 tag\nq Q0 b%20b 1 3 tag\nq Q0 a 6 1 tag\nq Q0 exclude 2 4 tag\nq Q0 q 3 0 tag\n")
    queries, corpus, first, instruction, _ = load_data(data)
    assert first["q"] == ["b b", "a", "q"]  # identical ids are not globally dropped
    assert corpus["a"] == "a"
    assert instruction == "task"
    assert load_data(data, depth=1)[2]["q"] == ["b b"]
    class Scorer:
        max_doc_tokens = 2048
        def score(self, query, docs, instruction):
            assert docs == ["b b", "a", "q"]
            return [0.5, 0.5, 0.1]
    out = tmp_path / "out"
    result = rerank(data, out, Scorer(), family="beir")
    assert result["ndcg@10"] == pytest.approx(100 / math.log2(3))
    assert (out / "run.trec").read_text().splitlines()[0] == "q Q0 b%20b 1 3 instinct"
    meta = {"instruction": "task", "ignore_identical_ids": True}
    (data / "meta.json").write_text(json.dumps(meta))
    assert load_data(data)[2]["q"] == ["b b", "a", "q"]


def test_shoprank_ties_missing_and_slices(tmp_path):
    write_jsonl(tmp_path / "pairs.jsonl", [
        {"qid": "q", "preferred": "a", "rejected": "b", "tier": "easy"},
        {"qid": "q", "preferred": "b", "rejected": "b", "tier": "easy"},
        {"qid": "z", "preferred": "missing", "rejected": "b"}])
    write_jsonl(tmp_path / "scores.jsonl", [{"qid": "q", "candidates": [["a", 0.8], ["b", 0.2]]}])
    result = shop_score(tmp_path, tmp_path / "scores.jsonl", bootstrap=0)
    assert result["acc"] == pytest.approx(100 / 3)
    assert result["missing"] == 1
    assert result["tier"] == {"easy": 50}


def test_score_interfaces_and_stock_vllm_readout():
    from types import SimpleNamespace
    from instinct_reranker.vllm_backend import VLLMInstinctReranker

    # Exercise the portable readout without importing vLLM or loading a model.
    scorer = object.__new__(VLLMInstinctReranker)
    scorer.batch_size = 2
    scorer.yes_ids, scorer.no_ids = [1, 2], [3, 4]
    scorer.params = object()
    scorer._prompts = lambda query, docs, instruction: list(docs)
    class Tokenizer:
        def encode(self, prompt, **kwargs):
            return [10] * len(prompt)
    class Engine:
        def generate(self, requests, params, use_tqdm):
            assert len(requests) == 8
            # yes mass=0.3, no mass=0.1 -> P(yes)=0.75, irrespective
            # of the remaining vocabulary's probability mass.
            probs = {1: 0.1, 2: 0.2, 3: 0.05, 4: 0.05}
            return [SimpleNamespace(prompt_logprobs=[None, {
                r["prompt_token_ids"][-1]: SimpleNamespace(
                    logprob=math.log(probs[r["prompt_token_ids"][-1]]))}]) for r in requests]
    scorer.tokenizer, scorer.engine = Tokenizer(), Engine()
    assert scorer.score("q", ["long document", "s"]) == pytest.approx([0.75, 0.75])
    assert scorer.rerank("q", ["a", "b"], top_k=1) == [(0, pytest.approx(0.75))]
    threshold = scorer.score("q", ["a", "b"])[0]
    assert scorer.decide("q", ["a", "b"], threshold=threshold) == [0, 1]
    assert scorer.score("q", []) == []


def test_full_paper_aggregation_avg_and_deltas(tmp_path):
    from eval.families import FAMILIES
    from eval.paper import ROWS
    for (family, sets), value in zip(FAMILIES.items(), ROWS["ours-0.8b"]):
        for name in sets:
            path = tmp_path / family / name
            path.mkdir(parents=True)
            (path / "metrics.json").write_text(json.dumps({
                "ndcg@10": value, "hit@1": value, "acc": value, "scale": "percent", "split": "all"}))
    result, missing = aggregate(tmp_path)
    assert missing == []
    table = markdown(result, "sample", "ours-0.8b")
    assert "| sample | 63.14 |" in table
    assert table.splitlines()[-1].count("+0.00") == 10


def test_family_required_or_meta(tmp_path):
    data = tmp_path / "beir" / "toy"
    data.mkdir(parents=True)
    with pytest.raises(ValueError, match="Provide --family"):
        resolve_family(data)
    (data / "meta.json").write_text(json.dumps({"family": "structir"}))
    assert resolve_family(data) == "structir"
    assert resolve_family(data, "shoprank") == "shoprank"
    (data / "meta.json").write_text(json.dumps({"family": "unknown"}))
    with pytest.raises(ValueError, match="Provide --family"):
        resolve_family(data)


def test_domain_serialized_ids_and_extra_metrics(tmp_path):
    write_jsonl(tmp_path / "queries.jsonl", [{"qid": "q", "query": "query"}])
    write_jsonl(tmp_path / "corpus.jsonl", [{"doc_id": "a b", "text": " text "}])
    write_jsonl(tmp_path / "qrels.jsonl", [{"qid": "q", "doc_id": "a b", "score": 1}])
    (tmp_path / "run.trec").write_text("q Q0 a%20b 1 1 tag\n")
    class Scorer:
        max_doc_tokens = 2048
        def score(self, query, docs, instruction):
            assert docs == [" text "]
            return [0.9]
    out = tmp_path / "out"
    result = rerank(tmp_path, out, Scorer(), family="rteb")
    assert load_run(out / "run.trec") == {"q": ["a%20b"]}
    for metric in ("ndcg@10", "recall@5", "hit@1", "hit@5", "mrr"):
        assert result[metric] == 0
    assert query_metrics(["x", "a", "a"], {"a": 1})["mrr"] == 0.5
    assert query_metrics(["x", "a", "a"], {"a": 1})["recall@5"] == 1


def test_hf_sigmoid_preserves_large_margin_order():
    from types import SimpleNamespace
    import torch
    from instinct_reranker.scorer import InstinctReranker

    scorer = object.__new__(InstinctReranker)
    scorer.batch_size = 2
    scorer.yes_ids, scorer.no_ids = [0], [1]
    scorer._prompts = lambda query, docs, instruction: list(docs)
    class Encoding(dict):
        def to(self, device):
            return self
    scorer.tokenizer = lambda *args, **kwargs: Encoding()
    class Model:
        device = "cpu"
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[18., 0.]], [[20., 0.]]]))
    scorer.model = Model()
    scores = scorer.score("q", ["a", "b"])
    assert scores[0] < scores[1] < 1.0
    assert scores == pytest.approx([1 / (1 + math.exp(-18)), 1 / (1 + math.exp(-20))], abs=1e-15)
