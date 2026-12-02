"""HF pointwise P(yes | yes or no) scoring for merged Instinct checkpoints."""

DEFAULT = "Given a web search query, retrieve relevant passages that answer the query"
DEFAULT_MODEL = "srpone/zoowork-instinct-reranker-0.8b"
# eval_general_rerank.py:122-123 (POINT_SYSTEM), 357-368 and 385-393 (chat).
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and '
          'the Instruct provided. Note that the answer can only be "yes" or "no".')


def prompt_messages(query, document, instruction=DEFAULT):
    """Pure, tokenizer-free construction of the reference's two chat turns."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content":
             f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"}]


def build_prompt(tokenizer, query, document, instruction=DEFAULT):
    return tokenizer.apply_chat_template(
        prompt_messages(query, document, instruction), tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def truncate(tokenizer, text, limit):
    # eval_general_rerank.py:333-351: preserve the original string unless cut.
    ids = tokenizer.encode(text, add_special_tokens=False)
    return text if len(ids) <= limit else tokenizer.decode(ids[:limit])


def yes_no_ids(tokenizer):
    # eval_general_rerank.py:469-487: both cases, with/without a leading space.
    groups = {}
    for word in ("yes", "Yes", "no", "No"):
        ids = {enc[0] for text in (word, " " + word)
               for enc in [tokenizer.encode(text, add_special_tokens=False)] if len(enc) == 1}
        if not ids:
            raise ValueError(f"Cannot map {word!r} to a single token")
        groups[word] = ids
    return sorted(groups["yes"] | groups["Yes"]), sorted(groups["no"] | groups["No"])


class InstinctReranker:
    """Score text documents, preserving input order. dtype accepts a torch dtype or name.

    device defaults to CUDA when available, otherwise CPU. No model downloads happen
    on import. Each query and document is separately truncated before chat rendering.
    """

    def __init__(self, model_id=DEFAULT_MODEL, device=None, dtype="bfloat16",
                 max_doc_tokens=2048, batch_size=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self._configure(max_doc_tokens, batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.yes_ids, self.no_ids = yes_no_ids(self.tokenizer)
        dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    def _configure(self, max_doc_tokens, batch_size):
        if max_doc_tokens < 1 or batch_size < 1:
            raise ValueError("max_doc_tokens and batch_size must be positive")
        self.max_doc_tokens, self.batch_size = max_doc_tokens, batch_size

    def _prompts(self, query, docs, instruction):
        query = truncate(self.tokenizer, query, 2048)
        return [build_prompt(self.tokenizer, query,
                             truncate(self.tokenizer, doc, self.max_doc_tokens), instruction)
                for doc in docs]

    def score(self, query, docs, instruction=DEFAULT):
        """Return P(yes), one float per document; empty input returns an empty list."""
        import torch

        prompts = self._prompts(query, docs, instruction)
        out = [0.0] * len(prompts)
        # eval_general_rerank.py:508-536: left padding, last-position readout,
        # length-sorted batches. 763-771: sigmoid(lse(yes) - lse(no)).
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                chunk = order[start:start + self.batch_size]
                enc = self.tokenizer([prompts[i] for i in chunk], return_tensors="pt",
                                     padding=True, add_special_tokens=False).to(self.model.device)
                logits = self.model(**enc).logits[:, -1, :].float()
                logp = logits.log_softmax(-1)
                yes = logp[:, self.yes_ids].logsumexp(-1)
                no = logp[:, self.no_ids].logsumexp(-1)
                for i, value in zip(chunk, torch.sigmoid((yes - no).double()).tolist()):
                    out[i] = value
        return out

    def rerank(self, query, docs, instruction=DEFAULT, top_k=None):
        """Return (input index, score), descending; ties retain input order."""
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be nonnegative")
        ranked = sorted(enumerate(self.score(query, docs, instruction)), key=lambda row: -row[1])
        return ranked if top_k is None else ranked[:top_k]

    def decide(self, query, docs, instruction=DEFAULT, threshold=0.5):
        """Return retained input indices in input order, including threshold ties."""
        return [i for i, value in enumerate(self.score(query, docs, instruction)) if value >= threshold]
