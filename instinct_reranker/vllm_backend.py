"""Optional stock vLLM scorer; no patched server or filtered yes/no softmax.

Each label is appended to the prompt and its prompt logprob read at that
position: exactly the next-token distribution after the original prompt.
This is the portable stock readout in eval_general_rerank.py:605-624. It costs
one prefix-sharing request per label, but never loses labels outside top-k.
"""
import math

from .scorer import DEFAULT, DEFAULT_MODEL, InstinctReranker, yes_no_ids


def _lse(values):
    maximum = max(values)
    return maximum + math.log(sum(math.exp(x - maximum) for x in values))


class VLLMInstinctReranker(InstinctReranker):
    def __init__(self, model_id=DEFAULT_MODEL, device=None, dtype="bfloat16",
                 max_doc_tokens=2048, batch_size=16, **engine_kwargs):
        from vllm import LLM, SamplingParams

        self.model_id = model_id
        self._configure(max_doc_tokens, batch_size)
        if device is not None:
            raise ValueError("Select vLLM GPUs with CUDA_VISIBLE_DEVICES")
        self.engine = LLM(model=model_id, dtype=str(dtype).removeprefix("torch."),
                          **engine_kwargs)
        self.tokenizer = self.engine.get_tokenizer()
        self.yes_ids, self.no_ids = yes_no_ids(self.tokenizer)
        self.params = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0)

    def score(self, query, docs, instruction=DEFAULT):
        prompts = self._prompts(query, docs, instruction)
        out = [0.0] * len(prompts)
        labels = self.yes_ids + self.no_ids
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            token_prompts = [self.tokenizer.encode(prompts[i], add_special_tokens=False) for i in chunk]
            requests = [{"prompt_token_ids": p + [label]} for p in token_prompts for label in labels]
            results = self.engine.generate(requests, self.params, use_tqdm=False)
            if len(results) != len(requests):
                raise RuntimeError("vLLM returned an incomplete batch")
            for j, i in enumerate(chunk):
                logp = []
                for k, label in enumerate(labels):
                    row = results[j * len(labels) + k].prompt_logprobs[-1]
                    if row is None or label not in row or not math.isfinite(row[label].logprob):
                        raise RuntimeError("vLLM omitted the appended label logprob")
                    logp.append(row[label].logprob)
                delta = _lse(logp[:len(self.yes_ids)]) - _lse(logp[len(self.yes_ids):])
                out[i] = (1 / (1 + math.exp(-delta)) if delta >= 0 else
                          math.exp(delta) / (1 + math.exp(delta)))
        return out
