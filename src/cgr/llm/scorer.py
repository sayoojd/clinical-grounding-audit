from __future__ import annotations

import gc
import os
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_HF_HOME = os.environ.get("CGR_MODELS_DIR", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)


@dataclass
class ScorerConfig:
    model_id: str
    labels: list[str]
    verbalizers: list[str] | None = None
    dtype: str = "bfloat16"
    device_map: str | dict = "auto"
    max_input_tokens: int = 8192
    batch_size: int = 8
    template: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str | None = None
    use_chat_template: bool = True
    enable_thinking: bool = False
    system_prompt: str | None = None


DEFAULT_TEMPLATE = """You are assisting a clinical research study. You are given an \
excerpt from a mental-health assessment and a structured reasoning trace produced \
over a clinical knowledge base.

--- ASSESSMENT EXCERPT ---
{context}

--- REASONING TRACE ---
{trace}

--- TASK ---
Based on the excerpt and the reasoning trace above, give the single most appropriate \
label from: {labels}

Answer with exactly one label and nothing else.
Answer:"""


class HFLabelScorer:
    def __init__(self, cfg: ScorerConfig) -> None:
        self.cfg = cfg
        self.labels = list(cfg.labels)
        self.verbalizers = list(cfg.verbalizers or cfg.labels)
        if len(self.verbalizers) != len(self.labels):
            raise ValueError("verbalizers and labels must be the same length")
        self.template = cfg.template or DEFAULT_TEMPLATE

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_id, trust_remote_code=cfg.trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        kw = {
            "torch_dtype": getattr(torch, cfg.dtype),
            "device_map": cfg.device_map,
            "trust_remote_code": cfg.trust_remote_code,
        }
        if cfg.attn_implementation:
            kw["attn_implementation"] = cfg.attn_implementation
        from . import p2p_guard
        self.cross_gpu_copies_staged = p2p_guard.guard_if_needed()
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kw)
        self.model.eval()
        self.n_devices = len({d for d in (getattr(self.model, "hf_device_map", None)
                                          or {}).values() if isinstance(d, int)}) or 1

        self._label_token_ids = self._resolve_label_tokens()
        self._len_cache: dict[str, int] = {}
        self._oom_events = 0

    def _resolve_label_tokens(self) -> list[int]:
        ids: list[int] = []
        for v in self.verbalizers:
            toks = self.tokenizer.encode(" " + v.strip(), add_special_tokens=False)
            if not toks:
                toks = self.tokenizer.encode(v.strip(), add_special_tokens=False)
            ids.append(toks[0])
        if len(set(ids)) != len(ids):
            dupes = [
                (self.verbalizers[i], self.verbalizers[j])
                for i in range(len(ids)) for j in range(i + 1, len(ids)) if ids[i] == ids[j]
            ]
            raise ValueError(
                f"verbalizer first-token collision for {dupes} under {self.cfg.model_id}. "
                "Choose verbalizers with distinct first tokens, or the label distribution "
                "cannot be read."
            )
        return ids

    def token_length(self, text: str) -> int:
        t = str(text)
        if t not in self._len_cache:
            if len(self._len_cache) > 200_000:
                self._len_cache.clear()
            self._len_cache[t] = len(self.tokenizer.encode(t, add_special_tokens=False))
        return self._len_cache[t]

    def wrap(self, user_text: str, add_generation_prompt: bool = True) -> str:
        if not self.cfg.use_chat_template or self.tokenizer.chat_template is None:
            return user_text
        msgs = []
        if self.cfg.system_prompt:
            msgs.append({"role": "system", "content": self.cfg.system_prompt})
        msgs.append({"role": "user", "content": user_text})
        kw: dict = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
        try:
            return self.tokenizer.apply_chat_template(
                msgs, enable_thinking=self.cfg.enable_thinking, **kw
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, **kw)

    def build_prompt(self, context: str, trace: str) -> str:
        body = self.template.format(
            context=context, trace=trace, labels=", ".join(self.labels)
        )
        return self.wrap(body) + "The most appropriate label is:"

    def _oom_retry(self, fn, chunk: list[str], start_bs: int):
        bs = max(1, start_bs)
        while True:
            try:
                return fn(chunk, bs)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                self._oom_events += 1

    @torch.inference_mode()
    def _score_raw(self, contexts: Sequence[str], traces: Sequence[str],
                   as_logits: bool) -> np.ndarray:
        prompts = [self.build_prompt(c, t) for c, t in zip(contexts, traces)]
        out = np.zeros((len(prompts), len(self.labels)), dtype=np.float64)
        idx = torch.tensor(self._label_token_ids, device=self.model.device)

        def _run(chunk: list[str], bs: int) -> np.ndarray:
            res = np.zeros((len(chunk), len(self.labels)), dtype=np.float64)
            for j in range(0, len(chunk), bs):
                sub = chunk[j : j + bs]
                enc = self.tokenizer(
                    sub, return_tensors="pt", padding=True, truncation=True,
                    max_length=self.cfg.max_input_tokens,
                ).to(self.model.device)
                logits = self.model(**enc).logits[:, -1, :].float()
                sel = logits.index_select(1, idx)
                val = sel if as_logits else torch.softmax(sel, dim=-1)
                res[j : j + len(sub)] = val.detach().cpu().numpy()
                del enc, logits, sel, val
            return res

        step = max(1, self.cfg.batch_size) * 8
        for i in range(0, len(prompts), step):
            block = prompts[i : i + step]
            out[i : i + len(block)] = self._oom_retry(_run, block, self.cfg.batch_size)
        return out

    def score_batch(self, contexts: Sequence[str], traces: Sequence[str]) -> np.ndarray:
        return self._score_raw(contexts, traces, as_logits=False)

    def score_batch_logits(self, contexts: Sequence[str],
                           traces: Sequence[str]) -> np.ndarray:
        return self._score_raw(contexts, traces, as_logits=True)

    @torch.inference_mode()
    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 768,
        stop: Sequence[str] = (),
    ) -> list[str]:
        if self.cfg.enable_thinking:
            max_new_tokens = max(max_new_tokens, 1536)
        outs: list[str] = []
        wrapped = [self.wrap(p) for p in prompts]

        def _run(chunk: list[str], bs: int) -> list[str]:
            res: list[str] = []
            for j in range(0, len(chunk), bs):
                res.extend(self._generate_one_batch(chunk[j : j + bs], max_new_tokens,
                                                    stop))
            return res

        step = max(1, self.cfg.batch_size // 2) * 8
        for i in range(0, len(wrapped), step):
            block = list(wrapped[i : i + step])
            outs.extend(self._oom_retry(_run, block,
                                        max(1, self.cfg.batch_size // 2)))
        return outs

    @torch.inference_mode()
    def _generate_one_batch(self, chunk: list[str], max_new_tokens: int,
                            stop: Sequence[str]) -> list[str]:
        outs: list[str] = []
        enc = self.tokenizer(
            chunk, return_tensors="pt", padding=True, truncation=True,
            max_length=self.cfg.max_input_tokens,
        ).to(self.model.device)
        gen = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        for j in range(len(chunk)):
            new = gen[j][enc["input_ids"].shape[1]:]
            text = self.tokenizer.decode(new, skip_special_tokens=True)
            if "</think>" in text:
                text = text.split("</think>", 1)[1]
            for st in stop:
                if st in text:
                    text = text.split(st)[0]
            outs.append(text.strip())
        del enc, gen
        return outs

    def close(self) -> None:
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class NLIEntailmentChecker:
    def __init__(
        self,
        model_id: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        from transformers import AutoModelForSequenceClassification

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ValueError(f"{model_id} does not expose an 'entailment' class: "
                             f"{self.model.config.id2label}")
        self.entail_idx = labels["entailment"]
        self._cache: dict[tuple[str, str], float] = {}

    @torch.inference_mode()
    def entails(self, premise: str, hypothesis: str) -> float:
        key = (str(premise), str(hypothesis))
        if key in self._cache:
            return self._cache[key]
        enc = self.tokenizer(
            [str(premise)], [str(hypothesis)], return_tensors="pt",
            truncation=True, max_length=512, padding=True,
        ).to(self.device)
        p = torch.softmax(self.model(**enc).logits.float(), dim=-1)[0, self.entail_idx]
        val = float(p.item())
        self._cache[key] = val
        return val

    @torch.inference_mode()
    def entails_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i : i + self.batch_size]
            enc = self.tokenizer(
                [str(a) for a, _ in chunk], [str(b) for _, b in chunk],
                return_tensors="pt", truncation=True, max_length=512, padding=True,
            ).to(self.device)
            p = torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, self.entail_idx]
            out.extend(p.detach().cpu().tolist())
        return out
