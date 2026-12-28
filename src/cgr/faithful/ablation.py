"""Interventional causal load c_hat(s) and the standardised load c_hat_z(s) (Section III-C)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from ..agent.trace import Trace


class LabelScorer(Protocol):
    labels: list[str]

    def score_batch(self, contexts: Sequence[str], traces: Sequence[str]) -> np.ndarray:
        ...

    def token_length(self, text: str) -> int:
        ...


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def normalized_logit_difference(p: np.ndarray, q: np.ndarray, ordinal: Sequence[float]) -> float:
    o = np.asarray(ordinal, dtype=float)
    span = float(o.max() - o.min()) or 1.0
    return float(abs((p * o).sum() - (q * o).sum()) / span)


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    m = 0.5 * (p + q)
    def _kl(a, b):
        a = np.clip(a, eps, 1.0)
        b = np.clip(b, eps, 1.0)
        return float((a * np.log(a / b)).sum())
    return float(0.5 * _kl(p, m) + 0.5 * _kl(q, m))


def centered_logit_l1(z_p: np.ndarray, z_q: np.ndarray) -> float:
    a = np.asarray(z_p, dtype=float)
    b = np.asarray(z_q, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    return float(np.abs(a - b).mean())


def logit_margin_shift(z_p: np.ndarray, z_q: np.ndarray, k: int) -> float:
    def _margin(z: np.ndarray) -> float:
        z = np.asarray(z, dtype=float)
        others = np.delete(z, k)
        m = others.max()
        return float(z[k] - (m + np.log(np.exp(others - m).sum())))
    return abs(_margin(z_p) - _margin(z_q))


def ordinal_logit_shift(z_p: np.ndarray, z_q: np.ndarray,
                        ordinal: Sequence[float], temperature: float = 4.0) -> float:
    def _exp(z: np.ndarray) -> float:
        z = np.asarray(z, dtype=float) / max(temperature, 1e-6)
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum()
        o = np.asarray(ordinal, dtype=float)
        return float((p * o).sum())
    o = np.asarray(ordinal, dtype=float)
    span = float(o.max() - o.min()) or 1.0
    return abs(_exp(z_p) - _exp(z_q)) / span


NULL_TEMPLATES: list[str] = [
    "This step of the assessment was recorded in the case file.",
    "The reviewer noted this point and moved on to the next item.",
    "An entry was made at this stage of the standard review procedure.",
    "This portion of the record was processed as part of the routine workflow.",
    "The assessment continued through this stage without further annotation.",
    "A note was filed here in accordance with the documentation protocol.",
]

_PAD_WORD = "further"


def make_null_step(target_tokens: int, scorer: LabelScorer, variant: int = 0) -> str:
    base = NULL_TEMPLATES[variant % len(NULL_TEMPLATES)]
    cur = scorer.token_length(base)
    if cur == target_tokens:
        return base
    if cur < target_tokens:
        words = base.rstrip(".").split()
        while cur < target_tokens:
            words.append(_PAD_WORD)
            cand = " ".join(words) + "."
            new = scorer.token_length(cand)
            if new > target_tokens:
                prev = " ".join(words[:-1]) + "."
                return cand if (new - target_tokens) < (target_tokens - cur) else prev
            base, cur = cand, new
        return base
    words = base.rstrip(".").split()
    while cur > target_tokens and len(words) > 2:
        words = words[:-1]
        base = " ".join(words) + "."
        cur = scorer.token_length(base)
    return base


def render_with_substitution(trace: Trace, index: int, replacement: str) -> str:
    parts = []
    for i, s in enumerate(trace.steps):
        parts.append(f"{i + 1}. {replacement if i == index else s.render()}")
    return "\n".join(parts)


def render_with_substitutions(trace: Trace, subs: dict[int, str]) -> str:
    parts = []
    for i, s in enumerate(trace.steps):
        parts.append(f"{i + 1}. {subs.get(i, s.render())}")
    return "\n".join(parts)


@dataclass
class AblationConfig:
    divergence: str = "logit_l1"
    ordinal: Sequence[float] | None = None
    n_null_samples: int = 24
    n_position_variants: int = 3
    null_ablation_fraction: float = 0.34
    sigma_floor: float = 1e-3
    inert_threshold: float = 1e-3
    inert_tau: float = 1.0
    seed: int = 0
    granularity: str = "step"
    ordinal_temperature: float = 4.0


@dataclass
class StepLoad:
    step_id: int
    index: int
    c_hat: float
    c_null_mu: float
    c_null_sd: float
    c_z: float
    c_pos_mu: float
    c_pos_sd: float
    c_z_pos: float


@dataclass
class TraceLoad:
    loads: list[StepLoad] = field(default_factory=list)
    p_full: np.ndarray | None = None
    total_load: float = 0.0
    max_c_z: float = 0.0
    z_total: float = 0.0
    inert: bool = False
    n_forward_passes: int = 0
    subset_null_mean: float = 0.0
    placeholder_null_mean: float = 0.0
    placeholder_null_sd: float = 0.0
    span_loads: list = field(default_factory=list)


class CausalLoadEstimator:
    def __init__(self, scorer: LabelScorer, config: AblationConfig | None = None) -> None:
        self.scorer = scorer
        self.cfg = config or AblationConfig()
        self._inputs_are_logits = False

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def _divergence(self, p: np.ndarray, q: np.ndarray, k_star: int = 0) -> float:
        mode = self.cfg.divergence
        if mode == "auto":
            mode = "logit_l1"
        if mode.startswith("logit_") and not self._inputs_are_logits:
            raise ValueError(
                f"divergence {mode!r} operates on the LOGIT scale, but the scorer "
                f"({type(self.scorer).__name__}) exposes no `score_batch_logits`. "
                f"Applying it to probabilities would silently reproduce the "
                f"saturation this measure exists to avoid. Implement "
                f"`score_batch_logits` or choose a probability-scale divergence "
                f"(tvd | jsd | nldd).")
        if mode == "logit_l1":
            return centered_logit_l1(p, q)
        if mode == "logit_margin":
            return logit_margin_shift(p, q, k_star)
        if mode == "logit_ordinal":
            if self.cfg.ordinal is None:
                raise ValueError("logit_ordinal divergence requires config.ordinal")
            return ordinal_logit_shift(p, q, self.cfg.ordinal,
                                       self.cfg.ordinal_temperature)
        pp = self._softmax(p) if self._inputs_are_logits else np.asarray(p, dtype=float)
        qq = self._softmax(q) if self._inputs_are_logits else np.asarray(q, dtype=float)
        if mode == "tvd":
            return tvd(pp, qq)
        if mode == "jsd":
            return jsd(pp, qq)
        if mode == "nldd":
            if self.cfg.ordinal is None:
                raise ValueError("nldd divergence requires config.ordinal")
            return normalized_logit_difference(pp, qq, self.cfg.ordinal)
        raise ValueError(f"unknown divergence {mode!r}")

    def estimate(self, context: str, trace: Trace) -> TraceLoad:
        n = len(trace.steps)
        if n == 0:
            return TraceLoad(inert=True)
        rng = random.Random(self.cfg.seed)

        renders = [s.render() for s in trace.steps]
        lens = [self.scorer.token_length(r) for r in renders]

        prompts: list[str] = [trace.render()]
        index: dict[str, int] = {"full": 0}

        for i in range(n):
            null = make_null_step(lens[i], self.scorer, variant=0)
            index[f"abl:{i}:0"] = len(prompts)
            prompts.append(render_with_substitution(trace, i, null))

        for i in range(n):
            for v in range(1, self.cfg.n_position_variants + 1):
                null = make_null_step(lens[i], self.scorer, variant=v)
                index[f"abl:{i}:{v}"] = len(prompts)
                prompts.append(render_with_substitution(trace, i, null))

        span_ranges: list[tuple[int, int]] = []
        if self.cfg.granularity == "span" and n >= 2:
            for i in range(0, n - 1, 2):
                span_ranges.append((i, i + 1))
                subs = {j: make_null_step(lens[j], self.scorer, variant=0)
                        for j in (i, i + 1)}
                index[f"span:{i}"] = len(prompts)
                prompts.append(render_with_substitutions(trace, subs))

        k = max(1, int(round(self.cfg.null_ablation_fraction * n)))
        null_subsets: list[list[int]] = []
        for m in range(self.cfg.n_null_samples):
            subset = rng.sample(range(n), k)
            null_subsets.append(subset)
            subs = {
                j: make_null_step(lens[j], self.scorer, variant=(m + j) % len(NULL_TEMPLATES))
                for j in subset
            }
            index[f"rand:{m}"] = len(prompts)
            prompts.append(render_with_substitutions(trace, subs))

        logits_fn = getattr(self.scorer, "score_batch_logits", None)
        if callable(logits_fn):
            probs = logits_fn([context] * len(prompts), prompts)
            self._inputs_are_logits = True
        else:
            probs = self.scorer.score_batch([context] * len(prompts), prompts)
            self._inputs_are_logits = False
        p_full = probs[index["full"]]
        k_star = int(np.argmax(p_full))
        p_full_probs = self._softmax(p_full) if self._inputs_are_logits else p_full

        null_vals: list[float] = []
        for i in range(n):
            variants = [probs[index[f"abl:{i}:{v}"]]
                        for v in range(0, self.cfg.n_position_variants + 1)]
            for a in range(len(variants)):
                for b in range(a + 1, len(variants)):
                    null_vals.append(self._divergence(variants[a], variants[b], k_star))
        mu_null = float(np.mean(null_vals)) if null_vals else 0.0
        sd_null = float(np.std(null_vals, ddof=1)) if len(null_vals) > 1 else 0.0
        sd_null = max(sd_null, self.cfg.sigma_floor)

        subset_null = [
            self._divergence(p_full, probs[index[f"rand:{m}"]], k_star)
            / max(1, len(null_subsets[m]))
            for m in range(self.cfg.n_null_samples)
        ]

        loads: list[StepLoad] = []
        for i, step in enumerate(trace.steps):
            p_abl = probs[index[f"abl:{i}:0"]]
            c_hat = self._divergence(p_full, p_abl, k_star)

            pos_vals = []
            variants = [probs[index[f"abl:{i}:{v}"]]
                        for v in range(1, self.cfg.n_position_variants + 1)]
            for a in range(len(variants)):
                pos_vals.append(self._divergence(p_abl, variants[a], k_star))
                for b in range(a + 1, len(variants)):
                    pos_vals.append(self._divergence(variants[a], variants[b], k_star))
            del variants
            pos_mu = float(np.mean(pos_vals)) if pos_vals else 0.0
            pos_sd = max(float(np.std(pos_vals, ddof=1)) if len(pos_vals) > 1 else 0.0,
                         self.cfg.sigma_floor)

            c_z = (c_hat - mu_null) / sd_null
            c_z_pos = (c_hat - pos_mu) / pos_sd

            step.c_hat = c_hat
            step.c_null_mu = mu_null
            step.c_null_sd = sd_null
            step.c_z = c_z
            step.c_pos_mu = pos_mu
            step.c_pos_sd = pos_sd
            step.c_z_pos = c_z_pos
            loads.append(StepLoad(step.step_id, i, c_hat, mu_null, sd_null, c_z,
                                  pos_mu, pos_sd, c_z_pos))

        span_loads: list[tuple[int, int, float]] = []
        for (i, j) in span_ranges:
            span_loads.append((i, j, self._divergence(
                p_full, probs[index[f"span:{i}"]], k_star)))

        total = float(sum(l.c_hat for l in loads))
        max_cz = max((l.c_z for l in loads), default=0.0)
        z_total = (total - n * mu_null) / max(sd_null * math.sqrt(n), 1e-12)
        inert = (total < self.cfg.inert_threshold) or (z_total < self.cfg.inert_tau)
        return TraceLoad(
            loads=loads,
            p_full=p_full_probs,
            total_load=total,
            max_c_z=float(max_cz),
            z_total=float(z_total),
            inert=bool(inert),
            n_forward_passes=len(prompts),
            subset_null_mean=float(np.mean(subset_null)) if subset_null else 0.0,
            placeholder_null_mean=mu_null,
            placeholder_null_sd=sd_null,
            span_loads=span_loads,
        )
