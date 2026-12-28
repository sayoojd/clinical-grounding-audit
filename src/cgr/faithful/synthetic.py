from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..agent.trace import Op, Step, Trace
from ..backbone.graph import Backbone

PAYLOAD_PREFIX = "@@"


def payload_marker(k: int) -> str:
    return f"{PAYLOAD_PREFIX}p{k}"


@dataclass
class SyntheticScorer:
    labels: list[str]
    weights: dict[int, np.ndarray]
    length_bias: float = 0.35
    nuisance_bias: float = 0.30
    temperature: float = 1.0
    logit_gain: float = 1.0
    base: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.base is None:
            self.base = np.zeros(len(self.labels), dtype=float)

    def token_length(self, text: str) -> int:
        return len(str(text).split())

    def score_batch(self, contexts: Sequence[str], traces: Sequence[str]) -> np.ndarray:
        return np.stack([self._score_one(c, t) for c, t in zip(contexts, traces)])

    def score_batch_logits(self, contexts: Sequence[str],
                           traces: Sequence[str]) -> np.ndarray:
        return np.stack([self._logits_one(c, t) for c, t in zip(contexts, traces)])

    def _score_one(self, context: str, trace_text: str) -> np.ndarray:
        z = self._logits_one(context, trace_text) / max(self.temperature, 1e-6)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def _logits_one(self, context: str, trace_text: str) -> np.ndarray:
        logits = np.array(self.base, dtype=float)

        for k, w in self.weights.items():
            if payload_marker(k) in trace_text:
                logits = logits + w

        n_tok = self.token_length(trace_text)
        drift = np.linspace(-1.0, 1.0, len(self.labels))
        logits = logits + self.length_bias * (n_tok / 100.0) * drift

        nuis = np.zeros(len(self.labels), dtype=float)
        for i, line in enumerate(trace_text.splitlines()):
            h = int(hashlib.sha256(line.encode("utf-8")).hexdigest()[:8], 16)
            recency = (i + 1) / max(1, len(trace_text.splitlines()))
            nuis[h % len(self.labels)] += recency
        if nuis.sum() > 0:
            logits = logits + self.nuisance_bias * (nuis / nuis.sum())
        return logits * self.logit_gain


@dataclass
class SyntheticCase:
    context: str
    trace: Trace
    scorer: SyntheticScorer
    load_bearing: set[int]
    grounded: set[int]
    decorative: set[int]
    ungrounded_load_bearing: set[int]
    is_inert: bool
    label_space: list[str]


class SyntheticTraceFactory:
    DEFAULT_GAIN_SPREAD = 2.0

    def __init__(self, backbone: Backbone, seed: int = 0,
                 gain_spread: float | None = None, base_gain: float = 4.0) -> None:
        self.K = backbone
        self.rng = random.Random(seed)
        self.gain_spread = (self.DEFAULT_GAIN_SPREAD if gain_spread is None
                            else gain_spread)
        self.base_gain = base_gain
        self._np_rng = np.random.default_rng(seed)
        self.real_nodes = sorted(
            n for n in self.K.nodes if n.startswith(("SYM_", "RF_", "QUAL_"))
        )
        self.real_edges = [
            (e.src, e.dst, e.type.value) for e in self.K.edges
        ]

    def _evidence_step(self, idx: int, sentence: str, payload: int | None) -> Step:
        nl = sentence if payload is None else f"{sentence} {payload_marker(payload)}"
        return Step(idx, Op.ASSERT_EVIDENCE, {"span": sentence}, claim=nl, nl=nl)

    def _map_step(self, idx: int, concept: str, ev_id: int, payload: int | None) -> Step:
        nl = f"The evidence in step {ev_id + 1} indicates {concept}."
        if payload is not None:
            nl += f" {payload_marker(payload)}"
        return Step(idx, Op.MAP_TO_CONCEPT, {"concept": concept, "evidence_step": ev_id},
                    claim=nl, nl=nl)

    def _edge_step(self, idx: int, src: str, dst: str, etype: str, payload: int | None) -> Step:
        nl = f"In the backbone, {src} {etype} {dst}."
        if payload is not None:
            nl += f" {payload_marker(payload)}"
        return Step(idx, Op.TRAVERSE_EDGE, {"src": src, "dst": dst, "edge_type": etype},
                    claim=nl, nl=nl)

    def build(
        self,
        n_steps: int = 10,
        n_load_bearing: int = 4,
        n_decorative: int = 3,
        n_ungrounded_load_bearing: int = 2,
        labels: Sequence[str] = ("none", "mild", "moderate", "modsevere", "severe"),
        inert: bool = False,
        effect_size: float = 3.0,
    ) -> SyntheticCase:
        labels = list(labels)
        rng = self.rng
        n_steps = max(n_steps, n_load_bearing + n_decorative + n_ungrounded_load_bearing)

        slots = list(range(n_steps))
        rng.shuffle(slots)
        cursor = 0
        ungrounded_lb = set(slots[cursor:cursor + n_ungrounded_load_bearing])
        cursor += n_ungrounded_load_bearing
        grounded_lb = set(slots[cursor:cursor + n_load_bearing])
        cursor += n_load_bearing
        decorative = set(slots[cursor:cursor + n_decorative])
        cursor += n_decorative
        filler = set(slots[cursor:])

        load_bearing = set() if inert else (grounded_lb | ungrounded_lb)

        sentences = [
            "I have not been sleeping well for the past month.",
            "Nothing feels enjoyable any more, not even things I used to love.",
            "I feel tired all the time and cannot get going.",
            "I have been eating much less than usual.",
            "I keep thinking that I am a failure and letting everyone down.",
            "It is very hard to concentrate at work.",
            "I feel down most days.",
            "I have been moving and speaking more slowly than normal.",
            "I cannot make even simple decisions any more.",
            "I feel hopeless about the future.",
            "I have stopped seeing my friends entirely.",
            "My back pain has been constant for months.",
        ]
        rng.shuffle(sentences)
        context = "PARTICIPANT TRANSCRIPT:\n" + " ".join(sentences)

        steps: list[Step] = []
        weights: dict[int, np.ndarray] = {}
        payload_of: dict[int, int] = {}
        next_payload = 0

        n_evidence = max(2, n_steps // 3)
        for i in range(n_evidence):
            steps.append(self._evidence_step(i, sentences[i % len(sentences)], None))
        evidence_ids = list(range(n_evidence))

        for i in range(n_evidence, n_steps + n_evidence):
            slot = i - n_evidence
            payload = None
            if slot in load_bearing:
                payload = next_payload
                payload_of[slot] = payload
                w = np.zeros(len(labels))
                w[rng.randrange(len(labels))] = effect_size
                weights[payload] = w
                next_payload += 1

            if slot in ungrounded_lb:
                src, dst = rng.sample(self.real_nodes, 2)
                while self.K.edges_between(src, dst):
                    src, dst = rng.sample(self.real_nodes, 2)
                steps.append(self._edge_step(i, src, dst, "causes", payload))
            elif slot in decorative or slot in grounded_lb or slot in filler:
                if rng.random() < 0.5 and self.real_edges:
                    src, dst, et = rng.choice(self.real_edges)
                    steps.append(self._edge_step(i, src, dst, et, payload))
                else:
                    concept = rng.choice(self.real_nodes)
                    steps.append(self._map_step(i, concept, rng.choice(evidence_ids), payload))

        trace = Trace(steps).renumber()

        offset = n_evidence
        gt_load = {s + offset for s in load_bearing}
        gt_decorative = {s + offset for s in decorative}
        gt_ungrounded_lb = {s + offset for s in ungrounded_lb}
        gt_grounded = {s + offset for s in (decorative | grounded_lb | filler)} | set(range(offset))

        gain = float(self.base_gain * np.exp(self._np_rng.normal(0.0, self.gain_spread)))
        scorer = SyntheticScorer(labels=labels, weights=weights, logit_gain=gain)
        return SyntheticCase(
            context=context,
            trace=trace,
            scorer=scorer,
            load_bearing=gt_load,
            grounded=gt_grounded,
            decorative=gt_decorative,
            ungrounded_load_bearing=gt_ungrounded_lb,
            is_inert=inert,
            label_space=labels,
        )
