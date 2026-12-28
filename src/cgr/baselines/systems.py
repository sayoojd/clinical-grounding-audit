"""The audited systems (Section IV)."""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..agent.certified import AgentConfig, CertifiedAgent
from ..agent.trace import Op, Step, Trace
from ..backbone.graph import Backbone
from ..backbone.spec import EdgeType
from ..llm.prompts import load_prompt, prompt_versions
from .extract import ExtractionStats, TraceExtractor


@dataclass
class SystemOutput:
    traces: list[Trace]
    labels: list[str | None]
    raw: list[str]
    tokens_in: list[int]
    tokens_out: list[int]
    latency_s: float
    retries: list[int] = field(default_factory=list)
    conflicts: list[list[dict]] = field(default_factory=list)
    extraction: list[ExtractionStats] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class BaseSystem:
    name = "base"
    tier = "generic"
    provenance = "reimplemented"
    uses_backbone = False

    def __init__(self, scorer, backbone: Backbone, labels: list[str],
                 task_description: str) -> None:
        self.scorer = scorer
        self.K = backbone
        self.labels = labels
        self.task_description = task_description
        self.extractor = TraceExtractor(backbone)

    def run(self, contexts: Sequence[str]) -> SystemOutput:
        raise NotImplementedError

    def _generate(self, prompts: list[str], max_new_tokens: int = 700) -> tuple[list[str], list[int], list[int]]:
        tin = [self.scorer.token_length(p) for p in prompts]
        outs = self.scorer.generate(prompts, max_new_tokens=max_new_tokens)
        tout = [self.scorer.token_length(o) for o in outs]
        return outs, tin, tout

    def _extract_all(self, raws: list[str], contexts: Sequence[str], style: str = "cot"):
        traces, labels, stats = [], [], []
        for raw, ctx in zip(raws, contexts):
            t, lab, st = self.extractor.extract(raw, ctx, self.labels, style=style)
            traces.append(t)
            labels.append(lab)
            stats.append(st)
        return traces, labels, stats


class ZeroShot(BaseSystem):
    name = "zeroshot"
    tier = "generic"

    def run(self, contexts):
        p = load_prompt("baseline_zeroshot")
        t0 = time.time()
        prompts = [p.format(context=c, task_description=self.task_description,
                            labels=", ".join(self.labels)) for c in contexts]
        raws, tin, tout = self._generate(prompts, max_new_tokens=32)
        traces, labels, stats = self._extract_all(raws, contexts)
        return SystemOutput(traces, labels, raws, tin, tout, time.time() - t0,
                            extraction=stats,
                            meta={"prompts": prompt_versions(["baseline_zeroshot"])})


class CoT(BaseSystem):
    name = "cot"
    tier = "generic"
    prompt_name = "baseline_cot"

    def run(self, contexts):
        p = load_prompt(self.prompt_name)
        t0 = time.time()
        prompts = [p.format(context=c, task_description=self.task_description,
                            labels=", ".join(self.labels)) for c in contexts]
        raws, tin, tout = self._generate(prompts)
        traces, labels, stats = self._extract_all(raws, contexts)
        return SystemOutput(traces, labels, raws, tin, tout, time.time() - t0,
                            extraction=stats,
                            meta={"prompts": prompt_versions([self.prompt_name])})


class EmotionCoT(CoT):
    name = "cot_emotion"
    prompt_name = "baseline_cot_emotion"


class SelfConsistencyCoT(BaseSystem):
    name = "cot_selfconsistency"
    tier = "generic"

    def __init__(self, *a, k: int = 5, **kw):
        super().__init__(*a, **kw)
        self.k = k

    def run(self, contexts):
        import random

        p = load_prompt("baseline_cot")
        t0 = time.time()
        n = len(contexts)
        all_raw: list[list[str]] = [[] for _ in range(n)]
        tin = [0] * n
        tout = [0] * n
        for j in range(self.k):
            rng = random.Random(1000 + j)
            order = list(self.labels)
            rng.shuffle(order)
            prompts = [p.format(context=c, task_description=self.task_description,
                                labels=", ".join(order)) for c in contexts]
            raws, ti, to = self._generate(prompts)
            for i in range(n):
                all_raw[i].append(raws[i])
                tin[i] += ti[i]
                tout[i] += to[i]

        labels: list[str | None] = []
        chosen: list[str] = []
        for i in range(n):
            votes = [self.extractor.extract_label(r, self.labels) for r in all_raw[i]]
            votes = [v for v in votes if v]
            if votes:
                lab = collections.Counter(votes).most_common(1)[0][0]
                idx = next(i2 for i2, v in enumerate(votes) if v == lab)
            else:
                lab, idx = None, 0
            labels.append(lab)
            chosen.append(all_raw[i][idx])
        traces, _l, stats = self._extract_all(chosen, contexts)
        return SystemOutput(traces, labels, chosen, tin, tout, time.time() - t0,
                            extraction=stats,
                            meta={"k": self.k, "prompts": prompt_versions(["baseline_cot"])})


class DenseRAG(BaseSystem):
    name = "rag_dense"
    tier = "retrieval"
    uses_backbone = True
    prompt_name = "baseline_kg_rag"

    def __init__(self, *a, top_k: int = 12, **kw):
        super().__init__(*a, **kw)
        self.top_k = top_k
        self._docs = self._build_corpus()

    def _build_corpus(self) -> list[tuple[str, str]]:
        docs: list[tuple[str, str]] = []
        for n in self.K.nodes.values():
            body = f"{n.label}. {n.definition}"
            if n.snomed:
                body += f" SNOMED CT concept {n.snomed} ({n.snomed_display})."
            docs.append((n.id, body))
        for a in self.K.axioms:
            docs.append((a.id, f"{a.id}: {a.statement} (source: {a.source})"))
        return docs

    def _retrieve(self, context: str) -> str:
        from rank_bm25 import BM25Okapi

        if not hasattr(self, "_bm25"):
            self._corpus_tokens = [d[1].lower().split() for d in self._docs]
            self._bm25 = BM25Okapi(self._corpus_tokens)
        scores = self._bm25.get_scores(context.lower().split()[:400])
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[: self.top_k]
        return "\n".join(f"  - {self._docs[i][1]}" for i in order)

    def run(self, contexts):
        p = load_prompt(self.prompt_name)
        t0 = time.time()
        prompts = [p.format(context=c, retrieved=self._retrieve(c),
                            task_description=self.task_description,
                            labels=", ".join(self.labels)) for c in contexts]
        raws, tin, tout = self._generate(prompts)
        traces, labels, stats = self._extract_all(raws, contexts)
        return SystemOutput(traces, labels, raws, tin, tout, time.time() - t0,
                            extraction=stats,
                            meta={"top_k": self.top_k,
                                  "prompts": prompt_versions([self.prompt_name])})


class KGRAG(DenseRAG):
    name = "kg_rag"
    tier = "retrieval"

    def _neighbourhood(self, context: str) -> list[tuple]:
        matched = self.extractor.find_concepts(context)[: self.top_k]
        seen, items = set(), []
        for nid in matched:
            for e in self.K.out_edges(nid) + self.K.in_edges(nid):
                key = (e.src, e.dst, e.type.value)
                if key in seen:
                    continue
                seen.add(key)
                s = self.K.nodes.get(e.src)
                d = self.K.nodes.get(e.dst)
                if s and d:
                    items.append((s.label, e.type.value, d.label, e.src, e.dst, e.source))
        return items[: self.top_k * 4]

    def _retrieve(self, context: str) -> str:
        items = self._neighbourhood(context)
        if not items:
            return super()._retrieve(context)
        seed = getattr(self.K, "placebo_render_seed", None)
        if seed is None:
            return "\n".join(f"  - {sl} --[{t}]--> {dl} ({s} -> {d}); source: {src}"
                             for sl, t, dl, s, d, src in items)
        lines = [f"  - edge {t}: {sl} -> {dl} [{s}, {d}] (from {src})"
                 for sl, t, dl, s, d, src in items]
        import random as _r
        _r.Random(seed).shuffle(lines)
        return "\n".join(lines)


class OntologyGraphRAG(KGRAG):
    name = "ontology_graphrag"
    tier = "retrieval"

    def _retrieve(self, context: str) -> str:
        base = super()._retrieve(context)
        matched = set(self.extractor.find_concepts(context))
        seed = getattr(self.K, "placebo_render_seed", None)
        onto = []
        for nid in sorted(matched):
            n = self.K.nodes.get(nid)
            if n and n.snomed:
                if seed is None:
                    onto.append(f"  - {n.id} = SNOMED CT {n.snomed} |{n.snomed_display}| "
                                f"(tier {n.tier}, {n.kind.value})")
                else:
                    onto.append(f"  - concept {n.id}: SNOMED CT code {n.snomed}, "
                                f"display \"{n.snomed_display}\", {n.kind.value}, tier {n.tier}")
        if seed is None:
            ax = [f"  - {a.id}: {a.statement}" for a in self.K.axioms]
        else:
            ax = [f"  - axiom {a.id} states: {a.statement}" for a in self.K.axioms]
            import random as _r
            _r.Random(seed + 1).shuffle(onto)
            _r.Random(seed + 2).shuffle(ax)
        return base + "\n--- ONTOLOGY GROUNDING ---\n" + "\n".join(onto) + \
            "\n--- AXIOMS ---\n" + "\n".join(ax)


class MedReasonStyle(BaseSystem):
    name = "medreason"
    tier = "kg_reasoning"
    uses_backbone = True

    def __init__(self, *a, top_k: int = 40, **kw):
        super().__init__(*a, **kw)
        self.top_k = top_k

    def _graph_block(self, context: str) -> str:
        matched = self.extractor.find_concepts(context)
        keep = set(matched)
        for nid in matched:
            for e in self.K.out_edges(nid):
                keep.add(e.dst)
        keep |= {n.id for n in self.K.nodes.values()
                 if n.kind.value in ("diagnosis", "risk_state")}
        seed = getattr(self.K, "placebo_render_seed", None)
        lines = []
        for e in self.K.edges:
            if e.src in keep and e.dst in keep:
                s, d = self.K.nodes[e.src], self.K.nodes[e.dst]
                if seed is None:
                    lines.append(f"  {s.label} --[{e.type.value}]--> {d.label}")
                else:
                    lines.append(f"  edge {e.type.value}: {s.label} -> {d.label}")
        lines = sorted(set(lines))[: self.top_k * 4]
        if seed is not None:
            import random as _r
            _r.Random(seed).shuffle(lines)
        return "\n".join(lines)

    def run(self, contexts):
        p = load_prompt("baseline_medreason")
        t0 = time.time()
        prompts = [p.format(context=c, retrieved=self._graph_block(c),
                            task_description=self.task_description,
                            labels=", ".join(self.labels)) for c in contexts]
        raws, tin, tout = self._generate(prompts)
        traces, labels, stats = self._extract_all(raws, contexts, style="medreason")
        return SystemOutput(traces, labels, raws, tin, tout, time.time() - t0,
                            extraction=stats,
                            meta={"prompts": prompt_versions(["baseline_medreason"])})


class CertifiedAgentSystem(BaseSystem):
    name = "certified_agent"
    tier = "ours"
    uses_backbone = True

    def __init__(self, *a, authority: int = 4, max_retries: int = 2, task: str = "severity",
                 veto_strictness: float = 1.0, force_answer: bool = False, **kw):
        super().__init__(*a, **kw)
        self.cfg = AgentConfig(
            task=task, labels=self.labels, authority=authority,
            max_retries=max_retries, veto_strictness=veto_strictness,
            task_description=self.task_description,
        )
        self.agent = CertifiedAgent(self.K, self.scorer, self.cfg)
        self.force_answer = force_answer
        self.name = f"certified_agent_a{authority}" if authority != 4 else "certified_agent"
        if force_answer:
            self.name = "certified_agent_forced"

    def run(self, contexts):
        t0 = time.time()
        outs = self.agent.run_batch(list(contexts))
        traces = [o.trace for o in outs]
        raw_labels = [t.concluded_label() for t in traces]
        labels = [t.concluded_label(self.labels) for t in traces]
        n_alias = sum(1 for rw, lb in zip(raw_labels, labels)
                      if lb is not None and rw is not None and rw != lb)
        final = [l if l in self.labels else None for l in labels]
        n_forced = 0
        if self.force_answer and any(l is None for l in final):
            idx = [i for i, l in enumerate(final) if l is None]
            probs = self.scorer.score_batch([contexts[i] for i in idx],
                                            [""] * len(idx))
            for row, i in zip(probs, idx):
                final[i] = self.labels[int(row.argmax())]
            n_forced = len(idx)
        return SystemOutput(
            traces=traces,
            labels=final,
            raw=["\n<<RETRY>>\n".join(o.raw_generations) for o in outs],
            tokens_in=[o.tokens_in for o in outs],
            tokens_out=[o.tokens_out for o in outs],
            latency_s=time.time() - t0,
            retries=[o.retries for o in outs],
            conflicts=[o.conflicts for o in outs],
            meta={"n_label_alias_resolutions": n_alias,
                  "n_forced_answers": n_forced,
                  "authority": self.cfg.authority,
                  "max_retries": self.cfg.max_retries,
                  "veto_strictness": self.cfg.veto_strictness,
                  "prompts": outs[0].prompt_versions if outs else {}},
        )


SYSTEMS = {
    "zeroshot": ZeroShot,
    "cot": CoT,
    "cot_emotion": EmotionCoT,
    "cot_selfconsistency": SelfConsistencyCoT,
    "rag_dense": DenseRAG,
    "kg_rag": KGRAG,
    "ontology_graphrag": OntologyGraphRAG,
    "medreason": MedReasonStyle,
    "certified_agent": CertifiedAgentSystem,
    "certified_agent_forced": lambda scorer, K, labels, td, **kw:
        CertifiedAgentSystem(scorer, K, labels, td, force_answer=True, **kw),
}
