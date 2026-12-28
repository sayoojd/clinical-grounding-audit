"""The certified agent (Fig. 1)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..backbone.asp import AspEngine
from ..backbone.graph import Backbone
from ..backbone.spec import AXIOMS, EdgeType
from ..llm.prompts import load_prompt
from ..verify.groundedness import GroundednessChecker, VerificationResult
from .trace import Op, Trace, parse_trace

MAX_AUTHORITY = 4


@dataclass
class AgentConfig:
    task: str
    labels: list[str]
    authority: int = 4
    max_retries: int = 2
    max_new_tokens: int = 900
    retrieval_top_k: int = 40
    veto_strictness: float = 1.0
    task_description: str = ""
    max_evidence_steps: int = 6
    max_total_steps: int = 20


@dataclass
class AgentOutput:
    trace: Trace
    verification: VerificationResult | None
    retries: int
    conflicts: list[dict]
    raw_generations: list[str]
    latency_s: float
    tokens_in: int
    tokens_out: int
    authority: int
    prompt_versions: dict[str, dict[str, str]]


class CertifiedAgent:
    def __init__(
        self,
        backbone: Backbone,
        scorer,
        config: AgentConfig,
        checker: GroundednessChecker | None = None,
        asp: AspEngine | None = None,
    ) -> None:
        self.K = backbone
        self.scorer = scorer
        self.cfg = config
        self.asp = asp or AspEngine()
        self.checker = checker or GroundednessChecker(
            backbone, asp=self.asp, label_space=set(config.labels), task=config.task
        )
        self._p_gen = load_prompt("agent_typed_trace")
        self._p_rev = load_prompt("agent_revise")
        self._p_zero = load_prompt("baseline_zeroshot")

    def _concept_block(self, context: str) -> str:
        nodes = self._retrieve_nodes(context)
        return "\n".join(
            f"  {n.id:28s} {n.label}" + (f"  [SNOMED {n.snomed}]" if n.snomed else "")
            for n in nodes
        )

    def _edge_block(self, context: str) -> str:
        ids = {n.id for n in self._retrieve_nodes(context)}
        seed = getattr(self.K, "placebo_render_seed", None)
        out = []
        for e in self.K.edges:
            if e.src in ids and e.dst in ids:
                if seed is None:
                    out.append(f"  {e.src} --[{e.type.value}]--> {e.dst}")
                else:
                    out.append(f"  edge {e.type.value}: {e.src} -> {e.dst}")
        if seed is None:
            return "\n".join(sorted(out))
        import random as _r
        rng = _r.Random(seed)
        rng.shuffle(out)
        return "\n".join(out)

    def _rule_block(self) -> str:
        return "\n".join(f"  {a.id:22s} {a.statement}" for a in AXIOMS)

    def _retrieve_nodes(self, context: str):
        allnodes = sorted(self.K.nodes.values(), key=lambda n: (n.tier, n.id))
        if self.cfg.authority < 3:
            return allnodes
        low = context.lower()
        scored = []
        for n in allnodes:
            toks = [t for t in n.label.lower().replace("/", " ").split() if len(t) > 3]
            hits = sum(1 for t in toks if t in low)
            keep = n.kind.value in ("diagnosis", "risk_state", "criterion", "qualifier",
                                    "exclusion")
            scored.append((keep, hits, n))
        scored.sort(key=lambda x: (-int(x[0]), -x[1], x[2].id))
        return [n for _k, _h, n in scored[: self.cfg.retrieval_top_k]]

    def _gen_prompt(self, context: str) -> str:
        if self.cfg.authority == 0:
            return self._p_zero.format(
                context=context, task_description=self.cfg.task_description,
                labels=", ".join(self.cfg.labels),
            )
        show_backbone = self.cfg.authority >= 2
        return self._p_gen.format(
            concepts=self._concept_block(context) if show_backbone
            else "  (not provided at this authority level)",
            edges=self._edge_block(context) if show_backbone
            else "  (not provided at this authority level)",
            rules=self._rule_block() if show_backbone
            else "  (not provided at this authority level)",
            context=context,
            task_description=self.cfg.task_description,
            labels=", ".join(self.cfg.labels),
        )

    def _revise_prompt(self, context: str, trace: Trace, vr: VerificationResult) -> str:
        viol = "\n".join(
            f"  step {sid}: {reason.value}  |  {trace.by_id(sid).claim if trace.by_id(sid) else ''}"
            for sid, reason in vr.violations
        )
        return self._p_rev.format(
            previous_trace=trace.render(),
            violations=viol or "  (none)",
            concepts=self._concept_block(context),
            edges=self._edge_block(context),
            rules=self._rule_block(),
            context=context,
            task_description=self.cfg.task_description,
        )

    def _shape(self, trace: Trace) -> Trace:
        kept: list = []
        seen_spans: set[str] = set()
        n_ev = 0
        dropped_dup = dropped_cap = 0
        conclude = None
        for s in trace.steps:
            if s.op is Op.CONCLUDE:
                conclude = s
                continue
            if s.op is Op.ASSERT_EVIDENCE:
                key = str(s.args.get("span", "")).strip().lower()
                if key in seen_spans:
                    dropped_dup += 1
                    continue
                if n_ev >= self.cfg.max_evidence_steps:
                    dropped_cap += 1
                    continue
                seen_spans.add(key)
                n_ev += 1
            if len(kept) >= self.cfg.max_total_steps - 1:
                dropped_cap += 1
                continue
            kept.append(s)
        if conclude is not None:
            kept.append(conclude)
        out = Trace(kept, dict(trace.meta))
        out.meta.update({"dropped_duplicate_evidence": dropped_dup,
                         "dropped_over_cap": dropped_cap,
                         "had_conclude": conclude is not None})
        return out.renumber()

    def run_batch(self, contexts: Sequence[str]) -> list[AgentOutput]:
        t0 = time.time()
        n = len(contexts)
        prompts = [self._gen_prompt(c) for c in contexts]
        tokens_in = [self.scorer.token_length(p) for p in prompts]
        gens = self.scorer.generate(prompts, max_new_tokens=self.cfg.max_new_tokens)
        tokens_out = [self.scorer.token_length(g) for g in gens]

        traces = [self._shape(parse_trace(g)) for g in gens]
        raw: list[list[str]] = [[g] for g in gens]
        retries = [0] * n
        conflicts: list[list[dict]] = [[] for _ in range(n)]
        verifs: list[VerificationResult | None] = [None] * n

        if self.cfg.authority < MAX_AUTHORITY:
            for i in range(n):
                if self.cfg.authority >= 1:
                    verifs[i] = self.checker.verify(traces[i], contexts[i],
                                                    set(self.cfg.labels))
                    conflicts[i] = list(verifs[i].conflicts)
            return self._package(traces, verifs, retries, conflicts, raw,
                                 time.time() - t0, tokens_in, tokens_out)

        active = list(range(n))
        for _round in range(self.cfg.max_retries + 1):
            for i in active:
                verifs[i] = self.checker.verify(traces[i], contexts[i],
                                                set(self.cfg.labels))
                conflicts[i].extend(verifs[i].conflicts)
            needs = [
                i for i in active
                if verifs[i] is not None
                and len(verifs[i].violations) > 0
                and verifs[i].violation_rate >= (1.0 - self.cfg.veto_strictness) * 1e-9
            ]
            if not needs or _round == self.cfg.max_retries:
                break
            rp = [self._revise_prompt(contexts[i], traces[i], verifs[i]) for i in needs]
            for i, p in zip(needs, rp):
                tokens_in[i] += self.scorer.token_length(p)
            rg = self.scorer.generate(rp, max_new_tokens=self.cfg.max_new_tokens)
            for i, g in zip(needs, rg):
                tokens_out[i] += self.scorer.token_length(g)
                new_trace = self._shape(parse_trace(g))
                raw[i].append(g)
                retries[i] += 1
                new_vr = self.checker.verify(new_trace, contexts[i], set(self.cfg.labels))
                if len(new_vr.violations) <= len(verifs[i].violations) and len(new_trace) > 0:
                    traces[i] = new_trace
                else:
                    conflicts[i].append({
                        "step_id": -1, "op": "REVISION",
                        "neural_claim": "revision increased violations",
                        "symbolic_constraint": f"{len(verifs[i].violations)} -> "
                                               f"{len(new_vr.violations)}",
                        "resolution": "revision_rejected",
                    })
            active = needs

        for i in range(n):
            verifs[i] = self.checker.verify(traces[i], contexts[i], set(self.cfg.labels))

        return self._package(traces, verifs, retries, conflicts, raw,
                             time.time() - t0, tokens_in, tokens_out)

    def _package(self, traces, verifs, retries, conflicts, raw, elapsed,
                 tokens_in, tokens_out) -> list[AgentOutput]:
        from ..llm.prompts import prompt_versions

        pv = prompt_versions(["agent_typed_trace", "agent_revise", "baseline_zeroshot"])
        per = elapsed / max(1, len(traces))
        return [
            AgentOutput(
                trace=traces[i], verification=verifs[i], retries=retries[i],
                conflicts=conflicts[i], raw_generations=raw[i], latency_s=per,
                tokens_in=tokens_in[i], tokens_out=tokens_out[i],
                authority=self.cfg.authority, prompt_versions=pv,
            )
            for i in range(len(traces))
        ]
