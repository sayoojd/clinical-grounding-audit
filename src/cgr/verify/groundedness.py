"""Symbolic groundedness g(s) of typed trace steps, with the optional NLI entailment check (Section III-B)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from ..agent.trace import (ALLOWED_AGGREGATE_FNS, REQUIRED_ARGS, Op, Step, Trace,
                           normalise_label)
from ..backbone.asp import AspEngine, facts_from_assertions
from ..backbone.graph import Backbone
from ..backbone.spec import AXIOMS, EdgeType


class GReason(str, Enum):
    OK = "ok"
    MALFORMED_ARGS = "malformed_args"
    UNKNOWN_OP = "unknown_op"
    FORWARD_REFERENCE = "forward_reference"
    SPAN_NOT_IN_SOURCE = "span_not_in_source"
    EMPTY_SPAN = "empty_span"
    CONCEPT_NOT_IN_V = "concept_not_in_V"
    EVIDENCE_STEP_MISSING = "evidence_step_missing"
    EVIDENCE_STEP_UNGROUNDED = "evidence_step_ungrounded"
    ENTAILMENT_FAILED = "entailment_failed"
    EDGE_NOT_IN_E = "edge_not_in_E"
    EDGE_TYPE_MISMATCH = "edge_type_mismatch"
    EDGE_DIRECTION_REVERSED = "edge_direction_reversed"
    UNKNOWN_EDGE_TYPE = "unknown_edge_type"
    NODE_NOT_IN_V = "node_not_in_V"
    RULE_NOT_IN_A = "rule_not_in_A"
    RULE_PRECONDITION_UNMET = "rule_precondition_unmet"
    RULE_CONCLUSION_NOT_ENTAILED = "rule_conclusion_not_entailed"
    AGGREGATE_INPUT_MISSING = "aggregate_input_missing"
    AGGREGATE_INPUT_UNGROUNDED = "aggregate_input_ungrounded"
    AGGREGATE_FN_NOT_ALLOWED = "aggregate_fn_not_allowed"
    AGGREGATE_COUNT_WRONG = "aggregate_count_wrong"
    LABEL_NOT_IN_SPACE = "label_not_in_space"
    CONCLUSION_NOT_DERIVABLE = "conclusion_not_derivable"
    SUPPORT_MISSING = "support_missing"
    SUPPORT_UNGROUNDED = "support_ungrounded"


class EntailmentChecker(Protocol):
    def entails(self, premise: str, hypothesis: str) -> float:
        ...


@dataclass
class VerificationResult:
    trace: Trace
    n_steps: int
    n_grounded: int
    violations: list[tuple[int, GReason]] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    asp_atoms: set[str] = field(default_factory=set)
    asp_satisfiable: bool = True

    @property
    def all_grounded(self) -> bool:
        return self.n_steps > 0 and not self.violations

    @property
    def violation_rate(self) -> float:
        return len(self.violations) / self.n_steps if self.n_steps else 0.0


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[‘’“”]", "'", s)
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class GroundednessChecker:
    def __init__(
        self,
        backbone: Backbone,
        asp: AspEngine | None = None,
        entailment: EntailmentChecker | None = None,
        entailment_threshold: float = 0.5,
        label_space: set[str] | None = None,
        require_entailment: bool = True,
        task: str | None = None,
    ) -> None:
        self.K = backbone
        self.asp = asp or AspEngine()
        self.entailment = entailment
        self.entailment_threshold = entailment_threshold
        self.label_space = label_space
        self.require_entailment = require_entailment
        self.task = task
        self._rule_ids = {a.id for a in AXIOMS}
        self._edge_types = {e.value for e in EdgeType}

    def verify(self, trace: Trace, source_text: str, gold_label_space: set[str] | None = None) -> VerificationResult:
        source_norm = _norm(source_text)
        labels = gold_label_space or self.label_space
        violations: list[tuple[int, GReason]] = []
        conflicts: list[dict] = []

        asp_res = self._solve_trace(trace)

        for step in trace.steps:
            reason = self._check_step(step, trace, source_norm, labels, asp_res)
            step.g = int(reason is GReason.OK)
            step.g_reason = None if reason is GReason.OK else reason.value
            if reason is not GReason.OK:
                violations.append((step.step_id, reason))
                conflicts.append(self._conflict_record(step, reason))

        return VerificationResult(
            trace=trace,
            n_steps=len(trace.steps),
            n_grounded=sum(1 for s in trace.steps if s.g == 1),
            violations=violations,
            conflicts=conflicts,
            asp_atoms=asp_res.atoms,
            asp_satisfiable=asp_res.satisfiable,
        )

    def _solve_trace(self, trace: Trace):
        concepts = [c for c in trace.asserted_concepts() if self.K.has_node(c)]
        duration = None
        impairment = False
        phq_total = None
        for s in trace.steps:
            if s.op is Op.APPLY_RULE:
                if "duration_weeks" in s.args:
                    try:
                        duration = int(s.args["duration_weeks"])
                    except (TypeError, ValueError):
                        pass
                if s.args.get("impairment") is True:
                    impairment = True
            if s.op is Op.AGGREGATE and s.args.get("fn") == "count" and "phq8_total" in s.args:
                try:
                    phq_total = int(s.args["phq8_total"])
                except (TypeError, ValueError):
                    pass
        if "QUAL_impairment" in concepts:
            impairment = True
        if "QUAL_duration_2w" in concepts and duration is None:
            duration = 2
        facts = facts_from_assertions(
            concepts, duration_weeks=duration, impairment=impairment, phq8_total=phq_total
        )
        return self.asp.solve(facts)

    def _conflict_record(self, step: Step, reason: GReason) -> dict:
        return {
            "step_id": step.step_id,
            "op": step.op.value,
            "neural_claim": step.claim or step.nl,
            "symbolic_constraint": reason.value,
            "resolution": "symbolic",
        }

    @staticmethod
    def _cited_ok(cited: Step | None, citing: Step, trace: Trace) -> GReason | None:
        if cited is None:
            return GReason.EVIDENCE_STEP_MISSING
        pos = {id(s): i for i, s in enumerate(trace.steps)}
        i_cited, i_citing = pos.get(id(cited)), pos.get(id(citing))
        if i_cited is None or i_citing is None:
            return GReason.EVIDENCE_STEP_MISSING
        if i_cited >= i_citing:
            return GReason.FORWARD_REFERENCE
        if cited.g != 1:
            return GReason.EVIDENCE_STEP_UNGROUNDED
        return None

    def _check_step(self, step, trace, source_norm, labels, asp_res) -> GReason:
        if step.op not in REQUIRED_ARGS:
            return GReason.UNKNOWN_OP
        if "_malformed" in step.args:
            return GReason.MALFORMED_ARGS
        for key in REQUIRED_ARGS[step.op]:
            if key not in step.args or step.args[key] in (None, ""):
                return GReason.MALFORMED_ARGS

        handler = {
            Op.ASSERT_EVIDENCE: self._check_evidence,
            Op.MAP_TO_CONCEPT: self._check_map,
            Op.TRAVERSE_EDGE: self._check_edge,
            Op.APPLY_RULE: self._check_rule,
            Op.AGGREGATE: self._check_aggregate,
            Op.CONCLUDE: self._check_conclude,
        }[step.op]
        return handler(step, trace, source_norm, labels, asp_res)

    def _check_evidence(self, step, trace, source_norm, labels, asp_res) -> GReason:
        span = _norm(step.args["span"])
        if not span:
            return GReason.EMPTY_SPAN
        if span in source_norm:
            return GReason.OK
        tokens = span.split()
        if len(tokens) >= 3 and self._ordered_subsequence(tokens, source_norm.split()):
            return GReason.OK
        return GReason.SPAN_NOT_IN_SOURCE

    @staticmethod
    def _ordered_subsequence(needle: list[str], hay: list[str], max_gap: int = 6) -> bool:
        i = 0
        last = -1
        for j, tok in enumerate(hay):
            if tok == needle[i]:
                if last >= 0 and j - last > max_gap:
                    i, last = 0, -1
                    if tok == needle[0]:
                        i, last = 1, j
                    continue
                last = j
                i += 1
                if i == len(needle):
                    return True
        return False

    def _check_map(self, step, trace, source_norm, labels, asp_res) -> GReason:
        concept = str(step.args["concept"])
        if not self.K.has_node(concept):
            return GReason.CONCEPT_NOT_IN_V
        ev_id = step.args["evidence_step"]
        try:
            ev = trace.by_id(int(ev_id))
        except (TypeError, ValueError):
            return GReason.MALFORMED_ARGS
        if ev is None or ev.op is not Op.ASSERT_EVIDENCE:
            return GReason.EVIDENCE_STEP_MISSING
        bad = self._cited_ok(ev, step, trace)
        if bad is not None:
            return bad
        if self.require_entailment and self.entailment is not None:
            node = self.K.nodes[concept]
            hypothesis = f"The person reports {node.label.lower()}."
            score = self.entailment.entails(str(ev.args.get("span", "")), hypothesis)
            if score < self.entailment_threshold:
                return GReason.ENTAILMENT_FAILED
        return GReason.OK

    def _check_edge(self, step, trace, source_norm, labels, asp_res) -> GReason:
        src, dst = str(step.args["src"]), str(step.args["dst"])
        etype = str(step.args["edge_type"])
        if not self.K.has_node(src) or not self.K.has_node(dst):
            return GReason.NODE_NOT_IN_V
        if etype not in self._edge_types:
            return GReason.UNKNOWN_EDGE_TYPE
        if self.K.has_edge(src, dst, etype):
            return GReason.OK
        if self.K.has_edge(dst, src, etype):
            return GReason.EDGE_DIRECTION_REVERSED
        if self.K.edges_between(src, dst):
            return GReason.EDGE_TYPE_MISMATCH
        return GReason.EDGE_NOT_IN_E

    def _check_rule(self, step, trace, source_norm, labels, asp_res) -> GReason:
        rule_id = str(step.args["rule_id"])
        if rule_id not in self._rule_ids:
            return GReason.RULE_NOT_IN_A
        if not asp_res.satisfiable:
            return GReason.RULE_PRECONDITION_UNMET
        axiom = next(a for a in AXIOMS if a.id == rule_id)
        pred = axiom.asp_predicate
        if pred.endswith(")"):
            derivable = pred in asp_res.atoms
        else:
            derivable = asp_res.has(pred) or any(a.startswith(pred + "(") for a in asp_res.atoms)
        if not derivable:
            return GReason.RULE_PRECONDITION_UNMET
        claimed = step.args.get("conclusion")
        if claimed is not None:
            want = str(claimed).strip().lower()
            derived = {a.lower() for a in asp_res.atoms}
            if want not in derived and not any(want in a for a in derived):
                return GReason.RULE_CONCLUSION_NOT_ENTAILED
        return GReason.OK

    def _check_aggregate(self, step, trace, source_norm, labels, asp_res) -> GReason:
        fn = str(step.args["fn"])
        if fn not in ALLOWED_AGGREGATE_FNS:
            return GReason.AGGREGATE_FN_NOT_ALLOWED
        inputs = step.args["inputs"]
        if not isinstance(inputs, list):
            inputs = [inputs]
        resolved = []
        for i in inputs:
            try:
                s = trace.by_id(int(i))
            except (TypeError, ValueError):
                return GReason.MALFORMED_ARGS
            if s is None:
                return GReason.AGGREGATE_INPUT_MISSING
            bad = self._cited_ok(s, step, trace)
            if bad is GReason.FORWARD_REFERENCE:
                return bad
            if bad is not None:
                return GReason.AGGREGATE_INPUT_UNGROUNDED
            resolved.append(s)
        if fn == "count" and "value" in step.args:
            try:
                claimed = int(step.args["value"])
            except (TypeError, ValueError):
                return GReason.MALFORMED_ARGS
            slots = self._criterion_slots(resolved)
            if slots and claimed != len(slots):
                return GReason.AGGREGATE_COUNT_WRONG
            if not slots and claimed != len(resolved):
                return GReason.AGGREGATE_COUNT_WRONG
        return GReason.OK

    @staticmethod
    def _criterion_slots(steps: list[Step]) -> set[str]:
        from ..backbone.asp import NODE_TO_ASP_POLE

        pole_to_slot = {
            "insomnia": "A4", "hypersomnia": "A4",
            "agitation": "A5", "retardation": "A5",
            "worthlessness": "A7", "guilt": "A7",
            "concentration": "A8", "indecisiveness": "A8",
            "death_thoughts": "A9", "suicidal_ideation": "A9",
            "sym_depressed_mood": "A1", "sym_anhedonia": "A2",
            "sym_appetite_weight": "A3", "sym_fatigue": "A6",
        }
        slots: set[str] = set()
        for s in steps:
            c = s.args.get("concept")
            pole = NODE_TO_ASP_POLE.get(str(c))
            if pole and pole in pole_to_slot:
                slots.add(pole_to_slot[pole])
        return slots

    def _check_conclude(self, step, trace, source_norm, labels, asp_res) -> GReason:
        label = normalise_label(step.args["label"], labels) or str(step.args["label"])
        if labels and label not in labels:
            return GReason.LABEL_NOT_IN_SPACE
        support = step.args["support"]
        if not isinstance(support, list):
            support = [support]
        if not support:
            return GReason.SUPPORT_MISSING
        for i in support:
            try:
                s = trace.by_id(int(i))
            except (TypeError, ValueError):
                return GReason.MALFORMED_ARGS
            if s is None:
                return GReason.SUPPORT_MISSING
            bad = self._cited_ok(s, step, trace)
            if bad is GReason.FORWARD_REFERENCE:
                return bad
            if bad is not None:
                return GReason.SUPPORT_UNGROUNDED
        if not asp_res.satisfiable:
            return GReason.CONCLUSION_NOT_DERIVABLE
        if not self._label_derivable(label, asp_res, trace):
            return GReason.CONCLUSION_NOT_DERIVABLE
        return GReason.OK

    _SEVERITY_ORDER = ["none", "mild", "moderate", "modsevere", "severe"]

    def _label_derivable(self, label: str, asp_res, trace: Trace | None = None) -> bool:
        lab = label.strip().lower()

        if self.task == "risk":
            return lab in {x.lower() for x in asp_res.unary("risk_level")}

        if self.task == "severity":
            bands = {x.lower() for x in asp_res.unary("severity_band")}
            if bands:
                return lab in bands
            return self._severity_consistent(lab, asp_res)

        derived = ({x.lower() for x in asp_res.unary("risk_level")}
                   | {x.lower() for x in asp_res.unary("severity_band")}
                   | {x.lower() for x in asp_res.unary("diagnosis")})
        return lab in derived

    def _severity_consistent(self, lab: str, asp_res) -> bool:
        if lab not in self._SEVERITY_ORDER:
            return False
        n = asp_res.int_of("symptom_count") or 0
        idx = self._SEVERITY_ORDER.index(lab)
        if n >= 5 and idx <= 1:
            return False
        if n == 0 and idx >= 3:
            return False
        return True
