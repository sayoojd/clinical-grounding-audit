"""Answer-set execution of the decision rules A (backbone/rules.lp)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable

import clingo

RULES_PATH = os.environ.get(
    "CGR_RULES_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "backbone", "rules.lp"),
)


@dataclass
class AspResult:
    satisfiable: bool
    atoms: set[str] = field(default_factory=set)
    unsat_reason: str | None = None

    def has(self, atom: str) -> bool:
        return atom in self.atoms

    def unary(self, pred: str) -> list[str]:
        out = []
        for a in self.atoms:
            if a.startswith(pred + "(") and a.endswith(")"):
                inner = a[len(pred) + 1 : -1]
                if "," not in inner:
                    out.append(inner)
        return sorted(out)

    def binary(self, pred: str) -> list[tuple[str, str]]:
        out = []
        for a in self.atoms:
            if a.startswith(pred + "(") and a.endswith(")"):
                inner = a[len(pred) + 1 : -1]
                depth, cut = 0, -1
                for i, ch in enumerate(inner):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                    elif ch == "," and depth == 0:
                        cut = i
                        break
                if cut > 0:
                    out.append((inner[:cut], inner[cut + 1 :]))
        return sorted(out)

    def int_of(self, pred: str) -> int | None:
        vals = self.unary(pred)
        for v in vals:
            try:
                return int(v)
            except ValueError:
                continue
        return None


class AspEngine:
    def __init__(self, rules_path: str | None = None) -> None:
        self.rules_path = os.path.abspath(rules_path or RULES_PATH)
        if not os.path.exists(self.rules_path):
            raise FileNotFoundError(f"ASP rules not found: {self.rules_path}")
        with open(self.rules_path, encoding="utf-8") as fh:
            self.program = fh.read()

    def solve(self, facts: Iterable[str], extra_program: str = "") -> AspResult:
        ctl = clingo.Control(["--models=1", "--warn=none"])
        fact_block = "\n".join(f"{f}." for f in facts)
        try:
            ctl.add("base", [], self.program + "\n" + fact_block + "\n" + extra_program)
            ctl.ground([("base", [])])
        except RuntimeError as exc:
            return AspResult(False, unsat_reason=f"grounding_error: {exc}")

        atoms: set[str] = set()
        found = False
        with ctl.solve(yield_=True) as handle:
            for model in handle:
                found = True
                atoms = {str(s) for s in model.symbols(shown=True)}
                break
        if not found:
            return AspResult(False, unsat_reason="integrity_constraint_violated")
        return AspResult(True, atoms)


NODE_TO_ASP_POLE: dict[str, str] = {
    "SYM_depressed_mood": "sym_depressed_mood",
    "SYM_anhedonia": "sym_anhedonia",
    "SYM_appetite_weight": "sym_appetite_weight",
    "SYM_insomnia": "insomnia",
    "SYM_hypersomnia": "hypersomnia",
    "SYM_psychomotor_agitation": "agitation",
    "SYM_psychomotor_retardation": "retardation",
    "SYM_fatigue": "sym_fatigue",
    "SYM_worthlessness": "worthlessness",
    "SYM_guilt": "guilt",
    "SYM_concentration": "concentration",
    "SYM_indecisiveness": "indecisiveness",
    "SYM_death_thoughts": "death_thoughts",
    "SYM_suicidal_ideation": "suicidal_ideation",
}

NODE_TO_ASP_RISK_FACTOR: dict[str, str] = {
    "RF_hopelessness": "hopelessness",
    "RF_social_isolation": "social_isolation",
    "RF_substance_use": "substance_use",
    "RF_means_access": "means_access",
    "SYM_hx_attempt": "hx_attempt",
}

NODE_TO_ASP_EXCLUSION: dict[str, str] = {
    "EXCL_bipolar": "bipolar",
    "EXCL_schizophrenia": "schizophrenia",
    "EXCL_substance_induced": "substance_induced",
}

NODE_TO_IDEATION_LEVEL: dict[str, int] = {
    "SYM_wish_dead": 1,
    "SYM_nonspecific_ideation": 2,
    "SYM_ideation_with_method": 3,
    "SYM_ideation_with_intent": 4,
    "SYM_ideation_with_plan": 5,
}

NODE_TO_BEHAVIOR: dict[str, str] = {
    "SYM_suicidal_behavior": "preparatory",
    "SYM_suicide_attempt": "attempt",
}

ASP_POLE_TO_NODE = {v: k for k, v in NODE_TO_ASP_POLE.items()}


def facts_from_assertions(
    present_nodes: Iterable[str],
    *,
    duration_weeks: int | None = None,
    impairment: bool = False,
    phq8_total: int | None = None,
    derived_from_phq8: Iterable[str] = (),
) -> list[str]:
    facts: list[str] = []
    for nid in present_nodes:
        if nid in NODE_TO_ASP_POLE:
            facts.append(f"present({NODE_TO_ASP_POLE[nid]})")
        if nid in NODE_TO_ASP_RISK_FACTOR:
            facts.append(f"risk_factor({NODE_TO_ASP_RISK_FACTOR[nid]})")
        if nid in NODE_TO_ASP_EXCLUSION:
            facts.append(f"exclusion({NODE_TO_ASP_EXCLUSION[nid]})")
        if nid in NODE_TO_BEHAVIOR:
            facts.append(f"behavior({NODE_TO_BEHAVIOR[nid]})")
    levels = [NODE_TO_IDEATION_LEVEL[n] for n in present_nodes if n in NODE_TO_IDEATION_LEVEL]
    if levels:
        facts.append(f"ideation_level({max(levels)})")
    if duration_weeks is not None:
        facts.append(f"duration_weeks({int(duration_weeks)})")
    if impairment:
        facts.append("impairment")
    if phq8_total is not None:
        facts.append(f"phq8_total({int(phq8_total)})")
    for d in derived_from_phq8:
        facts.append(f"derived_from_phq8({d})")
    return sorted(set(facts))
