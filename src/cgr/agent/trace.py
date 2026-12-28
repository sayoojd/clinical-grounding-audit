"""Typed reasoning traces and their parser (Section III-B)."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class Op(str, Enum):
    ASSERT_EVIDENCE = "ASSERT_EVIDENCE"
    MAP_TO_CONCEPT = "MAP_TO_CONCEPT"
    TRAVERSE_EDGE = "TRAVERSE_EDGE"
    APPLY_RULE = "APPLY_RULE"
    AGGREGATE = "AGGREGATE"
    CONCLUDE = "CONCLUDE"


REQUIRED_ARGS: dict[Op, tuple[str, ...]] = {
    Op.ASSERT_EVIDENCE: ("span",),
    Op.MAP_TO_CONCEPT: ("concept", "evidence_step"),
    Op.TRAVERSE_EDGE: ("src", "dst", "edge_type"),
    Op.APPLY_RULE: ("rule_id",),
    Op.AGGREGATE: ("inputs", "fn"),
    Op.CONCLUDE: ("label", "support"),
}

ALLOWED_AGGREGATE_FNS = {"count", "conjunction", "disjunction", "max", "ordinal_max"}

LABEL_ALIASES: dict[str, str] = {
    "sev_none": "none", "sev_mild": "mild", "sev_moderate": "moderate",
    "sev_modsevere": "modsevere", "sev_severe": "severe",
    "risk_none": "none", "risk_low": "low", "risk_moderate": "moderate",
    "risk_high": "high", "risk_elevated_generic": "high",
}


def normalise_label(raw: object, label_space: list[str] | set[str] | None = None) -> str | None:
    if raw is None:
        return None
    lab = str(raw).strip().strip("\"'` ")
    if label_space and lab in label_space:
        return lab
    low = lab.lower()
    if label_space:
        for l in label_space:
            if l.lower() == low:
                return l
    alias = LABEL_ALIASES.get(low)
    if alias and (not label_space or alias in label_space):
        return alias
    return lab if not label_space else None


@dataclass
class Step:
    step_id: int
    op: Op
    args: dict[str, Any]
    claim: str = ""
    nl: str = ""

    g: int | None = None
    g_reason: str | None = None
    c_hat: float | None = None
    c_null_mu: float | None = None
    c_null_sd: float | None = None
    c_z: float | None = None
    c_pos_mu: float | None = None
    c_pos_sd: float | None = None
    c_z_pos: float | None = None

    def render(self) -> str:
        return self.nl or self.claim or f"{self.op.value}({self.args})"

    def to_dict(self) -> dict[str, Any]:
        d = {
            "step_id": self.step_id,
            "op": self.op.value,
            "args": self.args,
            "claim": self.claim,
            "nl": self.nl,
        }
        for k in ("g", "g_reason", "c_hat", "c_null_mu", "c_null_sd", "c_z",
                  "c_pos_mu", "c_pos_sd", "c_z_pos"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Step":
        return cls(
            step_id=int(d["step_id"]),
            op=Op(d["op"]),
            args=dict(d.get("args", {})),
            claim=d.get("claim", ""),
            nl=d.get("nl", ""),
        )


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self) -> Iterable[Step]:
        return iter(self.steps)

    def __getitem__(self, i: int) -> Step:
        return self.steps[i]

    def by_id(self, step_id: int) -> Step | None:
        for s in self.steps:
            if s.step_id == step_id:
                return s
        return None

    def of_op(self, op: Op) -> list[Step]:
        return [s for s in self.steps if s.op is op]

    def render(self, sep: str = "\n") -> str:
        return sep.join(f"{i + 1}. {s.render()}" for i, s in enumerate(self.steps))

    def concluded_label(self, label_space: list[str] | set[str] | None = None) -> str | None:
        concl = self.of_op(Op.CONCLUDE)
        if not concl:
            return None
        raw = concl[-1].args.get("label")
        return normalise_label(raw, label_space) if label_space else (
            None if raw is None else str(raw))

    def asserted_concepts(self) -> list[str]:
        return [str(s.args["concept"]) for s in self.of_op(Op.MAP_TO_CONCEPT)
                if "concept" in s.args]

    def renumber(self) -> "Trace":
        for i, s in enumerate(self.steps):
            s.step_id = i
        return self

    def hash(self) -> str:
        blob = json.dumps([[s.step_id, s.op.value, s.args] for s in self.steps],
                          sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def to_list(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.steps]

    @classmethod
    def from_list(cls, items: list[dict[str, Any]], meta: dict | None = None) -> "Trace":
        return cls([Step.from_dict(d) for d in items], meta or {})


_STEP_RE = re.compile(
    r"^\s*(?:\d+[\.\)]\s*)?(?P<op>ASSERT_EVIDENCE|MAP_TO_CONCEPT|TRAVERSE_EDGE|APPLY_RULE|"
    r"AGGREGATE|CONCLUDE)\s*\((?P<args>.*)\)\s*(?:#\s*(?P<nl>.*))?$",
    re.IGNORECASE,
)


class TraceParseError(ValueError):
    pass


def parse_trace(text: str, strict: bool = False) -> Trace:
    steps: list[Step] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "//")):
            continue
        m = _STEP_RE.match(line)
        if not m:
            if strict:
                raise TraceParseError(f"unparseable step: {line!r}")
            if re.match(r"^\s*(?:\d+[\.\)]\s*)?[A-Z_]{4,}\s*\(", line):
                steps.append(Step(len(steps), Op.AGGREGATE, {"_malformed": line},
                                  claim=line, nl=line))
            continue
        op = Op(m.group("op").upper())
        args = _parse_args(m.group("args"))
        nl = (m.group("nl") or "").strip()
        steps.append(Step(len(steps), op, args, claim=line, nl=nl or line))
    return Trace(steps)


def _parse_args(s: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    depth, cur, parts = 0, [], []
    in_str: str | None = None
    for ch in s:
        if in_str:
            cur.append(ch)
            if ch == in_str:
                in_str = None
            continue
        if ch in "\"'":
            in_str = ch
            cur.append(ch)
        elif ch in "[({":
            depth += 1
            cur.append(ch)
        elif ch in "])}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))

    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, _, v = part.partition("=")
            key, val = k.strip(), v.strip()
        else:
            key, val = f"_pos{i}", part
        out[key] = _coerce(val)
    return out


def _coerce(v: str) -> Any:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_coerce(x) for x in _split_top(inner)]
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _split_top(s: str) -> list[str]:
    depth, cur, out = 0, [], []
    in_str: str | None = None
    for ch in s:
        if in_str:
            cur.append(ch)
            if ch == in_str:
                in_str = None
            continue
        if ch in "\"'":
            in_str = ch
            cur.append(ch)
        elif ch in "[({":
            depth += 1
            cur.append(ch)
        elif ch in "])}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return [x.strip() for x in out]
