"""GRF and GTI (Section III-D)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Sequence

import numpy as np

from ..agent.trace import Op, Trace
from .ablation import TraceLoad

KNOWLEDGE_OPS = {Op.MAP_TO_CONCEPT, Op.TRAVERSE_EDGE, Op.APPLY_RULE}

DEFAULT_TAU = 2.618

PRIOR_TAU = 1.0


@dataclass
class FaithfulnessMetrics:
    grf: float | None
    ucm: float | None
    gti: float | None
    inert: bool
    total_load: float
    n_steps: int
    n_grounded: int
    n_grounded_inert: int
    grounded_load: float
    ungrounded_load: float
    entailment_rate: float | None
    tau: float
    grf_pos: float | None = None
    gti_pos: float | None = None
    grf_all_ops: float | None = None
    n_knowledge_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_metrics(
    trace: Trace,
    load: TraceLoad,
    tau: float = DEFAULT_TAU,
    inert_threshold: float | None = None,
) -> FaithfulnessMetrics:
    steps = trace.steps
    n = len(steps)
    if n == 0:
        return FaithfulnessMetrics(None, None, None, True, 0.0, 0, 0, 0, 0.0, 0.0, None, tau)

    missing_g = [s.step_id for s in steps if s.g is None]
    if missing_g:
        raise ValueError(f"g(s) not computed for steps {missing_g}; run the verifier first")
    missing_c = [s.step_id for s in steps if s.c_hat is None]
    if missing_c:
        raise ValueError(f"ĉ(s) not computed for steps {missing_c}; run the estimator first")

    g = np.array([float(s.g) for s in steps])
    c = np.array([float(s.c_hat) for s in steps])
    cz = np.array([float(s.c_z) for s in steps])
    cz_pos = np.array([float(s.c_z_pos) for s in steps])

    total = float(c.sum())
    inert = load.inert if inert_threshold is None else total < inert_threshold

    is_knowledge = np.array([1.0 if s.op in KNOWLEDGE_OPS else 0.0 for s in steps])
    grounded_load = float((is_knowledge * g * c).sum())
    ungrounded_load = float(total - grounded_load)
    n_grounded = int((is_knowledge * g).sum())
    n_knowledge = int(is_knowledge.sum())

    if inert or total <= 0:
        grf = ucm = None
    else:
        grf = grounded_load / total
        ucm = 1.0 - grf
    grf_pos = None

    grf_all_ops = (float((g * c).sum()) / total) if (not inert and total > 0) else None

    if n_grounded == 0:
        gti = None
        gti_pos = None
        n_grounded_inert = 0
    else:
        mask = (g == 1) & (is_knowledge == 1)
        n_grounded_inert = int((cz[mask] < tau).sum())
        gti = n_grounded_inert / n_grounded
        gti_pos = float((cz_pos[mask] < tau).sum()) / n_grounded

    entailment_rate = (n_grounded / n_knowledge) if n_knowledge else None

    return FaithfulnessMetrics(
        grf=grf,
        ucm=ucm,
        gti=gti,
        inert=bool(inert),
        total_load=total,
        n_steps=n,
        n_grounded=n_grounded,
        n_grounded_inert=n_grounded_inert,
        grounded_load=grounded_load,
        ungrounded_load=ungrounded_load,
        entailment_rate=entailment_rate,
        tau=tau,
        grf_pos=grf_pos,
        gti_pos=gti_pos,
        grf_all_ops=grf_all_ops,
        n_knowledge_steps=n_knowledge,
    )


@dataclass
class CorpusFaithfulness:
    n: int
    n_inert: int
    inert_rate: float
    grf_mean: float | None
    grf_std: float | None
    gti_mean: float | None
    gti_std: float | None
    ucm_mean: float | None
    entailment_rate_mean: float | None
    n_no_knowledge_steps: int
    mean_steps: float
    mean_total_load: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate(metrics: Sequence[FaithfulnessMetrics]) -> CorpusFaithfulness:
    n = len(metrics)
    if n == 0:
        return CorpusFaithfulness(0, 0, 0.0, None, None, None, None, None, None, 0, 0.0, 0.0)
    inert = [m for m in metrics if m.inert]
    grf = [m.grf for m in metrics if m.grf is not None]
    gti = [m.gti for m in metrics if m.gti is not None]
    ucm = [m.ucm for m in metrics if m.ucm is not None]
    return CorpusFaithfulness(
        n=n,
        n_inert=len(inert),
        inert_rate=len(inert) / n,
        grf_mean=float(np.mean(grf)) if grf else None,
        grf_std=float(np.std(grf, ddof=1)) if len(grf) > 1 else None,
        gti_mean=float(np.mean(gti)) if gti else None,
        gti_std=float(np.std(gti, ddof=1)) if len(gti) > 1 else None,
        ucm_mean=float(np.mean(ucm)) if ucm else None,
        entailment_rate_mean=(float(np.mean(_ent)) if (_ent := [m.entailment_rate
                              for m in metrics if m.entailment_rate is not None]) else None),
        n_no_knowledge_steps=sum(1 for m in metrics if m.entailment_rate is None),
        mean_steps=float(np.mean([m.n_steps for m in metrics])),
        mean_total_load=float(np.mean([m.total_load for m in metrics])),
    )


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    if v.size == 1:
        return (float(v[0]), float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return (float(v.mean()),
            float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))
