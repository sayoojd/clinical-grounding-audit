from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

SATURATION_MAX_PROB = 0.99
DEGENERATE_ZERO_FRACTION = 0.5
SUSPICIOUS_INERT_RATE = 0.6

PROBABILITY_SCALE_DIVERGENCES = {"tvd", "jsd", "nldd"}


@dataclass
class MetricHealth:
    n_records: int = 0
    median_max_prob: float | None = None
    frac_saturated: float | None = None
    median_label_entropy: float | None = None
    frac_steps_zero_load: float | None = None
    median_total_load: float | None = None
    inert_rate: float | None = None
    load_scale_iqr_ratio: float | None = None
    divergence: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["ok"] = self.ok
        return d

    def report(self) -> str:
        if self.ok:
            return f"metric health OK (divergence={self.divergence})"
        return ("METRIC HEALTH WARNINGS:\n  - " + "\n  - ".join(self.warnings))


def check_metric_health(records: Sequence[dict[str, Any]], divergence: str) -> MetricHealth:
    h = MetricHealth(n_records=len(records), divergence=divergence)
    if not records:
        h.warnings.append("no records: nothing was measured")
        return h

    probs = [r["label_probs"] for r in records if r.get("label_probs")]
    if probs:
        P = np.asarray(probs, dtype=float)
        mx = P.max(axis=1)
        ent = -(P * np.log(np.clip(P, 1e-12, 1.0))).sum(axis=1)
        h.median_max_prob = float(np.median(mx))
        h.frac_saturated = float(np.mean(mx > SATURATION_MAX_PROB))
        h.median_label_entropy = float(np.median(ent))
        if h.frac_saturated > 0.5 and divergence in PROBABILITY_SCALE_DIVERGENCES:
            h.warnings.append(
                f"SATURATED label distribution ({h.frac_saturated:.0%} of records above "
                f"max-prob {SATURATION_MAX_PROB}) measured with the PROBABILITY-scale "
                f"divergence {divergence!r}. ĉ has almost no resolution in this regime "
                f"and inert rates will be inflated. Use a logit-scale divergence "
                f"(logit_l1)."
            )

    ch = [s.get("c_hat") for r in records for s in (r.get("trace") or [])
          if s.get("c_hat") is not None]
    if ch:
        arr = np.asarray(ch, dtype=float)
        h.frac_steps_zero_load = float(np.mean(arr <= 1e-12))
        if h.frac_steps_zero_load > DEGENERATE_ZERO_FRACTION:
            h.warnings.append(
                f"{h.frac_steps_zero_load:.0%} of steps have ĉ == 0. The divergence is "
                f"not resolving individual steps; GRF and GTI are unreliable."
            )

    tl = [r["total_load"] for r in records if r.get("total_load") is not None]
    if tl:
        t = np.asarray(tl, dtype=float)
        h.median_total_load = float(np.median(t))
        q1, q3 = np.percentile(t, [25, 75])
        h.load_scale_iqr_ratio = float(q3 / q1) if q1 > 0 else None

    inert = [bool(r.get("inert")) for r in records if "inert" in r]
    if inert:
        h.inert_rate = float(np.mean(inert))
        if h.inert_rate > SUSPICIOUS_INERT_RATE:
            h.warnings.append(
                f"inert rate {h.inert_rate:.0%} is very high. This may be a real "
                f"finding (traces that do no causal work) OR a metric failure. Check "
                f"median_max_prob and frac_steps_zero_load before reporting it as a "
                f"finding."
            )
    return h
