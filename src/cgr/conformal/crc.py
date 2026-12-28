"""The certificate: conformal risk control of the asymmetric clinical loss (Section III-E)."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Sequence

import numpy as np


@dataclass
class AsymmetricLoss:
    labels: list[str]
    under_cost: float = 5.0
    over_cost: float = 1.0
    abstain_cost: float = 0.5
    normalise: bool = True

    def __call__(self, pred: str | None, gold: str) -> float:
        if pred is None:
            return self._norm(self.abstain_cost)
        try:
            p, g = self.labels.index(pred), self.labels.index(gold)
        except ValueError:
            return self._norm(self.under_cost * (len(self.labels) - 1))
        d = p - g
        raw = (-d) * self.under_cost if d < 0 else d * self.over_cost
        return self._norm(raw)

    def _norm(self, raw: float) -> float:
        if not self.normalise:
            return float(raw)
        worst = self.under_cost * (len(self.labels) - 1)
        return float(min(1.0, raw / worst)) if worst > 0 else 0.0

    def describe(self) -> dict[str, Any]:
        return {"under_cost": self.under_cost, "over_cost": self.over_cost,
                "abstain_cost": self.abstain_cost,
                "ratio_under_over": self.under_cost / max(self.over_cost, 1e-9),
                "normalised": self.normalise, "labels": self.labels}


@dataclass
class ConformalSets:
    labels: list[str]
    alpha: float
    qhat: float
    n_cal: int
    temperature: float = 1.0

    @property
    def effective_alpha(self) -> float:
        return float(np.ceil((self.n_cal + 1) * (1 - self.alpha)) / (self.n_cal + 1))

    def predict_set(self, probs: np.ndarray) -> list[str]:
        p = apply_temperature(np.asarray(probs, dtype=float)[None, :],
                              self.temperature)[0]
        return [l for l, pi in zip(self.labels, p) if pi >= 1.0 - self.qhat]

    def to_dict(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "qhat": self.qhat, "n_cal": self.n_cal,
                "temperature": self.temperature,
                "effective_coverage_level": self.effective_alpha}


def confidence_informativeness(
    probs: np.ndarray, gold: Sequence[str], pred: Sequence[str | None],
    labels: list[str],
) -> dict[str, Any]:
    P = np.asarray(probs, dtype=float)
    conf = P.max(axis=1)
    correct = np.array([1 if (p is not None and p == g) else 0
                        for p, g in zip(pred, gold)])
    out: dict[str, Any] = {
        "n": int(len(correct)),
        "accuracy": float(correct.mean()) if len(correct) else None,
        "median_max_prob": float(np.median(conf)) if len(conf) else None,
    }
    if len(set(correct.tolist())) < 2:
        out["auc_confidence_vs_correct"] = None
        out["c3_can_bind"] = None
        out["note"] = "all predictions correct or all incorrect; AUC undefined"
        return out
    order = np.argsort(conf)
    ranks = np.empty(len(conf), dtype=float)
    ranks[order] = np.arange(1, len(conf) + 1)
    n_pos = float(correct.sum())
    n_neg = float(len(correct) - n_pos)
    auc = float((ranks[correct == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    out["auc_confidence_vs_correct"] = auc
    out["c3_can_bind"] = bool(abs(auc - 0.5) > 0.05)
    out["note"] = (
        "confidence is uninformative about correctness (AUC ~ 0.5): C3 cannot do "
        "meaningful work for this model, and the certificate rests on C1 and C2. "
        "Report this rather than presenting a three-condition certificate whose "
        "third condition never binds."
        if not out["c3_can_bind"] else
        "confidence ranks correctness, so conformal sets are informative and C3 binds."
    )
    return out


def fit_temperature(
    cal_probs: np.ndarray, cal_gold: Sequence[str], labels: list[str],
    grid: Sequence[float] = tuple(np.linspace(0.5, 30.0, 60)),
) -> float:
    idx = {l: i for i, l in enumerate(labels)}
    keep = [i for i, g in enumerate(cal_gold) if g in idx]
    y = np.array([idx[cal_gold[i]] for i in keep], dtype=int)
    P = np.clip(np.asarray(cal_probs, dtype=float), 1e-12, 1.0)
    if y.size == 0:
        return 1.0
    logits = np.log(P)[keep]
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        z = logits / t
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        nll = float(-(z[np.arange(len(y)), y] - lse).mean())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    if best_t >= max(grid) - 1e-9:
        pass
    return best_t


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    P = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    z = np.log(P) / max(temperature, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def calibrate_conformal(
    cal_probs: np.ndarray,
    cal_gold: Sequence[str],
    labels: list[str],
    alpha: float = 0.1,
    temperature: float | None = None,
) -> ConformalSets:
    idx = {l: i for i, l in enumerate(labels)}
    if temperature is None:
        temperature = fit_temperature(cal_probs, cal_gold, labels)
    P = apply_temperature(cal_probs, temperature)
    scores = np.array([1.0 - P[i, idx[g]] for i, g in enumerate(cal_gold)])
    n = len(scores)
    if n == 0:
        raise ValueError("empty calibration split")
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    qhat = float(np.quantile(scores, level, method="higher"))
    return ConformalSets(labels=labels, alpha=alpha, qhat=qhat, n_cal=n,
                         temperature=temperature)


@dataclass
class Certificate:
    c1: bool
    c2: bool
    c3: bool
    certified: bool
    reason: str | None
    conformal_set: list[str]
    prediction: str | None
    abstained: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_certificate(
    *,
    all_grounded: bool,
    grf: float | None,
    gamma: float,
    conformal_set: list[str],
    prediction: str | None,
    inert: bool,
) -> Certificate:
    c1 = bool(all_grounded)
    c2 = bool((grf is not None) and (not inert) and grf >= gamma)
    c3 = len(conformal_set) == 1
    certified = c1 and c2 and c3
    reason = None
    if not certified:
        if not c1:
            reason = "symbolic_violation"
        elif inert:
            reason = "inert_trace"
        elif not c2:
            reason = "grf_below_gamma"
        else:
            reason = ("conformal_set_not_singleton" if len(conformal_set) != 1
                      else "unknown")
    return Certificate(
        c1=c1, c2=c2, c3=c3, certified=certified, reason=reason,
        conformal_set=list(conformal_set),
        prediction=prediction if certified else None,
        abstained=not certified,
    )


@dataclass
class CRCResult:
    gamma: float
    alpha: float
    alpha_target: float
    empirical_risk_certified: float
    coverage: float
    n_certified: int
    n_total: int
    qhat: float
    n_cal: int
    effective_coverage_level: float
    loss: dict[str, Any]
    feasible: bool
    note: str = ""
    grid: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_crc(
    cal_probs: np.ndarray,
    cal_gold: Sequence[str],
    cal_grf: Sequence[float | None],
    cal_all_grounded: Sequence[bool],
    cal_inert: Sequence[bool],
    cal_pred: Sequence[str | None],
    labels: list[str],
    loss: AsymmetricLoss,
    alpha_target: float = 0.1,
    gamma_grid: Sequence[float] = tuple(np.round(np.arange(0.0, 1.01, 0.05), 3)),
    alpha_grid: Sequence[float] = (0.05, 0.1, 0.15, 0.2, 0.3),
) -> CRCResult:
    n = len(cal_gold)
    grid: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for alpha in alpha_grid:
        cs = calibrate_conformal(cal_probs, cal_gold, labels, alpha=alpha)
        sets = [cs.predict_set(cal_probs[i]) for i in range(n)]
        for gamma in gamma_grid:
            certified_idx = []
            for i in range(n):
                cert = build_certificate(
                    all_grounded=bool(cal_all_grounded[i]),
                    grf=cal_grf[i],
                    gamma=float(gamma),
                    conformal_set=sets[i],
                    prediction=cal_pred[i],
                    inert=bool(cal_inert[i]),
                )
                if cert.certified:
                    certified_idx.append(i)
            cov = len(certified_idx) / n if n else 0.0
            if certified_idx:
                risk = float(np.mean([loss(cal_pred[i], cal_gold[i]) for i in certified_idx]))
            else:
                risk = 0.0
            row = {"gamma": float(gamma), "alpha": float(alpha), "coverage": cov,
                   "empirical_risk": risk, "n_certified": len(certified_idx),
                   "qhat": cs.qhat, "feasible": bool(risk <= alpha_target and cov > 0)}
            grid.append(row)
            if row["feasible"] and (best is None or cov > best["coverage"]):
                best = {**row, "cs": cs}

    if best is None:
        strictest = max(gamma_grid)
        cs = calibrate_conformal(cal_probs, cal_gold, labels, alpha=min(alpha_grid))
        return CRCResult(
            gamma=float(strictest), alpha=float(min(alpha_grid)),
            alpha_target=alpha_target, empirical_risk_certified=float("nan"),
            coverage=0.0, n_certified=0, n_total=n, qhat=cs.qhat, n_cal=cs.n_cal,
            effective_coverage_level=cs.effective_alpha, loss=loss.describe(),
            feasible=False,
            note=("No (gamma, alpha) on the grid achieves the risk target with non-zero "
                  "coverage. The system cannot certify anything at this alpha_target on "
                  "this calibration split. Reported as-is."),
            grid=grid,
        )

    cs = best.pop("cs")
    return CRCResult(
        gamma=best["gamma"], alpha=best["alpha"], alpha_target=alpha_target,
        empirical_risk_certified=best["empirical_risk"], coverage=best["coverage"],
        n_certified=best["n_certified"], n_total=n, qhat=cs.qhat, n_cal=cs.n_cal,
        effective_coverage_level=cs.effective_alpha, loss=loss.describe(),
        feasible=True, grid=grid,
    )


def risk_coverage_curve(
    scores: Sequence[float],
    preds: Sequence[str | None],
    golds: Sequence[str],
    loss: AsymmetricLoss,
) -> list[dict[str, float]]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    out: list[dict[str, float]] = []
    running = 0.0
    for k, i in enumerate(order, start=1):
        running += loss(preds[i], golds[i])
        out.append({"coverage": k / len(order), "risk": running / k,
                    "threshold": float(scores[i])})
    return out


def coverage_at_risk(curve: Sequence[dict[str, float]], target_risk: float) -> float:
    ok = [p["coverage"] for p in curve if p["risk"] <= target_risk]
    return max(ok) if ok else 0.0


def risk_coverage_auc(curve: Sequence[dict[str, float]]) -> float:
    if len(curve) < 2:
        return float("nan")
    cov = np.array([p["coverage"] for p in curve])
    risk = np.array([p["risk"] for p in curve])
    return float(np.trapezoid(risk, cov)) if hasattr(np, "trapezoid") else float(np.trapz(risk, cov))
