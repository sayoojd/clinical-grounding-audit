from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Sequence

import numpy as np
from scipy import stats as sps


@dataclass
class TestResult:
    name: str
    statistic: float
    p_value: float
    p_corrected: float | None
    effect_size: float
    effect_name: str
    n: int
    ci_low: float | None = None
    ci_high: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return (float("nan"),) * 3
    if v.size == 1:
        return (float(v[0]), float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return (float(v.mean()),
            float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def bootstrap_diff_ci(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
    alpha: float = 0.05, seed: int = 0, paired: bool = True,
) -> tuple[float, float, float]:
    A = np.asarray([x for x in a if x is not None], dtype=float)
    B = np.asarray([x for x in b if x is not None], dtype=float)
    rng = np.random.default_rng(seed)
    if paired:
        if len(A) != len(B):
            raise ValueError("paired bootstrap requires equal-length samples")
        d = A - B
        idx = rng.integers(0, d.size, size=(n_boot, d.size))
        boots = d[idx].mean(axis=1)
        point = float(d.mean())
    else:
        ia = rng.integers(0, A.size, size=(n_boot, A.size))
        ib = rng.integers(0, B.size, size=(n_boot, B.size))
        boots = A[ia].mean(axis=1) - B[ib].mean(axis=1)
        point = float(A.mean() - B.mean())
    return (point,
            float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    A = np.asarray(a, dtype=float)
    B = np.asarray(b, dtype=float)
    if A.size == 0 or B.size == 0:
        return float("nan")
    gt = (A[:, None] > B[None, :]).sum()
    lt = (A[:, None] < B[None, :]).sum()
    return float((gt - lt) / (A.size * B.size))


def cohens_d(a: Sequence[float], b: Sequence[float], paired: bool = False) -> float:
    A = np.asarray(a, dtype=float)
    B = np.asarray(b, dtype=float)
    if paired:
        d = A - B
        sd = d.std(ddof=1)
        return float(d.mean() / sd) if sd > 0 else float("nan")
    na, nb = A.size, B.size
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * A.var(ddof=1) + (nb - 1) * B.var(ddof=1)) / (na + nb - 2))
    return float((A.mean() - B.mean()) / sp) if sp > 0 else float("nan")


def interpret_cliffs_delta(d: float) -> str:
    a = abs(d)
    if np.isnan(a):
        return "undefined"
    return "negligible" if a < 0.147 else "small" if a < 0.33 else \
        "medium" if a < 0.474 else "large"


def mcnemar_test(a_correct: Sequence[int], b_correct: Sequence[int],
                 name: str = "mcnemar") -> TestResult:
    A = np.asarray(a_correct, dtype=int)
    B = np.asarray(b_correct, dtype=int)
    n01 = int(((A == 0) & (B == 1)).sum())
    n10 = int(((A == 1) & (B == 0)).sum())
    n_disc = n01 + n10
    if n_disc == 0:
        return TestResult(name, 0.0, 1.0, None, 1.0, "odds_ratio", len(A),
                          note="no discordant pairs")
    p = float(sps.binomtest(n10, n_disc, 0.5).pvalue)
    odds = (n10 + 0.5) / (n01 + 0.5)
    return TestResult(name, float(n10), p, None, float(odds), "odds_ratio", len(A),
                      note=f"discordant: A-only={n10}, B-only={n01}")


def wilcoxon_test(a: Sequence[float], b: Sequence[float],
                  name: str = "wilcoxon") -> TestResult:
    A = np.asarray(a, dtype=float)
    B = np.asarray(b, dtype=float)
    mask = ~(np.isnan(A) | np.isnan(B))
    A, B = A[mask], B[mask]
    if A.size < 2 or np.allclose(A, B):
        return TestResult(name, 0.0, 1.0, None, 0.0, "cliffs_delta", int(A.size),
                          note="identical or too few paired observations")
    stat, p = sps.wilcoxon(A, B, zero_method="wilcox", alternative="two-sided")
    return TestResult(name, float(stat), float(p), None,
                      cliffs_delta(A, B), "cliffs_delta", int(A.size))


def permutation_test(
    a: Sequence[float], b: Sequence[float], n_perm: int = 10_000,
    seed: int = 0, paired: bool = True, name: str = "permutation",
) -> TestResult:
    A = np.asarray([x for x in a if x is not None], dtype=float)
    B = np.asarray([x for x in b if x is not None], dtype=float)
    rng = np.random.default_rng(seed)
    if paired:
        n = min(A.size, B.size)
        A, B = A[:n], B[:n]
        d = A - B
        obs = float(d.mean())
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        null = (signs * d).mean(axis=1)
    else:
        obs = float(A.mean() - B.mean())
        pool = np.concatenate([A, B])
        null = np.empty(n_perm)
        for i in range(n_perm):
            rng.shuffle(pool)
            null[i] = pool[: A.size].mean() - pool[A.size :].mean()
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    p = max(p, 1.0 / (n_perm + 1))
    return TestResult(name, obs, p, None,
                      cliffs_delta(A, B), "cliffs_delta", int(min(A.size, B.size)))


def holm_bonferroni(results: Sequence[TestResult], alpha: float = 0.05) -> list[TestResult]:
    order = sorted(range(len(results)), key=lambda i: results[i].p_value)
    m = len(results)
    out = list(results)
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * results[i].p_value)
        adj = max(adj, prev)
        prev = adj
        r = results[i]
        out[i] = TestResult(r.name, r.statistic, r.p_value, adj, r.effect_size,
                            r.effect_name, r.n, r.ci_low, r.ci_high, r.note)
    return out


def ordinal_metrics(preds: Sequence[str | None], golds: Sequence[str],
                    labels: list[str]) -> dict[str, Any]:
    idx = {l: i for i, l in enumerate(labels)}
    pairs = [(idx[p], idx[g]) for p, g in zip(preds, golds)
             if p in idx and g in idx]
    n_abstain = sum(1 for p in preds if p is None)
    if not pairs:
        return {"n": len(golds), "n_answered": 0, "n_abstained": n_abstain,
                "accuracy": None, "mae": None, "rmse": None, "ccc": None,
                "macro_f1": None, "per_class": {}}
    P = np.array([p for p, _ in pairs], dtype=float)
    G = np.array([g for _, g in pairs], dtype=float)
    acc = float((P == G).mean())
    mae = float(np.abs(P - G).mean())
    rmse = float(np.sqrt(((P - G) ** 2).mean()))
    if P.std() > 0 and G.std() > 0:
        cov = float(((P - P.mean()) * (G - G.mean())).mean())
        ccc = float(2 * cov / (P.var() + G.var() + (P.mean() - G.mean()) ** 2))
    else:
        ccc = float("nan")
    per_class: dict[str, dict[str, float]] = {}
    f1s = []
    for i, lab in enumerate(labels):
        tp = float(((P == i) & (G == i)).sum())
        fp = float(((P == i) & (G != i)).sum())
        fn = float(((P != i) & (G == i)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        support = int((G == i).sum())
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1,
                          "support": support}
        if support > 0:
            f1s.append(f1)
    return {
        "n": len(golds), "n_answered": len(pairs), "n_abstained": n_abstain,
        "accuracy": acc, "mae": mae, "rmse": rmse, "ccc": ccc,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "graded_ordinal_error": mae,
        "per_class": per_class,
    }
