from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cgr.eval.analyze import (
    effective_correct,
    eval_set_ids,
    load_all,
    pooled_records,
)
from src.cgr.faithful.metrics import KNOWLEDGE_OPS

DATASETS = ("edaic", "c_ssrs")
MIN_TRACES = 40
MIN_CLASS = 5
N_BOOT = 10_000
N_PERM = 10_000
SEED = 0
OUT = "paper/tables/grf_accuracy_real.json"

_KOPS = {o.value for o in KNOWLEDGE_OPS}


def trace_metrics(rec: dict[str, Any]) -> dict[str, Any] | None:
    steps = rec.get("trace") or []
    if not steps:
        return None
    ch = [s.get("c_hat") for s in steps]
    if any(c is None for c in ch):
        return None
    gs = [s.get("g") for s in steps]
    know = [i for i, s in enumerate(steps) if s.get("op") in _KOPS]
    grounded = [i for i in know if gs[i] == 1]
    total = float(sum(ch))
    ktotal = float(sum(ch[i] for i in know))
    num = float(sum(ch[i] for i in grounded))
    grf = None if (rec.get("inert") or total <= 0) else num / total
    grf_k = None if (rec.get("inert") or ktotal <= 0) else num / ktotal
    correct = effective_correct(rec)
    labels = rec.get("labels") or []
    pred, gold = rec.get("prediction"), rec.get("gold")
    signed = None
    if labels and pred in labels and gold in labels:
        signed = labels.index(pred) - labels.index(gold)
    return {
        "example_id": rec.get("example_id"),
        "grf": grf,
        "grf_k": grf_k,
        "correct": correct,
        "pred_ordinal": labels.index(pred) if labels and pred in labels else None,
        "gold_ordinal": labels.index(gold) if labels and gold in labels else None,
        "signed_ordinal_error": signed,
        "n_steps": len(steps),
        "n_knowledge_steps": len(know),
        "abstained": bool(rec.get("abstained")),
    }


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z, p = 1.959963985, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def r_pvalue(r: float, n: int) -> float:
    from scipy import stats
    if not np.isfinite(r) or n < 4 or abs(r) >= 1:
        return float("nan")
    t = r * math.sqrt((n - 2) / (1 - r * r))
    return float(2 * stats.t.sf(abs(t), n - 2))


def boot_r_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
              n_boot: int = N_BOOT) -> list[float]:
    n = len(x)
    if n < 5:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, n, size=(n_boot, n))
    xs, ys = x[idx], y[idx]
    xs = xs - xs.mean(1, keepdims=True)
    ys = ys - ys.mean(1, keepdims=True)
    den = np.sqrt((xs * xs).sum(1) * (ys * ys).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rs = (xs * ys).sum(1) / den
    rs = rs[np.isfinite(rs)]
    if rs.size == 0:
        return [float("nan"), float("nan")]
    return [round(float(np.percentile(rs, 2.5)), 4),
            round(float(np.percentile(rs, 97.5)), 4)]


def boot_diff_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                 n_boot: int = N_BOOT) -> list[float]:
    if len(a) < 2 or len(b) < 2:
        return [float("nan"), float("nan")]
    da = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(1)
    d = da - db
    return [round(float(np.percentile(d, 2.5)), 4),
            round(float(np.percentile(d, 97.5)), 4)]


def perm_p(vals: np.ndarray, labels: np.ndarray, rng: np.random.Generator,
           n_perm: int = N_PERM) -> float:
    if len(vals) < 5:
        return float("nan")
    obs = abs(vals[labels == 1].mean() - vals[labels == 0].mean())
    k = int(labels.sum())
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(vals))
        d = abs(vals[perm[:k]].mean() - vals[perm[k:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if len(x) < 5 or np.std(z) == 0:
        return pearson(x, y)
    A = np.column_stack([np.ones(len(z)), z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return pearson(rx, ry)


def rank_bins(vals: np.ndarray, k: int) -> np.ndarray:
    n = len(vals)
    order = np.argsort(vals, kind="stable")
    out = np.empty(n, dtype=int)
    for b, part in enumerate(np.array_split(order, k)):
        out[part] = b
    return out


def quartile_table(vals: np.ndarray, correct: np.ndarray,
                   rng: np.random.Generator) -> dict[str, Any]:
    idx = rank_bins(vals, 4)
    rows = []
    for q in range(4):
        m = idx == q
        n = int(m.sum())
        if n == 0:
            rows.append({"quartile": q + 1, "n": 0})
            continue
        k = int(correct[m].sum())
        rows.append({
            "quartile": q + 1,
            "grf_range": [round(float(vals[m].min()), 4), round(float(vals[m].max()), 4)],
            "n": n, "n_correct": k, "accuracy": round(k / n, 4), "ci95": wilson(k, n),
        })
    top, bot = correct[idx == 3], correct[idx == 0]
    d = (float(top.mean() - bot.mean())
         if len(top) and len(bot) else float("nan"))
    out = {
        "binning": "by rank (ties split at bin boundaries; see rank_bins)",
        "rows": rows,
        "acc_q4_minus_q1": round(d, 4) if np.isfinite(d) else None,
        "acc_q4_minus_q1_ci95": boot_diff_ci(top.astype(float), bot.astype(float), rng),
    }
    z, p = correct[vals <= 0], correct[vals > 0]
    out["zero_vs_positive"] = {
        "n_zero": int(len(z)), "n_positive": int(len(p)),
        "acc_zero": round(float(z.mean()), 4) if len(z) else None,
        "acc_positive": round(float(p.mean()), 4) if len(p) else None,
        "acc_diff_positive_minus_zero":
            round(float(p.mean() - z.mean()), 4) if len(z) and len(p) else None,
        "acc_diff_ci95": (boot_diff_ci(p.astype(float), z.astype(float), rng)
                          if len(z) >= 5 and len(p) >= 5 else None),
    }
    return out


def split_stats(vals: np.ndarray, correct: np.ndarray, rng: np.random.Generator,
                with_perm: bool = True) -> dict[str, Any]:
    n = len(vals)
    a, b = vals[correct == 1], vals[correct == 0]
    r = pearson(vals, correct.astype(float))
    out = {
        "n": n, "n_correct": int(correct.sum()),
        "accuracy": round(float(correct.mean()), 4),
        "r_pointbiserial": round(r, 4) if np.isfinite(r) else None,
        "r_ci95": boot_r_ci(vals, correct.astype(float), rng),
        "r_p": round(r_pvalue(r, n), 4),
        "mean_correct": round(float(a.mean()), 4) if len(a) else None,
        "mean_incorrect": round(float(b.mean()), 4) if len(b) else None,
        "sd_correct": round(float(a.std(ddof=1)), 4) if len(a) > 1 else None,
        "sd_incorrect": round(float(b.std(ddof=1)), 4) if len(b) > 1 else None,
        "mean_diff": round(float(a.mean() - b.mean()), 4) if len(a) and len(b) else None,
        "mean_diff_ci95": boot_diff_ci(a, b, rng),
    }
    from scipy.stats import rankdata
    rs = pearson(rankdata(vals), correct.astype(float))
    out["r_spearman"] = round(rs, 4) if np.isfinite(rs) else None
    if with_perm:
        out["mean_diff_p_perm"] = round(perm_p(vals, correct, rng), 4)
    return out


def analyse_system(ds: str, sysname: str, rows: list[dict[str, Any]],
                   eval_ids: set[str] | None) -> dict[str, Any] | None:
    rng = np.random.default_rng(SEED)
    answered = [r for r in rows if r["correct"] is not None]
    usable = [r for r in answered if r["grf"] is not None]
    if len(usable) < MIN_TRACES:
        return None
    correct = np.array([r["correct"] for r in usable])
    if correct.sum() < MIN_CLASS or (len(correct) - correct.sum()) < MIN_CLASS:
        return None
    grf = np.array([r["grf"] for r in usable], dtype=float)
    if np.std(grf) == 0:
        return None
    length = np.array([r["n_steps"] for r in usable], dtype=float)
    ksteps = np.array([r["n_knowledge_steps"] for r in usable], dtype=float)

    out: dict[str, Any] = {
        "dataset": ds, "system": sysname,
        "n_traces_pooled": len(rows),
        "n_abstained": sum(1 for r in rows if r["correct"] is None),
        "n_inert_or_unscored": sum(1 for r in answered if r["grf"] is None),
        "n_analysed": len(usable),
        "grf": split_stats(grf, correct, rng),
        "grf_mean": round(float(grf.mean()), 4),
    }

    kmask = np.array([r["grf_k"] is not None for r in usable])
    if kmask.sum() >= MIN_TRACES:
        gk = np.array([r["grf_k"] for r in usable if r["grf_k"] is not None], dtype=float)
        ck = correct[kmask]
        if np.std(gk) > 0 and ck.sum() >= MIN_CLASS and (len(ck) - ck.sum()) >= MIN_CLASS:
            out["grf_k"] = split_stats(gk, ck, rng)
            out["grf_k"]["n_no_knowledge_step_excluded"] = int((~kmask).sum())
            out["grf_k_mean"] = round(float(gk.mean()), 4)
            out["grf_k_quartiles"] = quartile_table(gk, ck, rng)

    out["grf_quartiles"] = quartile_table(grf, correct, rng)

    r_gl = pearson(grf, length)
    r_gk = pearson(grf, ksteps)
    r_cl = pearson(correct.astype(float), length)
    conf: dict[str, Any] = {
        "r_grf_length": round(r_gl, 4) if np.isfinite(r_gl) else None,
        "r_grf_n_knowledge_steps": round(r_gk, 4) if np.isfinite(r_gk) else None,
        "r_correct_length": round(r_cl, 4) if np.isfinite(r_cl) else None,
        "partial_r_grf_correct_given_length":
            round(partial_r(grf, correct.astype(float), length), 4),
        "partial_r_grf_correct_given_n_knowledge_steps":
            round(partial_r(grf, correct.astype(float), ksteps), 4),
        "mean_length_correct": round(float(length[correct == 1].mean()), 3),
        "mean_length_incorrect": round(float(length[correct == 0].mean()), 3),
    }
    if "grf_k" in out:
        gk_full = np.array([r["grf_k"] if r["grf_k"] is not None else np.nan
                            for r in usable], dtype=float)
        m = np.isfinite(gk_full)
        conf["partial_r_grfk_correct_given_length"] = round(
            partial_r(gk_full[m], correct[m].astype(float), length[m]), 4)

    tid = rank_bins(length, 3)
    ter = []
    for t in range(3):
        m = tid == t
        n = int(m.sum())
        row: dict[str, Any] = {
            "tercile": t + 1, "n": n,
            "length_range": [int(length[m].min()), int(length[m].max())] if n else None,
        }
        if n >= 10 and 0 < correct[m].sum() < n:
            sub = split_stats(grf[m], correct[m], rng, with_perm=False)
            row.update({k: sub[k] for k in
                        ("accuracy", "r_pointbiserial", "r_ci95", "mean_correct",
                         "mean_incorrect", "mean_diff", "mean_diff_ci95")})
            row["n_correct"] = int(correct[m].sum())
        ter.append(row)
    conf["length_terciles"] = ter
    out["length_control"] = conf

    from scipy.stats import rankdata
    diag: dict[str, Any] = {}
    po = np.array([r["pred_ordinal"] if r["pred_ordinal"] is not None else np.nan
                   for r in usable], dtype=float)
    se = np.array([r["signed_ordinal_error"] if r["signed_ordinal_error"] is not None
                   else np.nan for r in usable], dtype=float)
    go = np.array([r["gold_ordinal"] if r["gold_ordinal"] is not None else np.nan
                   for r in usable], dtype=float)
    for name, arr in (("rho_grf_predicted_band", po),
                      ("rho_grf_gold_band", go),
                      ("rho_grf_signed_ordinal_error", se)):
        m = np.isfinite(arr)
        v = (pearson(rankdata(grf[m]), rankdata(arr[m]))
             if m.sum() >= 10 and np.std(arr[m]) > 0 else float("nan"))
        diag[name] = round(v, 4) if np.isfinite(v) else None
    mg = np.isfinite(go)
    diag["partial_r_grf_correct_given_gold_band"] = (
        round(partial_r(grf[mg], correct[mg].astype(float), go[mg]), 4)
        if mg.sum() >= 10 and np.std(go[mg]) > 0 else None)
    abst = [r for r in rows if r["abstained"] and r["grf"] is not None]
    if len(abst) >= 5:
        diag["mean_grf_abstained"] = round(
            float(np.mean([r["grf"] for r in abst])), 4)
        diag["mean_grf_answered"] = round(float(grf.mean()), 4)
        diag["n_abstained_scored"] = len(abst)
    out["diagnostics"] = diag

    if eval_ids is not None:
        sub = [r for r in usable if r["example_id"] in eval_ids]
        if len(sub) >= MIN_TRACES:
            g2 = np.array([r["grf"] for r in sub], dtype=float)
            c2 = np.array([r["correct"] for r in sub])
            if np.std(g2) > 0 and 0 < c2.sum() < len(c2):
                r2 = pearson(g2, c2.astype(float))
                out["eval_set_only"] = {
                    "n": len(sub), "accuracy": round(float(c2.mean()), 4),
                    "r_pointbiserial": round(r2, 4) if np.isfinite(r2) else None,
                    "r_ci95": boot_r_ci(g2, c2.astype(float), rng),
                }
    return out


def fisher_pool(rs: Sequence[float], ns: Sequence[int]) -> dict[str, Any]:
    z = np.arctanh(np.clip(np.array(rs, dtype=float), -0.999999, 0.999999))
    w = np.array(ns, dtype=float) - 3
    zbar = float((w * z).sum() / w.sum())
    se = float(1 / math.sqrt(w.sum()))
    q = float((w * (z - zbar) ** 2).sum())
    df = len(rs) - 1
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
    from scipy import stats
    return {
        "k_systems": len(rs),
        "r_fixed_effect": round(float(np.tanh(zbar)), 4),
        "ci95": [round(float(np.tanh(zbar - 1.959964 * se)), 4),
                 round(float(np.tanh(zbar + 1.959964 * se)), 4)],
        "p": round(float(2 * stats.norm.sf(abs(zbar / se))), 4),
        "Q": round(q, 3), "df": df, "I2_pct": round(i2, 1),
        "n_positive_r": int(sum(1 for r in rs if r > 0)),
        "sign_test_p": round(float(stats.binomtest(
            sum(1 for r in rs if r > 0), len(rs), 0.5).pvalue), 4),
        "leave_one_out_r_range": [
            round(float(np.tanh(min(
                (w[np.arange(len(rs)) != i] * z[np.arange(len(rs)) != i]).sum()
                / w[np.arange(len(rs)) != i].sum() for i in range(len(rs))))), 4),
            round(float(np.tanh(max(
                (w[np.arange(len(rs)) != i] * z[np.arange(len(rs)) != i]).sum()
                / w[np.arange(len(rs)) != i].sum() for i in range(len(rs))))), 4),
        ] if len(rs) > 2 else None,
    }


def cluster_bootstrap(per_system: dict[tuple[str, str], dict[str, tuple[float, int]]],
                      n_boot: int = 2000, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    corpora: dict[str, list[str]] = {}
    for (ds, _s), by_id in per_system.items():
        corpora.setdefault(ds, [])
        corpora[ds] = sorted(set(corpora[ds]) | set(by_id))
    packed = []
    for (ds, s), by_id in sorted(per_system.items()):
        ids = corpora[ds]
        g = np.array([by_id[i][0] if i in by_id else np.nan for i in ids])
        c = np.array([by_id[i][1] if i in by_id else np.nan for i in ids])
        packed.append((ds, np.isfinite(g), g, c))
    draws = []
    for _ in range(n_boot):
        picks = {ds: rng.integers(0, len(ids), size=len(ids))
                 for ds, ids in corpora.items()}
        zs, ws = [], []
        for ds, mask, g, c in packed:
            sel = picks[ds]
            sel = sel[mask[sel]]
            if len(sel) < 20:
                continue
            gg, cc = g[sel], c[sel]
            if gg.std() == 0 or cc.std() == 0:
                continue
            r = float(np.corrcoef(gg, cc)[0, 1])
            zs.append(np.arctanh(min(max(r, -0.999999), 0.999999)))
            ws.append(len(sel) - 3)
        if zs:
            draws.append(float(np.tanh(np.average(zs, weights=ws))))
    if not draws:
        return {}
    d = np.array(draws)
    return {
        "n_boot": n_boot,
        "r_median": round(float(np.median(d)), 4),
        "ci95": [round(float(np.percentile(d, 2.5)), 4),
                 round(float(np.percentile(d, 97.5)), 4)],
        "p_two_sided": round(float(2 * min((d < 0).mean(), (d > 0).mean())), 4),
    }


def pooled_logistic(recs: list[tuple[str, str, float, float, float, int]],
                    col: int = 2, metric: str = "GRF") -> dict[str, Any] | None:
    try:
        import statsmodels.api as sm
    except ImportError:
        return None
    recs = [r for r in recs if np.isfinite(r[col])]
    keys = sorted({(d, s) for d, s, *_ in recs})
    if len(keys) < 2:
        return None
    zg, zl, y, X = [], [], [], []
    for (d, s) in keys:
        sub = [r for r in recs if (r[0], r[1]) == (d, s)]
        g = np.array([r[col] for r in sub]); ln = np.array([r[4] for r in sub])
        if g.std() == 0 or len(sub) < MIN_TRACES:
            continue
        zg += list((g - g.mean()) / g.std())
        zl += list((ln - ln.mean()) / (ln.std() or 1.0))
        y += [r[5] for r in sub]
        X += [(d, s)] * len(sub)
    dummies = sorted({k for k in X})[1:]
    M = np.column_stack(
        [np.ones(len(y)), np.array(zg), np.array(zl)]
        + [np.array([1.0 if x == k else 0.0 for x in X]) for k in dummies])
    try:
        fit = sm.Logit(np.array(y, dtype=float), M).fit(disp=0, maxiter=200)
    except Exception:
        return None
    ci = fit.conf_int()
    return {
        "term": f"within-system z({metric}), adjusted for within-system "
                "z(trace length) and system fixed effects",
        "n": int(len(y)), "k_systems": len(dummies) + 1,
        "beta": round(float(fit.params[1]), 4),
        "odds_ratio_per_sd": round(float(np.exp(fit.params[1])), 4),
        "or_ci95": [round(float(np.exp(ci[1][0])), 4), round(float(np.exp(ci[1][1])), 4)],
        "p": round(float(fit.pvalues[1]), 4),
        "beta_length": round(float(fit.params[2]), 4),
        "or_length_per_sd": round(float(np.exp(fit.params[2])), 4),
        "p_length": round(float(fit.pvalues[2]), 4),
    }


def main() -> None:
    views = load_all()
    pools = pooled_records(views, one_per_example=True)

    systems: list[dict[str, Any]] = []
    flat: list[tuple[str, str, float, float, float, int]] = []
    by_sys: dict[tuple[str, str], dict[str, tuple[float, int]]] = {}
    for (ds, sysname, variant), recs in sorted(pools.items()):
        if variant != "canonical" or ds not in DATASETS:
            continue
        rows = [m for m in (trace_metrics(r) for r in recs) if m is not None]
        res = analyse_system(ds, sysname, rows, eval_set_ids(ds))
        if res is None:
            systems.append({"dataset": ds, "system": sysname, "excluded": True,
                            "reason": "fewer than %d usable traces, a degenerate "
                                      "GRF, or fewer than %d in a correctness class"
                                      % (MIN_TRACES, MIN_CLASS),
                            "n_traces_pooled": len(rows)})
            continue
        systems.append(res)
        for r in rows:
            if r["correct"] is None or r["grf"] is None:
                continue
            flat.append((ds, sysname, r["grf"], r["grf_k"] if r["grf_k"] is not None
                         else float("nan"), float(r["n_steps"]), int(r["correct"])))
            by_sys.setdefault((ds, sysname), {})[r["example_id"]] = (
                r["grf"], int(r["correct"]))

    included = [s for s in systems if not s.get("excluded")]
    pooled: dict[str, Any] = {}
    for scope, sel in (("edaic", lambda s: s["dataset"] == "edaic"),
                       ("c_ssrs", lambda s: s["dataset"] == "c_ssrs"),
                       ("both_corpora", lambda s: True)):
        sub = [s for s in included if sel(s)]
        if len(sub) < 2:
            continue
        pooled[scope] = {
            "grf": fisher_pool([s["grf"]["r_pointbiserial"] for s in sub],
                               [s["grf"]["n"] for s in sub]),
        }
        subk = [s for s in sub if "grf_k" in s]
        if len(subk) >= 2:
            pooled[scope]["grf_k"] = fisher_pool(
                [s["grf_k"]["r_pointbiserial"] for s in subk],
                [s["grf_k"]["n"] for s in subk])
        pooled[scope]["partial_given_length"] = fisher_pool(
            [s["length_control"]["partial_r_grf_correct_given_length"] for s in sub],
            [s["grf"]["n"] for s in sub])
        pooled[scope]["spearman"] = fisher_pool(
            [s["grf"]["r_spearman"] for s in sub], [s["grf"]["n"] for s in sub])
        for name in ("rho_grf_predicted_band", "rho_grf_gold_band",
                     "rho_grf_signed_ordinal_error",
                     "partial_r_grf_correct_given_gold_band"):
            vals = [(s["diagnostics"].get(name), s["grf"]["n"]) for s in sub
                    if s["diagnostics"].get(name) is not None]
            if len(vals) >= 2:
                pooled[scope][name] = fisher_pool([v for v, _ in vals],
                                                  [n for _, n in vals])
        pooled[scope]["cluster_bootstrap_by_example"] = cluster_bootstrap(
            {k: v for k, v in by_sys.items()
             if any(s["dataset"] == k[0] and s["system"] == k[1] for s in sub)})
        g = pooled[scope]["grf"]
        pooled[scope]["mde"] = {
            "largest_positive_r_not_excluded": g["ci95"][1],
            "largest_negative_r_not_excluded": g["ci95"][0],
            "n_traces": int(sum(s["grf"]["n"] for s in sub)),
            "reading": "a true within-system r beyond this interval is excluded "
                       "at 95%; Cohen's 'small' is |r| = .10",
        }
        pos = sum(1 for s in sub if (s["grf"]["r_ci95"][0] or 0) > 0)
        neg = sum(1 for s in sub if (s["grf"]["r_ci95"][1] or 0) < 0)
        pooled[scope]["systems_with_ci_excluding_zero"] = {
            "positive": pos, "negative": neg, "of": len(sub)}

    tests = [(s["dataset"], s["system"], s["grf"]["r_p"]) for s in included
             if s["grf"]["r_p"] is not None and np.isfinite(s["grf"]["r_p"])]
    order = sorted(range(len(tests)), key=lambda i: tests[i][2])
    adj, run = {}, 0.0
    for rank, i in enumerate(order):
        p = min(1.0, (len(tests) - rank) * tests[i][2])
        run = max(run, p)
        adj[(tests[i][0], tests[i][1])] = round(run, 4)
    for s in included:
        s["grf"]["r_p_holm"] = adj.get((s["dataset"], s["system"]))

    logit = {"grf": pooled_logistic(flat, col=2, metric="GRF"),
             "grf_k": pooled_logistic(flat, col=3, metric="GRF_k")}

    both = pooled.get("both_corpora", {}).get("grf", {})
    r_all, ci_all = both.get("r_fixed_effect"), both.get("ci95", [None, None])
    if r_all is None:
        verdict = "insufficient data"
    elif ci_all[0] is not None and ci_all[0] > 0:
        verdict = ("Within a system, higher-GRF traces ARE more often correct "
                   "(pooled within-system r = %.3f [%.3f, %.3f])." % (r_all, ci_all[0], ci_all[1]))
    elif ci_all[1] is not None and ci_all[1] < 0:
        verdict = ("Within a system, higher-GRF traces are LESS often correct "
                   "(pooled within-system r = %.3f [%.3f, %.3f])." % (r_all, *ci_all))
    else:
        verdict = ("Within a system, GRF does not predict correctness on real "
                   "data (pooled within-system r = %.3f [%.3f, %.3f], CI "
                   "containing zero) -- the synthetic discriminant-validity "
                   "result reproduces on real corpora." % (r_all, *ci_all))

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except Exception:
        sha = ""

    doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": sha,
        "question": "Within a system, on real corpora, are high-GRF traces more "
                    "often correct?",
        "method": {
            "unit": "one trace (one example) per row",
            "pooling": "analyze.pooled_records(one_per_example=True) on "
                       "analyze.load_all() -- main experiments, Qwen3-8B, "
                       "canonical backbone, one row per example, runs built "
                       "before a change to the system's own files excluded",
            "analysis_set": "answered (prediction is not None) and non-inert "
                            "(GRF defined) traces",
            "grf": "sum of c_hat over grounded knowledge steps / sum over all steps",
            "grf_k": "same numerator / sum of c_hat over knowledge steps only",
            "correlation": "point-biserial (Pearson of GRF with the 0/1 "
                           "correctness), 95%% percentile bootstrap CI over "
                           "%d resamples of traces" % N_BOOT,
            "mean_difference": "mean GRF(correct) - mean GRF(incorrect), each "
                               "group resampled independently (unpaired "
                               "bootstrap), plus a %d-draw permutation p" % N_PERM,
            "length_control": "partial correlation given trace length and given "
                              "the number of knowledge steps, plus the same "
                              "correct-vs-incorrect split within length terciles",
            "pooling_across_systems": "fixed-effect Fisher-z over WITHIN-system "
                                      "correlations (never raw traces pooled "
                                      "across systems, which would measure a "
                                      "between-system contrast instead)",
            "inclusion": {"min_traces": MIN_TRACES, "min_per_class": MIN_CLASS},
            "seed": SEED,
        },
        "verdict": verdict,
        "pooled": pooled,
        "pooled_logistic": logit,
        "systems": systems,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(pooled, indent=1))
    print(json.dumps(logit, indent=1))
    for s in systems:
        if s.get("excluded"):
            print(f"  excluded {s['dataset']}/{s['system']} ({s['reason']})")
            continue
        g = s["grf"]
        gk = s.get("grf_k", {})
        print(f"{s['dataset']:7s} {s['system']:23s} n={g['n']:4d} acc={g['accuracy']:.3f} "
              f"GRF r={g['r_pointbiserial']:+.3f} {g['r_ci95']} "
              f"d={g['mean_diff']:+.3f} {g['mean_diff_ci95']} "
              f"| GRF_k r={gk.get('r_pointbiserial', float('nan')):+.3f} "
              f"| partial(len) "
              f"{s['length_control']['partial_r_grf_correct_given_length']:+.3f}")
    print("\n" + verdict)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
