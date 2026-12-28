from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from cgr.conformal.crc import AsymmetricLoss, apply_temperature, fit_temperature
from cgr.data.loaders import TASK_LABELS
from cgr.eval.analyze import load_all
from cgr.eval.e4_e6_guarantee import _records_for

ALPHAS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
GAMMA = 0.25
N_SPLITS = 200


def _sorted_desc(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-P, axis=1)
    return order, np.take_along_axis(P, order, axis=1)


def score_matrix(P: np.ndarray, name: str, temperature: float = 1.0,
                 rng: np.random.Generator | None = None,
                 lam: float = 0.0, k_reg: int = 1) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=float), 1e-300, 1.0)
    n, K = P.shape
    if name == "lac_temp":
        return 1.0 - apply_temperature(P, temperature)
    if name == "lac_raw":
        return 1.0 - P
    if name == "logit_margin":
        Z = np.log(P)
        return Z.max(axis=1, keepdims=True) - Z
    if name == "prob_margin":
        return P.max(axis=1, keepdims=True) - P
    if name in ("aps", "aps_rand", "raps"):
        order, Ps = _sorted_desc(P)
        cum_incl = np.cumsum(Ps, axis=1)
        cum_excl = cum_incl - Ps
        if name == "aps":
            S_sorted = cum_incl
        else:
            u = (rng.random((n, 1)) if rng is not None else np.full((n, 1), 0.5))
            S_sorted = cum_excl + u * Ps
        if name == "raps":
            ranks = np.arange(1, K + 1)[None, :]
            S_sorted = S_sorted + lam * np.maximum(0.0, ranks - k_reg)
        S = np.empty_like(S_sorted)
        np.put_along_axis(S, order, S_sorted, axis=1)
        return S
    raise ValueError(name)


def conformal_qhat(cal_scores: np.ndarray, alpha: float) -> float:
    n = len(cal_scores)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(cal_scores, level, method="higher"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def auc_rank(score: np.ndarray, correct: np.ndarray) -> float | None:
    if len(set(correct.tolist())) < 2:
        return None
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    npos = float(correct.sum())
    nneg = float(len(correct) - npos)
    return float((ranks[correct == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def singleton_envelope(conf: np.ndarray, correct: np.ndarray, alpha: float) -> dict[str, Any]:
    n = len(conf)
    order = np.argsort(-conf)
    mistakes = np.cumsum(1 - correct[order])
    budget = alpha * n
    ok = np.nonzero(mistakes <= budget)[0]
    k = int(ok[-1] + 1) if len(ok) else 0
    acc_k = float(correct[order[:k]].mean()) if k else float("nan")
    return {"max_singleton_rate": k / n if n else 0.0, "k": k, "n": n,
            "accuracy_within_singletons": acc_k}


def build_pool(views, dataset: str, system: str) -> dict[str, Any]:
    task = "risk" if dataset in ("c_ssrs", "sdcnl") else "severity"
    labels = TASK_LABELS[task]
    recs = _records_for(views, dataset, system)
    kept, n_no_probs = [], 0
    for r in recs:
        lp, rl = r.get("label_probs"), (r.get("labels") or labels)
        if not lp or len(lp) != len(rl):
            n_no_probs += 1
            continue
        kept.append(r)
    if not kept:
        return {"dataset": dataset, "system": system, "task": task, "labels": labels,
                "n": 0, "n_pooled_records": len(recs),
                "n_without_label_probs": n_no_probs}
    idx = {l: i for i, l in enumerate(labels)}
    P = np.zeros((len(kept), len(labels)))
    for i, r in enumerate(kept):
        for j, lab in enumerate(r.get("labels") or labels):
            if lab in idx:
                P[i, idx[lab]] = float(r["label_probs"][j])
        s = P[i].sum()
        if s > 0:
            P[i] /= s
    gold = np.array([idx.get(r.get("gold"), -1) for r in kept])
    top1 = P.argmax(axis=1)
    pred = [r.get("prediction") for r in kept]
    c1 = np.array([not r.get("violations") for r in kept])
    grf = np.array([(r.get("grf") if r.get("grf") is not None else -1.0) for r in kept])
    inert = np.array([bool(r.get("inert")) for r in kept])
    c2 = (~inert) & (grf >= GAMMA)
    keep = gold >= 0
    return {
        "dataset": dataset, "system": system, "task": task, "labels": labels,
        "P": P[keep], "gold": gold[keep], "top1": top1[keep],
        "pred": [p for p, k in zip(pred, keep) if k],
        "c1": c1[keep], "c2": c2[keep],
        "n_pooled_records": len(recs), "n_without_label_probs": n_no_probs,
        "n": int(keep.sum()),
    }


def corpus_report(pool: dict[str, Any], seed: int = 0) -> dict[str, Any]:
    P, gold, top1 = pool["P"], pool["gold"], pool["top1"]
    labels, n = pool["labels"], pool["n"]
    correct = (top1 == gold).astype(int)
    rec_pred_correct = np.array([1 if (p is not None and p == labels[g]) else 0
                                 for p, g in zip(pool["pred"], gold)])
    loss_fn = AsymmetricLoss(labels, under_cost=5.0, over_cost=1.0)
    loss_vec = np.array([loss_fn(labels[t], labels[g]) for t, g in zip(top1, gold)])

    ranks = (np.argsort(np.argsort(-P, axis=1), axis=1)[np.arange(n), gold] + 1)
    topk = {f"top{k}": float((ranks <= k).mean()) for k in range(1, len(labels) + 1)}
    maxp = P.max(axis=1)
    Z = np.log(np.clip(P, 1e-300, 1.0))
    Zs = np.sort(Z, axis=1)
    lmargin = Zs[:, -1] - Zs[:, -2]

    out: dict[str, Any] = {
        "dataset": pool["dataset"], "system": pool["system"], "n": n,
        "n_pooled_records": pool["n_pooled_records"],
        "n_without_label_probs_dropped": pool["n_without_label_probs"],
        "labels": labels,
        "scorer_top1_accuracy": float(correct.mean()),
        "record_prediction_accuracy": float(rec_pred_correct.mean()),
        "scorer_top1_agrees_with_logged_prediction": float(np.mean(
            [1 if (p is not None and p == labels[t]) else 0
             for p, t in zip(pool["pred"], top1)])),
        "median_max_prob": float(np.median(maxp)),
        "mean_max_prob": float(np.mean(maxp)),
        "frac_max_prob_above_0.99": float((maxp > 0.99).mean()),
        "median_top1_top2_logit_margin": float(np.median(lmargin)),
        "gold_rank_cumulative": topk,
        "auc_maxprob_vs_correct": auc_rank(maxp, correct),
        "auc_logit_margin_vs_correct": auc_rank(lmargin, correct),
        "auc_maxprob_vs_logged_prediction_correct": auc_rank(maxp, rec_pred_correct),
        "auc_note": ("AUC of the confidence score against top-1 correctness. This, not "
                     "the probability scale, is what decides whether ANY nonconformity "
                     "score can produce informative sets: rescaling is monotone and "
                     "cannot create ranking signal that is not there."),
        "c1_pass_rate": float(pool["c1"].mean()),
        "c1_and_c2_rate": float((pool["c1"] & pool["c2"]).mean()),
    }

    out["singleton_envelope"] = {
        f"alpha={a:g}": {
            "by_max_prob": singleton_envelope(maxp, correct, a),
            "by_logit_margin": singleton_envelope(lmargin, correct, a),
        } for a in ALPHAS
    }

    arms = [("lac_temp", {}), ("lac_raw", {}), ("logit_margin", {}), ("prob_margin", {}),
            ("aps", {}), ("aps_rand", {})]
    for lam in (0.01, 0.05, 0.1, 0.5, 1.0):
        arms.append((f"raps_lam{lam:g}_k1", {"name": "raps", "lam": lam, "k_reg": 1}))

    acc: dict[str, dict[str, list[list[float]]]] = {}
    rng = np.random.default_rng(seed)
    for split in range(N_SPLITS):
        order = rng.permutation(n)
        half = n // 2
        cal_i, test_i = order[:half], order[half:]
        temp = fit_temperature(P[cal_i], [labels[g] for g in gold[cal_i]], labels)
        srng = np.random.default_rng(1000 + split)
        for arm, kw in arms:
            base = kw.get("name", arm)
            S = score_matrix(P, base, temperature=temp,
                             rng=np.random.default_rng(srng.integers(1 << 30)),
                             lam=kw.get("lam", 0.0), k_reg=kw.get("k_reg", 1))
            s_cal = S[cal_i, gold[cal_i]]
            a_rows = acc.setdefault(arm, {})
            for a in ALPHAS:
                q = conformal_qhat(s_cal, a)
                sets = S[test_i] <= q
                sizes = sets.sum(axis=1)
                singl = sizes == 1
                covered = sets[np.arange(len(test_i)), gold[test_i]]
                cert = singl & pool["c1"][test_i] & pool["c2"][test_i]
                acc_s = float(covered[singl].mean()) if singl.any() else float("nan")
                risk_s = (float(np.mean(loss_vec[test_i][singl]))
                          if singl.any() else float("nan"))
                risk_c = (float(np.mean(loss_vec[test_i][cert]))
                          if cert.any() else float("nan"))
                a_rows.setdefault(f"alpha={a:g}", []).append([
                    float(singl.mean()),
                    float(sizes.mean()),
                    float(covered.mean()),
                    float(cert.mean()),
                    float((singl & covered).mean()),
                    float(q),
                    float(temp),
                    float((sizes == len(labels)).mean()),
                    float(len(test_i)),
                    acc_s,
                    risk_s,
                    risk_c,
                ])

    keys = ["singleton_rate", "mean_set_size", "marginal_coverage",
            "certified_coverage_c1c2c3", "singleton_and_correct", "qhat",
            "temperature", "full_set_rate", "n_test",
            "accuracy_within_singletons", "asymmetric_risk_within_singletons",
            "asymmetric_risk_certified"]
    scores_out: dict[str, Any] = {}
    for arm, rows in acc.items():
        scores_out[arm] = {}
        for akey, vals in rows.items():
            A = np.asarray(vals)
            d: dict[str, Any] = {}
            for j, k in enumerate(keys):
                col = A[:, j]
                d[k] = float(np.nanmean(col)) if not np.all(np.isnan(col)) else None
                d[k + "_sd"] = float(np.nanstd(col)) if not np.all(np.isnan(col)) else None
            d["frac_splits_with_a_singleton"] = float(np.mean(~np.isnan(A[:, 9])))
            n_test = int(round(d["n_test"]))
            k_sing = int(round(d["singleton_rate"] * n_test))
            lo, hi = wilson(k_sing, n_test)
            d["singleton_rate_wilson95"] = [lo, hi]
            d["n_splits"] = len(vals)
            scores_out[arm][akey] = d
    out["scores"] = scores_out

    a1 = "alpha=0.1"
    out["alpha_0.1_summary"] = {
        arm: {
            "singleton_rate": scores_out[arm][a1]["singleton_rate"],
            "singleton_rate_sd": scores_out[arm][a1]["singleton_rate_sd"],
            "mean_set_size": scores_out[arm][a1]["mean_set_size"],
            "marginal_coverage": scores_out[arm][a1]["marginal_coverage"],
            "certified_coverage_c1c2c3": scores_out[arm][a1]["certified_coverage_c1c2c3"],
            "accuracy_within_singletons": scores_out[arm][a1]["accuracy_within_singletons"],
            "asymmetric_risk_within_singletons":
                scores_out[arm][a1]["asymmetric_risk_within_singletons"],
        } for arm in scores_out
    }
    out["base_rate_for_comparison"] = {
        "scorer_top1_accuracy": float(correct.mean()),
        "asymmetric_risk_of_top1_on_whole_pool": float(loss_vec.mean()),
        "note": ("A singleton is only worth certifying if accuracy_within_singletons "
                 "exceeds the pool accuracy and its asymmetric risk clears the target."),
    }
    best = max(scores_out, key=lambda a: scores_out[a][a1]["singleton_rate"])
    out["best_score_at_alpha_0.1"] = {
        "arm": best,
        "singleton_rate": scores_out[best][a1]["singleton_rate"],
        "certified_coverage_c1c2c3": scores_out[best][a1]["certified_coverage_c1c2c3"],
        "envelope_by_logit_margin": out["singleton_envelope"]["alpha=0.1"]["by_logit_margin"]["max_singleton_rate"],
        "envelope_by_max_prob": out["singleton_envelope"]["alpha=0.1"]["by_max_prob"]["max_singleton_rate"],
    }
    return out


def system_sweep(views, systems: Sequence[str], n_splits: int = 50,
                 seed: int = 0) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for ds in ("edaic_all", "c_ssrs"):
        for sysname in systems:
            pool = build_pool(views, ds, sysname)
            n = pool["n"]
            if n < 40:
                continue
            P, gold, top1 = pool["P"], pool["gold"], pool["top1"]
            labels = pool["labels"]
            correct = (top1 == gold).astype(int)
            Zs = np.sort(np.log(np.clip(P, 1e-300, 1.0)), axis=1)
            lmargin = Zs[:, -1] - Zs[:, -2]
            env = singleton_envelope(lmargin, correct, 0.10)
            rng = np.random.default_rng(seed)
            sing = {"lac_temp": [], "logit_margin": []}
            for _ in range(n_splits):
                order = rng.permutation(n)
                cal_i, test_i = order[:n // 2], order[n // 2:]
                temp = fit_temperature(P[cal_i], [labels[g] for g in gold[cal_i]], labels)
                for arm in sing:
                    S = score_matrix(P, arm, temperature=temp)
                    q = conformal_qhat(S[cal_i, gold[cal_i]], 0.10)
                    sing[arm].append(float(((S[test_i] <= q).sum(axis=1) == 1).mean()))
            rows.append({
                "dataset": ds, "system": sysname, "n": n,
                "n_without_label_probs_dropped": pool["n_without_label_probs"],
                "scorer_top1_accuracy": float(correct.mean()),
                "auc_logit_margin_vs_correct": auc_rank(lmargin, correct),
                "singleton_envelope_alpha_0.1": env["max_singleton_rate"],
                "accuracy_within_envelope_singletons": env["accuracy_within_singletons"],
                "singleton_rate_lac_temp_alpha_0.1": float(np.mean(sing["lac_temp"])),
                "singleton_rate_logit_margin_alpha_0.1": float(np.mean(sing["logit_margin"])),
            })
    return {"note": ("alpha = .1, 50 calibration/test permutations per cell. The "
                     "envelope is the ceiling for ANY confidence-thresholded score."),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--system", default="certified_agent")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()

    views = load_all(args.runs)
    report: dict[str, Any] = {
        "what": ("Alternative nonconformity scores over the SAME stored records. "
                 "Split conformal, one row per example, calibration "
                 "and test disjoint, averaged over 200 permutations."),
        "gamma_c2": GAMMA, "n_splits": N_SPLITS, "alphas": list(ALPHAS),
        "system": args.system,
        "score_definitions": {
            "lac_temp": "1 - p_y after temperature scaling fitted on the calibration half (the paper's score)",
            "lac_raw": "1 - p_y, no temperature",
            "logit_margin": "max_k z_k - z_y with z = log p (temperature-invariant)",
            "prob_margin": "max_k p_k - p_y (probability-scale control)",
            "aps": "sum of sorted probabilities down to and including y",
            "aps_rand": "APS with the standard uniform randomisation",
            "raps_lamL_k1": "aps_rand + L * max(0, rank(y) - 1)",
        },
        "corpora": {},
    }
    for ds in ("edaic_all", "c_ssrs"):
        pool = build_pool(views, ds, args.system)
        if pool["n"] < 40:
            report["corpora"][ds] = {"error": f"only {pool['n']} usable records"}
            continue
        report["corpora"][ds] = corpus_report(pool)

    report["system_sweep"] = system_sweep(
        views, ("certified_agent", "cot", "zeroshot", "kg_rag", "medreason",
                "cot_selfconsistency", "rag_dense", "ontology_graphrag",
                "cot_emotion"))

    a1 = "alpha=0.1"
    verdict: dict[str, Any] = {"per_corpus": {}}
    for ds, r in report["corpora"].items():
        if "error" in r:
            continue
        arms = r["scores"]
        sing = {a: arms[a][a1]["singleton_rate"] for a in arms}
        cert = {a: arms[a][a1]["certified_coverage_c1c2c3"] for a in arms}
        best_s = max(sing, key=sing.get)
        best_c = max(cert, key=cert.get)
        verdict["per_corpus"][ds] = {
            "n": r["n"],
            "papers_score_singleton_rate": sing["lac_temp"],
            "best_singleton_rate": {"arm": best_s, "value": sing[best_s],
                                    "accuracy_within_singletons":
                                        arms[best_s][a1]["accuracy_within_singletons"]},
            "logit_margin_singleton_rate": sing["logit_margin"],
            "logit_margin_accuracy_within_singletons":
                arms["logit_margin"][a1]["accuracy_within_singletons"],
            "raps_singleton_rate_all_lambdas":
                {a: sing[a] for a in sing if a.startswith("raps")},
            "best_certified_coverage": {"arm": best_c, "value": cert[best_c]},
            "c1_and_c2_rate": r["c1_and_c2_rate"],
            "singleton_envelope_any_score": r["singleton_envelope"][a1]["by_logit_margin"],
            "mean_set_size_range": [min(arms[a][a1]["mean_set_size"] for a in arms),
                                    max(arms[a][a1]["mean_set_size"] for a in arms)],
            "marginal_coverage_range": [min(arms[a][a1]["marginal_coverage"] for a in arms),
                                        max(arms[a][a1]["marginal_coverage"] for a in arms)],
            "auc_maxprob_vs_correct": r["auc_maxprob_vs_correct"],
            "scorer_top1_accuracy": r["scorer_top1_accuracy"],
            "n_labels": len(r["labels"]),
        }
    rows = report["system_sweep"]["rows"]
    if rows:
        aucs = np.array([x["auc_logit_margin_vs_correct"] for x in rows], dtype=float)
        envs = np.array([x["singleton_envelope_alpha_0.1"] for x in rows], dtype=float)
        ra, re_ = np.argsort(np.argsort(aucs)), np.argsort(np.argsort(envs))
        verdict["across_systems"] = {
            "n_cells": len(rows),
            "auc_range": [float(aucs.min()), float(aucs.max())],
            "envelope_range": [float(envs.min()), float(envs.max())],
            "accuracy_within_envelope_singletons_range":
                [float(min(x["accuracy_within_envelope_singletons"] for x in rows)),
                 float(max(x["accuracy_within_envelope_singletons"] for x in rows))],
            "spearman_auc_vs_envelope": float(np.corrcoef(ra, re_)[0, 1]),
        }
    verdict["coverage_arithmetic_bound"] = {
        "statement": "P(singleton) <= alpha / (1 - accuracy_within_singletons)",
        "alpha": 0.10,
        "required_singleton_accuracy_for_rate":
            {f"s={s:g}": 1.0 - 0.10 / s for s in (0.10, 0.25, 0.50, 0.75, 1.00)},
        "observed_best_singleton_accuracy_at_alpha_0.1": {
            ds: max((v["scores"][a]["alpha=0.1"]["accuracy_within_singletons"] or 0.0)
                    for a in v["scores"])
            for ds, v in report["corpora"].items() if "error" not in v},
        "observed_pool_top1_accuracy": {
            ds: v["scorer_top1_accuracy"]
            for ds, v in report["corpora"].items() if "error" not in v},
    }
    verdict["reading"] = (
        "The singleton RATE is score-dependent: the paper's temperature-scaled LAC "
        "score never fires, while a logit-margin or probability-margin score does. "
        "The certificate's vacuity is NOT score-dependent: at alpha=.1 no score "
        "reaches non-trivial certified coverage on either corpus, and the "
        "oracle-thresholded envelope caps ANY confidence-based score. The binding "
        "constraint is that confidence barely ranks correctness (AUC near .5), which "
        "no monotone rescaling can repair."
    )
    report["verdict"] = verdict

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "conformal_scores.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)

    for ds, r in report["corpora"].items():
        if "error" in r:
            print(f"{ds}: {r['error']}")
            continue
        print(f"\n=== {ds}  n={r['n']} (dropped {r['n_without_label_probs_dropped']} "
              f"without label_probs)  scorer top-1 acc={r['scorer_top1_accuracy']:.3f}")
        print(f"    gold-rank cumulative: {r['gold_rank_cumulative']}")
        print(f"    median max-prob {r['median_max_prob']:.4f}; median logit margin "
              f"{r['median_top1_top2_logit_margin']:.2f}; "
              f"AUC(maxprob)={r['auc_maxprob_vs_correct']:.3f} "
              f"AUC(logit-margin)={r['auc_logit_margin_vs_correct']:.3f}")
        env = r["singleton_envelope"]["alpha=0.1"]
        print(f"    singleton ENVELOPE at alpha=.1: maxprob "
              f"{env['by_max_prob']['max_singleton_rate']:.3f}, logit-margin "
              f"{env['by_logit_margin']['max_singleton_rate']:.3f}")
        print(f"    pool top-1 acc {r['base_rate_for_comparison']['scorer_top1_accuracy']:.3f}, "
              f"asym risk {r['base_rate_for_comparison']['asymmetric_risk_of_top1_on_whole_pool']:.3f}")
        print(f"    {'score':<16}{'singl':>8}{'setsz':>8}{'cover':>8}{'cert':>8}"
              f"{'acc|s':>8}{'risk|s':>8}")
        for arm, d in r["alpha_0.1_summary"].items():
            a_s = d["accuracy_within_singletons"]
            r_s = d["asymmetric_risk_within_singletons"]
            print(f"    {arm:<16}{d['singleton_rate']:>8.3f}{d['mean_set_size']:>8.2f}"
                  f"{d['marginal_coverage']:>8.3f}{d['certified_coverage_c1c2c3']:>8.3f}"
                  f"{(a_s if a_s is not None else float('nan')):>8.3f}"
                  f"{(r_s if r_s is not None else float('nan')):>8.3f}")
    print("\n=== system sweep (alpha = .1) ===")
    print(f"  {'dataset':<11}{'system':<19}{'n':>5}{'acc':>7}{'AUC':>7}"
          f"{'env':>7}{'acc|env':>9}{'lac_T':>8}{'lmarg':>8}")
    for row in report["system_sweep"]["rows"]:
        auc = row["auc_logit_margin_vs_correct"]
        print(f"  {row['dataset']:<11}{row['system']:<19}{row['n']:>5}"
              f"{row['scorer_top1_accuracy']:>7.3f}"
              f"{(auc if auc is not None else float('nan')):>7.3f}"
              f"{row['singleton_envelope_alpha_0.1']:>7.3f}"
              f"{row['accuracy_within_envelope_singletons']:>9.3f}"
              f"{row['singleton_rate_lac_temp_alpha_0.1']:>8.3f}"
              f"{row['singleton_rate_logit_margin_alpha_0.1']:>8.3f}")

    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
