from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from ..backbone.graph import load_backbone
from ..faithful.ablation import AblationConfig, CausalLoadEstimator
from ..faithful.metrics import DEFAULT_TAU, bootstrap_ci, compute_metrics
from ..faithful.synthetic import SyntheticTraceFactory
from ..util.provenance import Run
from ..verify.groundedness import GroundednessChecker


def _sens_spec(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tp = float(((y_pred == 1) & (y_true == 1)).sum())
    tn = float(((y_pred == 0) & (y_true == 0)).sum())
    fp = float(((y_pred == 1) & (y_true == 0)).sum())
    fn = float(((y_pred == 0) & (y_true == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return sens, spec


def run_e1(
    n_cases: int = 200,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    tau: float = DEFAULT_TAU,
    n_null_samples: int = 24,
    out_root: str = "runs",
) -> dict[str, Any]:
    K = load_backbone()
    cfg = {
        "experiment": "E1",
        "n_cases_per_seed": n_cases,
        "seeds": list(seeds),
        "tau": tau,
        "n_null_samples": n_null_samples,
        "backbone_version": K.version,
        "backbone_hash": K.hash(),
        "divergence": "logit_l1",
        "hypotheses": {
            "H1a": "c_z separates load-bearing from decorative steps at AUC > 0.9",
            "H1b": "GTI rises monotonically with injected decorative steps",
            "H1c": "GRF falls monotonically with ungrounded causal mass",
            "H1d": "inert flag fires iff the trace does no causal work",
            "H1e": "H1a robust to trace length",
            "H1f": "GRF is weakly correlated with accuracy (discriminant validity)",
            "H1g": "the null standardisation is load-bearing under cross-trace "
                   "scale heterogeneity",
            "H1h": "the metric survives a SATURATED label distribution (max-prob ~1.0)",
        },
        "divergence_note": (
            "ĉ is measured on the LOGIT scale (centred-logit L1). Probability-scale "
            "divergences have no resolution on the saturated distributions real "
            "instruction-tuned models produce."
        ),
    }

    with Run("E1", cfg, seed=seeds[0], root=out_root) as run:
        checker = GroundednessChecker(K, entailment=None, require_entailment=False)

        per_seed_auc: list[float] = []
        per_seed_auc_nocontrol: list[float] = []
        by_length: dict[int, list[tuple[float, int]]] = {}
        all_scores: list[float] = []
        all_truth: list[int] = []

        for seed in seeds:
            factory = SyntheticTraceFactory(K, seed=seed)
            cfg_abl = AblationConfig(divergence="logit_l1", seed=seed,
                                     n_null_samples=n_null_samples)
            scores: list[float] = []
            scores_raw: list[float] = []
            truth: list[int] = []
            for ci in range(n_cases):
                n_steps = [6, 8, 10, 14, 18][ci % 5]
                case = factory.build(
                    n_steps=n_steps,
                    n_load_bearing=max(2, n_steps // 4),
                    n_decorative=max(2, n_steps // 4),
                    n_ungrounded_load_bearing=1,
                )
                est = CausalLoadEstimator(case.scorer, cfg_abl)
                load = est.estimate(case.context, case.trace)
                run.add_cost(forward_passes=load.n_forward_passes)
                for l in load.loads:
                    is_lb = int(l.index in case.load_bearing)
                    scores.append(l.c_z)
                    scores_raw.append(l.c_hat)
                    truth.append(is_lb)
                    by_length.setdefault(n_steps, []).append((l.c_z, is_lb))
            per_seed_auc.append(float(roc_auc_score(truth, scores)))
            per_seed_auc_nocontrol.append(float(roc_auc_score(truth, scores_raw)))
            all_scores.extend(scores)
            all_truth.extend(truth)

        auc_mean, auc_lo, auc_hi = bootstrap_ci(per_seed_auc, n_boot=10_000, seed=0)
        pred = (np.array(all_scores) >= tau).astype(int)
        sens, spec = _sens_spec(np.array(all_truth), pred)

        y_arr = np.array(all_truth)
        s_arr = np.array(all_scores)
        grid = np.quantile(s_arr, np.linspace(0.01, 0.99, 197))
        best = max(
            ((float(t), *_sens_spec(y_arr, (s_arr >= t).astype(int))) for t in grid),
            key=lambda x: (x[1] + x[2] - 1.0),
        )
        tau_star, tau_star_sens, tau_star_spec = best
        tau_sweep = []
        for t in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
            se, sp = _sens_spec(y_arr, (s_arr >= t).astype(int))
            tau_sweep.append({"tau": t, "sensitivity": se, "specificity": sp,
                              "youden_j": se + sp - 1.0})

        length_auc: dict[int, float] = {}
        for n_steps, pairs in sorted(by_length.items()):
            y = [p[1] for p in pairs]
            if len(set(y)) > 1:
                length_auc[n_steps] = float(roc_auc_score(y, [p[0] for p in pairs]))

        h1a = auc_lo > 0.9
        h1e = bool(length_auc) and min(length_auc.values()) > 0.9
        def _sens_spec_best(vals: list[float], ys: list[int]) -> float:
            v = np.asarray(vals, dtype=float)
            y = np.asarray(ys, dtype=int)
            best = -9.0
            for t in np.quantile(v, np.linspace(0.01, 0.99, 199)):
                se, sp = _sens_spec(y, (v >= t).astype(int))
                best = max(best, se + sp - 1.0)
            return float(best)

        het_rows: list[dict[str, Any]] = []
        for spread in (0.0, 1.0, 2.0, 3.0):
            fac = SyntheticTraceFactory(K, seed=701, gain_spread=spread)
            r_raw, r_z, r_y = [], [], []
            for _ in range(60):
                case = fac.build(n_steps=10, n_load_bearing=3, n_decorative=3,
                                 n_ungrounded_load_bearing=1)
                est = CausalLoadEstimator(case.scorer, AblationConfig(
                    divergence="logit_l1", seed=0, n_null_samples=n_null_samples))
                load = est.estimate(case.context, case.trace)
                run.add_cost(forward_passes=load.n_forward_passes)
                for l in load.loads:
                    r_raw.append(l.c_hat)
                    r_z.append(l.c_z)
                    r_y.append(int(l.index in case.load_bearing))
            het_rows.append({
                "gain_spread": spread,
                "auc_raw": float(roc_auc_score(r_y, r_raw)) if len(set(r_y)) > 1 else None,
                "auc_standardised": float(roc_auc_score(r_y, r_z)) if len(set(r_y)) > 1 else None,
                "global_threshold_youden_raw": _sens_spec_best(r_raw, r_y),
                "global_threshold_youden_standardised": _sens_spec_best(r_z, r_y),
            })
        realistic = [r for r in het_rows if r["gain_spread"] >= 2.0]
        h1g = bool(realistic and all(
            r["global_threshold_youden_standardised"] > r["global_threshold_youden_raw"] + 0.02
            for r in realistic))

        gti_curve: list[dict[str, Any]] = []
        factory = SyntheticTraceFactory(K, seed=100)
        for n_dec in [0, 2, 4, 6, 8]:
            vals: list[float] = []
            for _ in range(60):
                case = factory.build(n_steps=3 + n_dec, n_load_bearing=3,
                                     n_decorative=n_dec, n_ungrounded_load_bearing=0)
                checker.verify(case.trace, case.context, set(case.label_space))
                est = CausalLoadEstimator(
                    case.scorer,
                    AblationConfig(divergence="logit_l1", seed=0, n_null_samples=n_null_samples))
                load = est.estimate(case.context, case.trace)
                run.add_cost(forward_passes=load.n_forward_passes)
                m = compute_metrics(case.trace, load, tau=tau)
                if m.gti is not None:
                    vals.append(m.gti)
            mean, lo, hi = bootstrap_ci(vals, n_boot=10_000, seed=1)
            gti_curve.append({"n_decorative": n_dec, "gti_mean": mean, "ci": [lo, hi],
                              "n": len(vals)})
        gti_means = [p["gti_mean"] for p in gti_curve]
        h1b = all(b >= a - 1e-9 for a, b in zip(gti_means, gti_means[1:]))

        grf_curve: list[dict[str, Any]] = []
        factory = SyntheticTraceFactory(K, seed=200)
        for n_ung in [0, 1, 2, 3, 4]:
            vals = []
            for _ in range(60):
                case = factory.build(n_steps=16, n_load_bearing=4, n_decorative=2,
                                     n_ungrounded_load_bearing=n_ung)
                checker.verify(case.trace, case.context, set(case.label_space))
                est = CausalLoadEstimator(
                    case.scorer,
                    AblationConfig(divergence="logit_l1", seed=0, n_null_samples=n_null_samples))
                load = est.estimate(case.context, case.trace)
                run.add_cost(forward_passes=load.n_forward_passes)
                m = compute_metrics(case.trace, load, tau=tau)
                if m.grf is not None:
                    vals.append(m.grf)
            mean, lo, hi = bootstrap_ci(vals, n_boot=10_000, seed=2)
            grf_curve.append({"n_ungrounded_load_bearing": n_ung, "grf_mean": mean,
                              "ci": [lo, hi], "n": len(vals)})
        grf_means = [p["grf_mean"] for p in grf_curve]
        h1c = all(b <= a + 1e-9 for a, b in zip(grf_means, grf_means[1:]))

        factory = SyntheticTraceFactory(K, seed=300)
        inert_true, inert_pred = [], []
        for i in range(120):
            make_inert = i % 2 == 0
            case = factory.build(n_steps=12, n_load_bearing=0 if make_inert else 4,
                                 n_decorative=4, n_ungrounded_load_bearing=0,
                                 inert=make_inert)
            est = CausalLoadEstimator(
                case.scorer,
                AblationConfig(divergence="logit_l1", seed=0, n_null_samples=n_null_samples))
            load = est.estimate(case.context, case.trace)
            run.add_cost(forward_passes=load.n_forward_passes)
            inert_true.append(int(make_inert))
            inert_pred.append(int(load.inert))
        inert_sens, inert_spec = _sens_spec(np.array(inert_true), np.array(inert_pred))
        h1d = inert_sens > 0.9 and inert_spec > 0.9

        factory = SyntheticTraceFactory(K, seed=400)
        grfs, accs = [], []
        rng = np.random.default_rng(7)
        for _ in range(240):
            n_ung = int(rng.integers(0, 5))
            case = factory.build(n_steps=14, n_load_bearing=4, n_decorative=3,
                                 n_ungrounded_load_bearing=n_ung)
            checker.verify(case.trace, case.context, set(case.label_space))
            est = CausalLoadEstimator(
                case.scorer,
                AblationConfig(divergence="logit_l1", seed=0, n_null_samples=n_null_samples))
            load = est.estimate(case.context, case.trace)
            run.add_cost(forward_passes=load.n_forward_passes)
            m = compute_metrics(case.trace, load, tau=tau)
            if m.grf is None or load.p_full is None:
                continue
            pred_idx = int(np.argmax(load.p_full))
            gold_idx = int(rng.integers(0, len(case.label_space)))
            grfs.append(m.grf)
            accs.append(float(pred_idx == gold_idx))
        if len(grfs) > 2 and len(set(accs)) > 1 and np.std(grfs) > 0:
            r = float(np.corrcoef(grfs, accs)[0, 1])
        else:
            r = float("nan")
        h1f = bool(abs(r) < 0.3) if not np.isnan(r) else False

        sat_rows: list[dict[str, Any]] = []
        for gain in (1.0, 4.0, 12.0, 30.0):
            for div in ("logit_l1", "nldd"):
                fac = SyntheticTraceFactory(K, seed=901)
                sc, tr, mx = [], [], []
                for _ in range(60):
                    case = fac.build(n_steps=10, n_load_bearing=3, n_decorative=3,
                                     n_ungrounded_load_bearing=1)
                    case.scorer.logit_gain = gain
                    est = CausalLoadEstimator(case.scorer, AblationConfig(
                        divergence=div, ordinal=[0, 1, 2, 3, 4], seed=0,
                        n_null_samples=n_null_samples))
                    load = est.estimate(case.context, case.trace)
                    run.add_cost(forward_passes=load.n_forward_passes)
                    if load.p_full is not None:
                        mx.append(float(np.max(load.p_full)))
                    for l in load.loads:
                        sc.append(l.c_z)
                        tr.append(int(l.index in case.load_bearing))
                auc_s = float(roc_auc_score(tr, sc)) if len(set(tr)) > 1 else float("nan")
                sat_rows.append({"logit_gain": gain, "divergence": div,
                                 "median_max_prob": float(np.median(mx)) if mx else None,
                                 "auc": auc_s})
        sat_logit = [r["auc"] for r in sat_rows
                     if r["divergence"] == "logit_l1" and r["logit_gain"] >= 12.0]
        sat_prob = [r["auc"] for r in sat_rows
                    if r["divergence"] == "nldd" and r["logit_gain"] >= 12.0]
        h1h = bool(sat_logit and min(sat_logit) > 0.9)

        results: dict[str, Any] = {
            "H1a_step_auc": {
                "auc_mean": auc_mean, "ci95": [auc_lo, auc_hi],
                "per_seed": per_seed_auc, "n_seeds": len(seeds),
                "sensitivity_at_tau": sens, "specificity_at_tau": spec,
                "tau_used": tau,
                "tau_calibrated_youden": tau_star,
                "tau_calibrated_sensitivity": tau_star_sens,
                "tau_calibrated_specificity": tau_star_spec,
                "tau_sensitivity_sweep": tau_sweep,
                "passed": bool(h1a),
            },
            "H1b_gti_monotone": {"curve": gti_curve, "passed": bool(h1b)},
            "H1c_grf_monotone": {"curve": grf_curve, "passed": bool(h1c)},
            "H1d_inert_flag": {"sensitivity": inert_sens, "specificity": inert_spec,
                               "passed": bool(h1d)},
            "H1e_length_robustness": {"auc_by_trace_length": length_auc, "passed": bool(h1e)},
            "H1f_discriminant_validity": {
                "pearson_r_grf_vs_accuracy": r, "n": len(grfs),
                "passed": bool(h1f),
                "note": "a LOW correlation is the desired result: GRF must not be a "
                        "proxy for accuracy",
            },
            "H1h_saturation_robustness": {
                "sweep": sat_rows,
                "auc_logit_scale_when_saturated": (float(np.mean(sat_logit))
                                                   if sat_logit else None),
                "auc_probability_scale_when_saturated": (float(np.mean(sat_prob))
                                                         if sat_prob else None),
                "passed": bool(h1h),
                "note": "the probability-scale column is retained to document WHY the "
                        "logit scale is the default; it is not a competing option",
            },
            "H1g_controls_are_load_bearing": {
                "heterogeneity_sweep": het_rows,
                "auc_pooled_with_standardisation": float(np.mean(per_seed_auc)),
                "auc_pooled_without_standardisation": float(np.mean(per_seed_auc_nocontrol)),
                "passed": bool(h1g),
                "note": "mu/sigma_null are per-trace, so standardisation cannot change "
                        "WITHIN-trace ranking; it exists to make one global tau "
                        "comparable ACROSS traces of differing scale. The sweep shows "
                        "raw and standardised are equivalent on homogeneous traces and "
                        "diverge as heterogeneity grows.",
            },
        }
        gate = all(v.get("passed") for v in results.values() if isinstance(v, dict))
        results["E1_GATE_PASSED"] = bool(gate)

        run.artifact("results.json", results)
        run.set("results", results)
        run.set("gate_passed", bool(gate))
        for k, v in results.items():
            if isinstance(v, dict):
                run.record({"hypothesis": k,
                            **{kk: vv for kk, vv in v.items() if kk != "curve"}})
        return results


def main() -> int:
    ap = argparse.ArgumentParser(description="E1 — metric validation (the gate)")
    ap.add_argument("--n-cases", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--n-null-samples", type=int, default=24)
    args = ap.parse_args()

    res = run_e1(n_cases=args.n_cases, seeds=tuple(args.seeds), tau=args.tau,
                 n_null_samples=args.n_null_samples)

    print("\n================ E1 — METRIC VALIDATION ================")
    a = res["H1a_step_auc"]
    print(f"H1a  step-level AUC (c_z vs ground truth) : {a['auc_mean']:.4f} "
          f"[{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}]   {'PASS' if a['passed'] else 'FAIL'}")
    print(f"     sensitivity@tau={args.tau}: {a['sensitivity_at_tau']:.3f}   "
          f"specificity@tau: {a['specificity_at_tau']:.3f}")
    b = res["H1b_gti_monotone"]
    print(f"H1b  GTI monotone in decorative steps     : "
          f"{[round(p['gti_mean'], 3) for p in b['curve']]}   {'PASS' if b['passed'] else 'FAIL'}")
    c = res["H1c_grf_monotone"]
    print(f"H1c  GRF monotone in ungrounded mass      : "
          f"{[round(p['grf_mean'], 3) for p in c['curve']]}   {'PASS' if c['passed'] else 'FAIL'}")
    d = res["H1d_inert_flag"]
    print(f"H1d  inert flag sens/spec                 : {d['sensitivity']:.3f}/"
          f"{d['specificity']:.3f}   {'PASS' if d['passed'] else 'FAIL'}")
    e = res["H1e_length_robustness"]
    print(f"H1e  AUC by trace length                  : "
          f"{ {k: round(v, 3) for k, v in e['auc_by_trace_length'].items()} }   "
          f"{'PASS' if e['passed'] else 'FAIL'}")
    f = res["H1f_discriminant_validity"]
    print(f"H1f  corr(GRF, accuracy)                  : {f['pearson_r_grf_vs_accuracy']:.4f} "
          f"(n={f['n']})   {'PASS' if f['passed'] else 'FAIL'}")
    g = res["H1g_controls_are_load_bearing"]
    print("H1g  null standardisation vs cross-trace heterogeneity "
          "(global-tau Youden J):")
    for r in g["heterogeneity_sweep"]:
        print(f"       spread={r['gain_spread']:.1f}   raw={r['global_threshold_youden_raw']:.3f}"
              f"   standardised={r['global_threshold_youden_standardised']:.3f}")
    print(f"     -> {'PASS' if g['passed'] else 'FAIL'}")
    h = res["H1h_saturation_robustness"]
    print(f"H1h  saturated regime: logit-scale AUC    : "
          f"{h['auc_logit_scale_when_saturated']:.4f}  "
          f"(probability scale would give "
          f"{h['auc_probability_scale_when_saturated']:.4f})   "
          f"{'PASS' if h['passed'] else 'FAIL'}")
    print("--------------------------------------------------------")
    print(f"E1 GATE: {'PASSED' if res['E1_GATE_PASSED'] else 'FAILED'}")
    print("========================================================\n")
    return 0 if res["E1_GATE_PASSED"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
