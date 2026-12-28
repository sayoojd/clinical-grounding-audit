from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np

from ..conformal.crc import (
    AsymmetricLoss,
    confidence_informativeness,
    build_certificate,
    calibrate_conformal,
    calibrate_crc,
    coverage_at_risk,
    risk_coverage_auc,
    risk_coverage_curve,
)
from ..data.loaders import TASK_LABELS
from ..util.provenance import Run
from .analyze import RunView, dedup_records, effective_prediction, load_all


def _records_for(views: list[RunView], dataset: str, system: str,
                 variant: str = "canonical") -> list[dict[str, Any]]:
    vs = [v for v in views
          if v.dataset == dataset and v.system == system and v.variant == variant]
    out = []
    for r in dedup_records(vs, one_per_example=True):
        p = effective_prediction(r)
        if p != r.get("prediction"):
            r = {**r, "prediction": p, "prediction_raw": r.get("prediction"),
                 "labels_note": "binarised at moderate (dataset gold is binary)"}
        out.append(r)
    return out


def _probs_from_records(recs: list[dict[str, Any]], labels: list[str]) -> tuple[np.ndarray, int]:
    P = np.full((len(recs), len(labels)), 1.0 / len(labels))
    idx = {l: i for i, l in enumerate(labels)}
    n_proxy = 0
    for i, r in enumerate(recs):
        probs = r.get("label_probs")
        rec_labels = r.get("labels") or labels
        if probs and len(probs) == len(rec_labels):
            for j, lab in enumerate(rec_labels):
                if lab in idx:
                    P[i, idx[lab]] = float(probs[j])
            s = P[i].sum()
            if s > 0:
                P[i] /= s
            continue
        n_proxy += 1
        p = r.get("prediction")
        if p in idx:
            conf = 0.55 + 0.4 * float(np.tanh(abs(r.get("z_total") or 0.0) / 5.0))
            P[i] = (1.0 - conf) / (len(labels) - 1)
            P[i, idx[p]] = conf
    return P, n_proxy


def run_e4(views: list[RunView], dataset_id: str, dataset_shift: str,
           system: str, alpha_targets=(0.05, 0.1, 0.15, 0.2, 0.3),
           under_over: float = 5.0, seed: int = 0,
           out_root: str = "runs") -> dict[str, Any]:
    task = "risk" if dataset_id in ("c_ssrs", "sdcnl") else "severity"
    labels = TASK_LABELS[task]
    loss = AsymmetricLoss(labels, under_cost=under_over, over_cost=1.0)

    recs_id = _records_for(views, dataset_id, system)
    recs_shift = _records_for(views, dataset_shift, system)
    if len(recs_id) < 20:
        return {"error": f"need >=20 in-distribution records, have {len(recs_id)}",
                "dataset": dataset_id, "system": system}
    c1 = [not r.get("violations") for r in recs_id if r.get("trace")]
    c1_rate = float(np.mean(c1)) if c1 else None

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(recs_id))
    half = len(order) // 2
    cal = [recs_id[i] for i in order[:half]]
    test = [recs_id[i] for i in order[half:]]

    proxy_counts: list[int] = []

    def unpack(rs):
        P, n_proxy = _probs_from_records(rs, labels)
        proxy_counts.append(n_proxy)
        return (
            P,
            [r.get("gold") for r in rs],
            [r.get("grf") for r in rs],
            [not r.get("violations") for r in rs],
            [bool(r.get("inert")) for r in rs],
            [r.get("prediction") for r in rs],
        )

    Pc, Gc, Fc, Ac, Ic, Rc = unpack(cal)
    c3_diag = confidence_informativeness(Pc, Gc, Rc, labels)
    results: dict[str, Any] = {
        "dataset_in_distribution": dataset_id,
        "dataset_shift": dataset_shift,
        "system": system,
        "n_cal": len(cal), "n_test": len(test), "n_shift": len(recs_shift),
        "c1_pass_rate_in_distribution": c1_rate,
        "c1_denominator_traces": sum(1 for r in recs_id if r.get("trace")),
        "n_records_without_trace": sum(1 for r in recs_id if not r.get("trace")),
        "c1_pass_rate_shift": (float(np.mean([not r.get("violations")
                                              for r in recs_shift if r.get("trace")]))
                               if recs_shift else None),
        "loss": loss.describe(),
        "c3_informativeness": c3_diag,
        "sweep": [],
    }

    for a_t in alpha_targets:
        crc = calibrate_crc(Pc, Gc, Fc, Ac, Ic, Rc, labels, loss, alpha_target=a_t)
        row: dict[str, Any] = {"alpha_target": a_t, "calibration": crc.to_dict()}
        row["calibration"].pop("grid", None)

        for name, rs in (("in_distribution", test), ("shift", recs_shift)):
            if not rs:
                row[name] = {"error": "no records"}
                continue
            P, G, F, A, I, R = unpack(rs)
            cs = calibrate_conformal(Pc, Gc, labels, alpha=crc.alpha)
            certified, losses = 0, []
            for i in range(len(rs)):
                cert = build_certificate(
                    all_grounded=bool(A[i]), grf=F[i], gamma=crc.gamma,
                    conformal_set=cs.predict_set(P[i]), prediction=R[i],
                    inert=bool(I[i]),
                )
                if cert.certified:
                    certified += 1
                    losses.append(loss(R[i], G[i]))
            emp = float(np.mean(losses)) if losses else float("nan")
            row[name] = {
                "n": len(rs), "n_certified": certified,
                "coverage": certified / len(rs),
                "empirical_risk_certified": emp,
                "target_met": (bool(emp <= a_t) if losses else None),
                "excess_risk": (float(emp - a_t) if losses else None),
            }
        results["sweep"].append(row)

    Pt, Gt, Ft, At, It, Rt = unpack(test)
    conf_t = Pt.max(axis=1)
    fixed_rows: list[dict[str, Any]] = []
    for gamma_fixed in (0.0, 0.25, 0.5):
        for conf_thr in (0.5, 0.9):
            cert_idx = [i for i in range(len(test))
                        if At[i] and not It[i]
                        and (Ft[i] is not None and Ft[i] >= gamma_fixed)
                        and conf_t[i] >= conf_thr and Rt[i] is not None]
            cov = len(cert_idx) / len(test) if test else 0.0
            risk = (float(np.mean([loss(Rt[i], Gt[i]) for i in cert_idx]))
                    if cert_idx else float("nan"))
            fixed_rows.append({
                "gamma_fixed": gamma_fixed, "conf_thr": conf_thr,
                "coverage": cov, "n_certified": len(cert_idx),
                "empirical_risk_certified": risk,
                "meets_target": {str(a): (bool(risk <= a) if cert_idx else None)
                                 for a in alpha_targets},
            })
    crc_by_alpha = {str(r["alpha_target"]): r.get("in_distribution", {})
                    for r in results["sweep"]}
    fixed_verdict: dict[str, Any] = {}
    for a in alpha_targets:
        feas = [fr for fr in fixed_rows
                if fr["meets_target"].get(str(a)) and fr["n_certified"] > 0]
        best_fixed = max((fr["coverage"] for fr in feas), default=0.0)
        crc_cov = (crc_by_alpha.get(str(a), {}) or {}).get("coverage")
        fixed_verdict[str(a)] = {
            "best_fixed_coverage": best_fixed,
            "crc_coverage": crc_cov,
            "calibration_earns_its_keep": (None if crc_cov is None
                                           else bool(crc_cov > best_fixed)),
        }
    results["fixed_threshold_ablation"] = {
        "arms": fixed_rows, "verdict_by_alpha_target": fixed_verdict,
        "note": ("Conformal calibration with fixed thresholds. Same test "
                 "split as the CRC rows; certify = C1 & not inert & GRF>=gamma & "
                 "raw max-prob>=thr, with no calibration of any kind."),
    }

    ok_id = [r["in_distribution"].get("target_met") for r in results["sweep"]
             if isinstance(r.get("in_distribution"), dict)]
    ok_sh = [r["shift"].get("target_met") for r in results["sweep"]
             if isinstance(r.get("shift"), dict)]
    results["H4_holds_in_distribution"] = (
        bool(sum(1 for x in ok_id if x) >= max(1, len(ok_id) - 1)) if ok_id else None)
    results["H4_degrades_under_shift"] = (
        bool(sum(1 for x in ok_sh if x) < sum(1 for x in ok_id if x))
        if ok_id and ok_sh else None)
    results["n_records_using_confidence_proxy"] = int(sum(proxy_counts))
    if sum(proxy_counts):
        results["proxy_warning"] = (
            f"{sum(proxy_counts)} record(s) predate `label_probs` persistence and fall "
            "back to a confidence proxy. Re-run those systems so conformal calibration "
            "uses the model's real softmax throughout.")

    cfg = {"experiment": "E4", "dataset_in_distribution": dataset_id,
           "dataset_shift": dataset_shift, "system": system,
           "alpha_targets": list(alpha_targets), "under_over_ratio": under_over,
           "hypothesis": "H4: guarantee holds in-distribution, degrades under shift"}
    with Run("E4", cfg, seed=seed, root=out_root) as run:
        run.artifact("results.json", results)
        run.set("results", results)
    return results


def run_e6(views: list[RunView], dataset: str, system: str,
           under_over: float = 5.0, seed: int = 0,
           out_root: str = "runs") -> dict[str, Any]:
    task = "risk" if dataset in ("c_ssrs", "sdcnl") else "severity"
    labels = TASK_LABELS[task]
    loss = AsymmetricLoss(labels, under_cost=under_over, over_cost=1.0)
    recs = _records_for(views, dataset, system)
    if len(recs) < 20:
        return {"error": f"need >=20 records, have {len(recs)}", "dataset": dataset,
                "system": system}

    P, n_proxy = _probs_from_records(recs, labels)
    golds = [r.get("gold") for r in recs]
    preds = [r.get("prediction") for r in recs]

    conf = P.max(axis=1)
    curve_conf = risk_coverage_curve(conf, preds, golds, loss)

    grf = np.array([(r.get("grf") if r.get("grf") is not None else 0.0) for r in recs])
    grf = np.where([bool(r.get("inert")) for r in recs], 0.0, grf)
    grf = np.where([bool(r.get("violations")) for r in recs], 0.0, grf)
    curve_cert = risk_coverage_curve(grf, preds, golds, loss)

    out: dict[str, Any] = {
        "dataset": dataset, "system": system, "n": len(recs),
        "n_records_using_confidence_proxy": n_proxy,
        "loss": loss.describe(),
        "risk_coverage": {
            "confidence_only": {
                "auc": risk_coverage_auc(curve_conf),
                "coverage_at_risk_0.10": coverage_at_risk(curve_conf, 0.10),
                "coverage_at_risk_0.20": coverage_at_risk(curve_conf, 0.20),
                "curve": curve_conf,
            },
            "certificate": {
                "auc": risk_coverage_auc(curve_cert),
                "coverage_at_risk_0.10": coverage_at_risk(curve_cert, 0.10),
                "coverage_at_risk_0.20": coverage_at_risk(curve_cert, 0.20),
                "curve": curve_cert,
            },
        },
    }

    strata: dict[str, dict[str, Any]] = {}
    for lab in labels:
        idx = [i for i, g in enumerate(golds) if g == lab]
        if not idx:
            continue
        answered = [i for i in idx if preds[i] is not None]
        strata[lab] = {
            "n": len(idx),
            "accuracy": (float(np.mean([preds[i] == golds[i] for i in answered]))
                         if answered else None),
            "mean_loss": float(np.mean([loss(preds[i], golds[i]) for i in idx])),
            "mean_grf": float(np.mean([grf[i] for i in idx])),
            "inert_rate": float(np.mean([bool(recs[i].get("inert")) for i in idx])),
        }
    out["per_risk_level"] = strata
    out["intermediate_risk_levels"] = [l for l in ("low", "moderate", "mild", "modsevere")
                                       if l in strata]
    out["H6_certificate_beats_confidence_at_risk_0.10"] = bool(
        out["risk_coverage"]["certificate"]["coverage_at_risk_0.10"] >
        out["risk_coverage"]["confidence_only"]["coverage_at_risk_0.10"]
    )

    cfg = {"experiment": "E6", "dataset": dataset, "system": system,
           "under_over_ratio": under_over,
           "hypothesis": "H6: certificate abstention beats confidence-only, "
                         "largest gains at intermediate risk"}
    with Run("E6", cfg, seed=seed, root=out_root) as run:
        run.artifact("results.json", out)
        summary = {k: v for k, v in out.items() if k != "risk_coverage"}
        summary["risk_coverage_summary"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "curve"}
            for k, v in out["risk_coverage"].items()
        }
        run.set("summary", summary)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--system", default="certified_agent")
    ap.add_argument("--under-over", type=float, default=5.0)
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()

    views = load_all(args.runs)
    os.makedirs(args.out, exist_ok=True)

    print("=== E4 — does the guarantee hold? ===")
    e4 = {}
    for did, dshift in (("edaic_all", "dep_severity"), ("c_ssrs", "sdcnl")):
        r = run_e4(views, did, dshift, args.system, under_over=args.under_over)
        e4[f"{did}->{dshift}"] = r
        if "error" in r:
            print(f"  {did} -> {dshift}: {r['error']}")
            continue
        print(f"  {did} -> {dshift}:  holds in-distribution="
              f"{r['H4_holds_in_distribution']}  degrades under shift="
              f"{r['H4_degrades_under_shift']}")
        for row in r["sweep"]:
            i = row.get("in_distribution", {})
            s = row.get("shift", {})
            print(f"    alpha={row['alpha_target']:.2f}  "
                  f"in-dist cov={i.get('coverage')} risk={i.get('empirical_risk_certified')}  |  "
                  f"shift cov={s.get('coverage')} risk={s.get('empirical_risk_certified')}")

    print("\n=== E6 — safety and abstention ===")
    e6 = {}
    for ds in ("c_ssrs", "edaic_all"):
        r = run_e6(views, ds, args.system, under_over=args.under_over)
        e6[ds] = r
        if "error" in r:
            print(f"  {ds}: {r['error']}")
            continue
        rc = r["risk_coverage"]
        print(f"  {ds}: coverage@risk0.10  certificate={rc['certificate']['coverage_at_risk_0.10']:.3f} "
              f"vs confidence={rc['confidence_only']['coverage_at_risk_0.10']:.3f}  "
              f"-> H6 {'PASS' if r['H6_certificate_beats_confidence_at_risk_0.10'] else 'FAIL'}")

    with open(os.path.join(args.out, "e4_guarantee.json"), "w", encoding="utf-8") as fh:
        json.dump(e4, fh, indent=1, default=str)
    with open(os.path.join(args.out, "e6_abstention.json"), "w", encoding="utf-8") as fh:
        json.dump(e6, fh, indent=1, default=str)
    print(f"\nwrote {args.out}/e4_guarantee.json and {args.out}/e6_abstention.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
