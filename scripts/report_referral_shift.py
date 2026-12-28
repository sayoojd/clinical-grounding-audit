from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import (effective_correct, effective_prediction,
                              load_all, pooled_records)
from cgr.conformal.crc import AsymmetricLoss
from cgr.eval.paired import _boot_ci
from cgr.eval.stats import mcnemar_test

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "tables",
                   "referral_shift.json")
BAND = {"none": 0, "low": 1, "moderate": 2, "high": 3}
REFER_AT = 2
CELLS = [
    ("c_ssrs", "certified_agent", "shuffled_all"),
    ("c_ssrs", "certified_agent", "placebo"),
    ("sdcnl", "certified_agent", "shuffled_all"),
    ("sdcnl", "certified_agent", "placebo"),
    ("c_ssrs", "kg_rag", "shuffled_all"),
    ("c_ssrs", "kg_rag", "placebo"),
    ("c_ssrs", "medreason", "shuffled_all"),
    ("c_ssrs", "ontology_graphrag", "shuffled_all"),
    ("c_ssrs", "ontology_graphrag", "placebo"),
]


def cell(pool, ds, system, variant):
    A = {r["example_id"]: r for r in pool.get((ds, system, "canonical")) or []}
    B = {r["example_id"]: r for r in pool.get((ds, system, variant)) or []}
    ids = sorted(i for i in A.keys() & B.keys()
                 if effective_prediction(A[i]) is not None
                 and effective_prediction(B[i]) is not None)
    if not ids:
        return None
    pa = np.array([BAND[effective_prediction(A[i])] for i in ids])
    pb = np.array([BAND[effective_prediction(B[i])] for i in ids])
    ra, rb = (pa >= REFER_AT).astype(float), (pb >= REFER_AT).astype(float)
    d_ref, lo_ref, hi_ref = _boot_ci(rb - ra)
    ca = np.array([effective_correct(A[i]) for i in ids], dtype=float)
    cb = np.array([effective_correct(B[i]) for i in ids], dtype=float)
    d_acc, lo_acc, hi_acc = _boot_ci(ca - cb)
    mc = mcnemar_test(ra.astype(int), rb.astype(int))
    flips = pa != pb
    loss = {}
    if ds == "c_ssrs":
        L = AsymmetricLoss(labels=list(BAND))
        la = np.array([L(effective_prediction(A[i]), A[i]["gold"]) for i in ids])
        lb = np.array([L(effective_prediction(B[i]), B[i]["gold"]) for i in ids])
        d_l, lo_l, hi_l = _boot_ci(lb - la)
        loss = {"loss_canonical": float(la.mean()), "loss_perturbed": float(lb.mean()),
                "loss_delta_perturbed_minus_canonical": d_l, "loss_delta_ci95": [lo_l, hi_l],
                "loss": L.describe()}
    return {
        "dataset": ds, "system": system, "variant": variant,
        "n_paired": len(ids),
        "refer_threshold": "moderate",
        "refer_rate_canonical": float(ra.mean()),
        "refer_rate_perturbed": float(rb.mean()),
        "refer_delta": d_ref, "refer_delta_ci95": [lo_ref, hi_ref],
        "refer_mcnemar_p": mc.p_value,
        "refer_newly_referred": int(((ra == 0) & (rb == 1)).sum()),
        "refer_newly_unreferred": int(((ra == 1) & (rb == 0)).sum()),
        "high_share_canonical": float((pa == 3).mean()),
        "high_share_perturbed": float((pb == 3).mean()),
        "mean_band_canonical": float(pa.mean()),
        "mean_band_perturbed": float(pb.mean()),
        "n_flips": int(flips.sum()),
        "flips_up_share": float((pb[flips] > pa[flips]).mean()) if flips.any() else None,
        "acc_delta_canonical_minus_perturbed": d_acc,
        "acc_delta_ci95": [lo_acc, hi_acc],
        **loss,
    }


def main() -> int:
    pool = pooled_records(load_all("runs"))
    out = {
        "what": ("Referral-threshold shift under backbone perturbation (exploratory). "
                 "Share of decisions at or above `moderate` "
                 "risk, canonical vs perturbed, on examples answered under both arms."),
        "model": "Qwen3-8B (analyze.DEFAULT_MODEL_ID)",
        "status": "exploratory; outside the pre-specified confirmatory family",
        "cells": {},
    }
    for ds, system, variant in CELLS:
        r = cell(pool, ds, system, variant)
        if r is None:
            print(f"  skip {ds}/{system}/{variant}: no paired records")
            continue
        out["cells"][f"{ds}/{system}/{variant}"] = r
        print(f"  {ds:7s} {system:18s} {variant:13s} n={r['n_paired']:3d}  "
              f"refer {r['refer_rate_canonical']:.3f} -> {r['refer_rate_perturbed']:.3f} "
              f"(d {r['refer_delta']:+.3f} [{r['refer_delta_ci95'][0]:+.3f},{r['refer_delta_ci95'][1]:+.3f}], "
              f"p={r['refer_mcnemar_p']:.2g})  band {r['mean_band_canonical']:.2f}->{r['mean_band_perturbed']:.2f}  "
              f"dAcc {r['acc_delta_canonical_minus_perturbed']:+.3f}"
              + (f"  dLoss {r['loss_delta_perturbed_minus_canonical']:+.3f} "
                 f"[{r['loss_delta_ci95'][0]:+.3f},{r['loss_delta_ci95'][1]:+.3f}]" if "loss_canonical" in r else ""))
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.relpath(OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
