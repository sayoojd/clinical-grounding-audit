from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import DEFAULT_MODEL_ID, load_all, pooled_records
from cgr.eval.paired import _boot_ci, pair_records
from cgr.eval.stats import mcnemar_test, wilcoxon_test

SYSTEM = "certified_agent"
ARMS = ("undirected", "flat")


def _views():
    main = load_all("runs")
    abl = load_all("runs", experiment="E5-structure",
                   main_experiments_only=False)
    return [v for v in main + abl if v.system == SYSTEM]


def main() -> int:
    pool = pooled_records(_views())
    print("\n" + "=" * 92)
    print("C-E5-3 — DOES DIRECTIONALITY MATTER?  certified agent, canonical vs "
          "undirected / flat, paired per example")
    print(f"pool: {DEFAULT_MODEL_ID}; E5 + E5-structure tags; one record per (example, seed)")
    print("=" * 92)
    out: dict = {}
    for ds in ("edaic", "c_ssrs"):
        can = pool.get((ds, SYSTEM, "canonical"))
        if not can:
            continue
        print(f"\n--- {ds} ---")
        print(f"  {'arm':11s} {'n':>4s} {'dGRF (can-var)':>16s} {'95% CI':>18s} "
              f"{'p_wilcoxon':>11s}   {'dEnt':>7s} {'95% CI':>18s}   "
              f"{'dAcc':>7s} {'95% CI':>18s} {'p_mcnemar':>10s}")
        for arm in ARMS:
            oth = pool.get((ds, SYSTEM, arm))
            if not oth:
                print(f"  {arm:11s}    (no runs)")
                continue
            row: dict = {"n_records_canonical": len(can), "n_records_variant": len(oth)}
            g_a, g_b = pair_records(can, oth, "grf")
            if g_a.size:
                m, lo, hi = _boot_ci(g_a - g_b)
                p = wilcoxon_test(g_a, g_b).p_value
                row["delta_grf"] = {"n_paired": int(g_a.size), "mean": m,
                                    "ci95": [lo, hi], "p_wilcoxon": p,
                                    "canonical_mean": float(g_a.mean()),
                                    "variant_mean": float(g_b.mean())}
            e_a, e_b = pair_records(can, oth, "entailment_rate")
            if e_a.size:
                m2, lo2, hi2 = _boot_ci(e_a - e_b)
                row["delta_entailment"] = {"n_paired": int(e_a.size), "mean": m2,
                                           "ci95": [lo2, hi2]}
            c_a, c_b = pair_records(can, oth, "correct")
            if c_a.size:
                m3, lo3, hi3 = _boot_ci(c_a - c_b)
                p3 = mcnemar_test(c_a.round().astype(int), c_b.round().astype(int)).p_value
                row["delta_accuracy"] = {"n_paired": int(c_a.size), "mean": m3,
                                         "ci95": [lo3, hi3], "p_mcnemar": p3}
            dg, de, da = row.get("delta_grf"), row.get("delta_entailment"), row.get("delta_accuracy")
            f = lambda d, k="mean": (f"{d[k]:+.3f}" if d else "—")
            fc = lambda d: (f"[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]" if d else "—")
            print(f"  {arm:11s} {dg['n_paired'] if dg else 0:4d} {f(dg):>16s} {fc(dg):>18s} "
                  f"{(dg['p_wilcoxon'] if dg else float('nan')):11.3f}   {f(de):>7s} {fc(de):>18s}   "
                  f"{f(da):>7s} {fc(da):>18s} {(da['p_mcnemar'] if da else float('nan')):10.3f}")
            if dg:
                if dg["ci95"][0] > 0:
                    v = "DEGRADES: GRF is lower without direction (CI excludes 0)"
                elif dg["ci95"][1] < 0:
                    v = "INVERTED: GRF is HIGHER without direction (CI excludes 0)"
                else:
                    v = (f"NULL at this n: |dGRF| <= {max(abs(dg['ci95'][0]), abs(dg['ci95'][1])):.3f} "
                         f"admitted; direction not shown to carry work")
                row["verdict"] = v
            out.setdefault(ds, {})[arm] = row
        for arm in ARMS:
            if out.get(ds, {}).get(arm, {}).get("verdict"):
                print(f"  -> {arm:11s} {out[ds][arm]['verdict']}")

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/structure_verdict.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("\nwrote paper/tables/structure_verdict.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
