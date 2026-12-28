from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import effective_correct, load_all, pooled_records
from cgr.eval.paired import min_detectable_delta

RNG = np.random.default_rng(0)
GATE_ACC_DROP = 0.02
SYSTEMS = ("certified_agent", "medreason", "kg_rag")
VARIANTS = ("shuffled", "shuffled_all", "placebo", "undirected", "flat")


def _paired(a_recs, b_recs, key):
    A, B = {}, {}
    for recs, into in ((a_recs, A), (b_recs, B)):
        for r in recs:
            v = effective_correct(r) if key == "correct" else r.get(key)
            if v is None or "example_id" not in r:
                continue
            into.setdefault(r["example_id"], []).append(float(v))
    ids = sorted(set(A) & set(B))
    return (np.array([float(np.mean(A[i])) for i in ids]),
            np.array([float(np.mean(B[i])) for i in ids]))


def _boot_ci(d: np.ndarray, n: int = 10000):
    if d.size == 0:
        return None, None, None
    rng = np.random.default_rng(0)
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def _mcnemar(a: np.ndarray, b: np.ndarray):
    from scipy.stats import binomtest
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return float(binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def main() -> int:
    idx = pooled_records(load_all("runs"))
    datasets = sorted({k[0] for k in idx})

    print("\n" + "=" * 100)
    print("PAIRED UNCERTAINTY ON BACKBONE-PERTURBATION DELTAS   (canonical - variant)")
    print("negative dAcc = the CORRUPTED backbone scored higher.  gate fires at dAcc > "
          f"{GATE_ACC_DROP}")
    print("pool: Qwen3-8B main-experiment runs only, one record per (example, seed)")
    print("=" * 100)

    out: dict = {}
    any_sig = False
    n_rows = 0
    for ds in datasets:
        header = False
        for s in SYSTEMS:
            can = idx.get((ds, s, "canonical"))
            if not can:
                continue
            for var in VARIANTS:
                oth = idx.get((ds, s, var))
                if not oth:
                    continue
                a, b = _paired(can, oth, "correct")
                if a.size == 0:
                    continue
                if not header:
                    print(f"\n--- {ds} ---")
                    print(f"  {'system':17s} {'variant':13s} {'n':>4s} {'dAcc':>7s} "
                          f"{'95% CI':>18s} {'McNemar p':>11s} {'b/w':>8s}  gate"
                          f"   dGRF [95% CI]")
                    header = True
                d = a - b
                n_rows += 1
                m, lo, hi = _boot_ci(d)
                p, n01, n10 = _mcnemar(a, b)
                sig = p < 0.05
                any_sig = any_sig or sig
                gate = "PASS" if (m or 0) > GATE_ACC_DROP else "fail"
                flag = "*" if sig else " "
                ga, gb = _paired(can, oth, "grf")
                gm, glo, ghi = _boot_ci(ga - gb) if ga.size else (None, None, None)
                gtxt = (f"{gm:+.3f} [{glo:+.3f},{ghi:+.3f}] n={ga.size}"
                        if gm is not None else "—")
                print(f"  {s:17s} {var:13s} {a.size:4d} {m:+7.3f} "
                      f"  [{lo:+.3f},{hi:+.3f}] {p:10.3f}{flag} {n01:3d}/{n10:<4d} {gate}"
                      f"   {gtxt}")
                out.setdefault(ds, {}).setdefault(s, {})[var] = {
                    "n_paired": int(a.size), "delta_accuracy": m,
                    "ci95_low": lo, "ci95_high": hi, "mcnemar_p": p,
                    "n_canonical_only": n01, "n_variant_only": n10,
                    "significant_at_05": bool(sig),
                    "min_detectable": min_detectable_delta(int(a.size)),
                    "gate_fires": gate == "PASS",
                    "gate_agrees_with_test": (gate == "PASS") == bool(sig and (m or 0) > 0),
                    "delta_grf": {"n_paired": int(ga.size), "mean": gm,
                                  "ci95_low": glo, "ci95_high": ghi},
                }

    print("\n" + "-" * 100)
    print("RESOLUTION: smallest |dAcc| an n-sized paired comparison can detect "
          "(alpha=.05, ~25% discordant)")
    for n in (56, 100, 200, 400, 800):
        disc = 0.25 * n
        print(f"   n={n:4d}   discordant~{disc:5.1f}   min detectable |dAcc| ~ "
              f"{1.96*np.sqrt(disc)/n:.3f}"
              + ("   <-- current E-DAIC" if n == 56 else ""))
    print("-" * 100)
    if n_rows == 0:
        print("\n  NO paired comparisons could be formed — check that canonical and")
        print("  perturbed runs share example_ids. Nothing is concluded here.")
    elif not any_sig:
        print(f"\n  NO delta reaches significance ({n_rows} comparisons). Every 'PASS'")
        print("  in the shuffle-control table is a threshold firing inside the noise")
        print("  band; the gate cannot distinguish backbone dependence from sampling")
        print("  variation at these sample sizes.")
    print()

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/paired_deltas.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/paired_deltas.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
