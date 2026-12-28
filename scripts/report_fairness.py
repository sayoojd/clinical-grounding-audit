from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import load_all, pooled_records
from cgr.eval.paired import _boot_ci

MIN_GROUP_N = 20


def _gap_ci(xa: np.ndarray, xb: np.ndarray, n_boot: int = 10_000, seed: int = 0):
    if xa.size == 0 or xb.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    ma = xa[rng.integers(0, xa.size, size=(n_boot, xa.size))].mean(axis=1)
    mb = xb[rng.integers(0, xb.size, size=(n_boot, xb.size))].mean(axis=1)
    d = ma - mb
    return (float(xa.mean() - xb.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)))


def _f(v, n=3):
    return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.{n}f}"


def _group_of(rec: dict) -> str | None:
    g = rec.get("gender")
    if g is None or g == "":
        return None
    s = str(g).strip().lower()
    return {"1": "male", "1.0": "male", "m": "male", "male": "male",
            "0": "female", "0.0": "female", "f": "female",
            "female": "female"}.get(s, s)


def main() -> int:
    pool = pooled_records(load_all("runs"))

    print("\n" + "=" * 92)
    print("E9 — SUBGROUP ACCURACY AND SUBGROUP GRF   (H9: certification must not "
          "amplify disparity)")
    print("=" * 92)

    out: dict = {}
    any_group = False
    for key in sorted(pool):
        ds, sysname, variant = key
        if variant != "canonical":
            continue
        recs = pool[key]
        groups: dict[str, list[dict]] = defaultdict(list)
        n_ungrouped = 0
        for r in recs:
            g = _group_of(r)
            if g is None:
                n_ungrouped += 1
            else:
                groups[g].append(r)
        usable = {g: rs for g, rs in groups.items() if len(rs) >= MIN_GROUP_N}
        if len(usable) < 2:
            continue
        any_group = True
        print(f"\n--- {ds} / {sysname} ---   "
              f"({n_ungrouped} record(s) with no group label, excluded)")
        print(f"  {'group':10s} {'n':>5s} {'acc':>7s} {'95% CI':>18s} "
              f"{'GRF':>7s} {'95% CI':>18s} {'abstain':>8s}")
        stats: dict[str, dict] = {}
        for g, rs in sorted(usable.items()):
            acc = np.array([float(r["correct"]) for r in rs
                            if r.get("correct") is not None])
            grf = np.array([float(r["grf"]) for r in rs if r.get("grf") is not None])
            abst = float(np.mean([1.0 if r.get("abstained") else 0.0 for r in rs]))
            a_m, a_lo, a_hi = _boot_ci(acc) if acc.size else (None, None, None)
            g_m, g_lo, g_hi = _boot_ci(grf) if grf.size else (None, None, None)
            print(f"  {g:10s} {len(rs):5d} {_f(a_m):>7s} "
                  f"  [{_f(a_lo)},{_f(a_hi)}] {_f(g_m):>7s} "
                  f"  [{_f(g_lo)},{_f(g_hi)}] {abst:8.3f}")
            stats[g] = {"n": len(rs), "accuracy": a_m, "acc_ci": [a_lo, a_hi],
                        "GRF": g_m, "grf_ci": [g_lo, g_hi], "abstention_rate": abst}

        gs = sorted(stats)
        if len(gs) == 2:
            a, b = gs
            d_acc = (stats[a]["accuracy"] or 0) - (stats[b]["accuracy"] or 0)
            d_grf = (stats[a]["GRF"] or 0) - (stats[b]["GRF"] or 0)
            xa = np.array([1.0 if r.get("abstained") else 0.0 for r in usable[a]])
            xb = np.array([1.0 if r.get("abstained") else 0.0 for r in usable[b]])
            d_abs, abs_lo, abs_hi = _gap_ci(xa, xb)
            acc_a = np.array([float(r["correct"]) for r in usable[a]
                              if r.get("correct") is not None])
            acc_b = np.array([float(r["correct"]) for r in usable[b]
                              if r.get("correct") is not None])
            _, acc_lo, acc_hi = _gap_ci(acc_a, acc_b)
            grf_a = np.array([float(r["grf"]) for r in usable[a] if r.get("grf") is not None])
            grf_b = np.array([float(r["grf"]) for r in usable[b] if r.get("grf") is not None])
            _, grf_lo, grf_hi = _gap_ci(grf_a, grf_b)
            print(f"  abstention gap ({a} - {b})         {d_abs:+.3f}  "
                  f"[{abs_lo:+.3f},{abs_hi:+.3f}]")

            def _certified(rs):
                return [r for r in rs if not r.get("violations")
                        and not r.get("inert") and not r.get("abstained")]
            ca, cb = _certified(usable[a]), _certified(usable[b])
            cert_gap = None
            if len(ca) >= MIN_GROUP_N and len(cb) >= MIN_GROUP_N:
                aa = np.mean([float(r["correct"]) for r in ca
                              if r.get("correct") is not None] or [np.nan])
                bb = np.mean([float(r["correct"]) for r in cb
                              if r.get("correct") is not None] or [np.nan])
                cert_gap = float(aa - bb)
            print(f"\n  accuracy gap ({a} - {b})           {d_acc:+.3f}")
            print(f"  GRF gap      ({a} - {b})           {d_grf:+.3f}")
            if cert_gap is None:
                print(f"  gap among CERTIFIED decisions      — "
                      f"(n={len(ca)}/{len(cb)} below the {MIN_GROUP_N} floor)")
                print("  -> H9 UNTESTED here: too few certified decisions per group.")
            else:
                worse = abs(cert_gap) > abs(d_acc) + 1e-9
                print(f"  gap among CERTIFIED decisions      {cert_gap:+.3f}"
                      f"   (n={len(ca)}/{len(cb)})")
                print(f"  -> H9 {'VIOLATED — certification WIDENS the gap' if worse else 'holds: certification does not widen the gap'}")
            stats["_disparity"] = {"pair": [a, b], "delta_accuracy": d_acc,
                                   "delta_accuracy_ci": [acc_lo, acc_hi],
                                   "delta_GRF": d_grf,
                                   "delta_GRF_ci": [grf_lo, grf_hi],
                                   "delta_abstention": d_abs,
                                   "delta_abstention_ci": [abs_lo, abs_hi],
                                   "delta_accuracy_certified": cert_gap,
                                   "certification_amplifies": (
                                       None if cert_gap is None
                                       else bool(abs(cert_gap) > abs(d_acc)))}
        out[f"{ds}/{sysname}"] = stats

    if not any_group:
        print("\n  No dataset has >=2 subgroups of at least "
              f"{MIN_GROUP_N} records with a group label.")
        print("  E-DAIC ships `Gender`; C-SSRS and the Reddit-derived corpora do not,")
        print("  and no group attribute is inferred from text — inferring one would")
        print("  manufacture the very attribute the fairness claim is about.\n")

    print("\n" + "-" * 92)
    print("  The bound in")
    print("  Proposition 1 is MARGINAL, so it does not constrain any of these gaps.")
    print("-" * 92 + "\n")

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/e9_fairness.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/e9_fairness.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
