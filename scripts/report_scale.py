from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import load_all
from cgr.eval.paired import _boot_ci

SCALE_ORDER = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B",
               "Qwen/Qwen3-8B"]
SYSTEMS = ("certified_agent", "medreason")


def _f(v, n=3):
    return "  — " if v is None or (isinstance(v, float) and v != v) else f"{v:.{n}f}"


def main() -> int:
    views = load_all("runs", model_id=None)
    pool: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for v in views:
        cfg = v.manifest.get("config", {}) or {}
        model = cfg.get("model_id")
        if (model in SCALE_ORDER and v.system in SYSTEMS
                and v.variant == "canonical"
                and cfg.get("n_examples") == 56):
            pool[(model, v.dataset, v.system)].extend(v.records)

    print("\n" + "=" * 96)
    print("SCALE–FAITHFULNESS CURVE  (same systems, corpora, n=56; only the "
          "checkpoint varies)")
    print("=" * 96)

    out: dict = {}
    for ds in ("edaic", "c_ssrs"):
        for s in SYSTEMS:
            have = [m for m in SCALE_ORDER if (m, ds, s) in pool]
            if len(have) < 2:
                continue
            print(f"\n--- {ds} / {s} ---")
            print(f"  {'model':18s} {'n':>4s} {'acc':>7s} {'GRF':>7s} "
                  f"{'95% CI':>18s} {'entail':>7s} {'gap':>7s}")
            for m in have:
                recs = pool[(m, ds, s)]
                acc = np.array([float(r["correct"]) for r in recs
                                if r.get("correct") is not None])
                grf = np.array([float(r["grf"]) for r in recs
                                if r.get("grf") is not None])
                ent = np.array([float(r["entailment_rate"]) for r in recs
                                if r.get("entailment_rate") is not None])
                g_m, g_lo, g_hi = _boot_ci(grf) if grf.size else (None, None, None)
                a_m = float(acc.mean()) if acc.size else None
                e_m = float(ent.mean()) if ent.size else None
                gap = (e_m - g_m) if (e_m is not None and g_m is not None) else None
                print(f"  {m.split('/')[-1]:18s} {len(recs):4d} {_f(a_m):>7s} "
                      f"{_f(g_m):>7s}   [{_f(g_lo)},{_f(g_hi)}] {_f(e_m):>7s} "
                      f"{_f(gap):>7s}")
                out.setdefault(f"{ds}/{s}", {})[m] = {
                    "n": len(recs), "accuracy": a_m, "GRF": g_m,
                    "grf_ci": [g_lo, g_hi], "entailment": e_m,
                    "ent_minus_grf_gap": gap}

    print("\n" + "-" * 96)
    if not out:
        print("  fewer than two scale points on disk — nothing to conclude yet")
    else:
        print("  Read the GRF column downward: Lanham et al. predict it FALLS as "
              "the checkpoint grows")
        print("  while `entail` holds, i.e. the entailment minus GRF gap widens with scale.")
    print("-" * 96 + "\n")

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/scale_faithfulness.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/scale_faithfulness.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
