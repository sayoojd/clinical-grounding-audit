from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cgr.util.provenance import find_runs, load_run

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src"))
from cgr.eval.analyze import eval_set_majority
MAJ = {"edaic": eval_set_majority("edaic"), "c_ssrs": eval_set_majority("c_ssrs")}


def main() -> int:
    accs = defaultdict(list)
    for rd in find_runs(root="runs"):
        try:
            m, recs = load_run(rd)
        except Exception:
            continue
        c = m.get("config", {}) or {}
        if m.get("status") == "ok" and c.get("system") == "psat_style":
            ok = [r["correct"] for r in recs if r.get("correct") is not None]
            if ok:
                accs[c["dataset"]].append(float(np.mean(ok)))
    out = {}
    print("\nPSAT-style trained baseline (roberta-base + backbone cross-attn):")
    for ds, a in sorted(accs.items()):
        m, s = float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        out[ds] = {"seeds": len(a), "accuracy_mean": m, "accuracy_std": s,
                   "per_seed": a, "test_majority": MAJ.get(ds)}
        print(f"  {ds:8s} acc={m:.3f} ±{s:.3f} over {len(a)} seed(s) "
              f"(test majority {MAJ.get(ds)})")
    os.makedirs("paper/tables", exist_ok=True)
    json.dump(out, open("paper/tables/psat_style.json", "w"), indent=1)
    print("wrote paper/tables/psat_style.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
