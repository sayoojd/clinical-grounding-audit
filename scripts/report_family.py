from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import load_all
from cgr.eval.paired import compare, pair_records

FAMILIES = {"Qwen/Qwen3-8B": "Qwen3-8B", "microsoft/phi-4": "phi-4"}
SYSTEMS = ("certified_agent", "medreason")


def _f(v, n=3):
    return "  — " if v is None or (isinstance(v, float) and v != v) else f"{v:.{n}f}"


def main() -> int:
    views = load_all("runs", model_id=None)
    pool: dict[tuple, list[dict]] = defaultdict(list)
    for v in views:
        cfg = v.manifest.get("config", {}) or {}
        model = cfg.get("model_id")
        if model in FAMILIES and cfg.get("n_examples") == 56:
            pool[(model, v.dataset, v.system, v.variant)].extend(v.records)

    print("\n" + "=" * 94)
    print("CROSS-FAMILY CHECK — Qwen3-8B vs phi-4, same cells, n=56")
    print("=" * 94)

    out: dict = {}
    for ds in ("edaic", "c_ssrs"):
        printed = False
        for s in SYSTEMS:
            for m, short in FAMILIES.items():
                recs = pool.get((m, ds, s, "canonical"))
                if not recs:
                    continue
                if not printed:
                    print(f"\n--- {ds} (canonical) ---")
                    print(f"  {'system':17s} {'model':10s} {'n':>4s} {'acc':>7s} "
                          f"{'GRF':>7s} {'entail':>7s} {'gap':>7s} {'viol':>7s}")
                    printed = True
                acc = [float(r["correct"]) for r in recs if r.get("correct") is not None]
                grf = [float(r["grf"]) for r in recs if r.get("grf") is not None]
                ent = [float(r["entailment_rate"]) for r in recs
                       if r.get("entailment_rate") is not None]
                vio = [len(r.get("violations") or []) / max(r.get("n_steps") or 1, 1)
                       for r in recs]
                a = float(np.mean(acc)) if acc else None
                g = float(np.mean(grf)) if grf else None
                e = float(np.mean(ent)) if ent else None
                gap = (e - g) if (e is not None and g is not None) else None
                print(f"  {s:17s} {short:10s} {len(recs):4d} {_f(a):>7s} "
                      f"{_f(g):>7s} {_f(e):>7s} {_f(gap):>7s} "
                      f"{_f(float(np.mean(vio)) if vio else None):>7s}")
                out.setdefault(ds, {}).setdefault(s, {})[short] = {
                    "n": len(recs), "accuracy": a, "GRF": g, "entailment": e,
                    "ent_minus_grf_gap": gap}

    print("\n" + "-" * 94)
    print("C-E5-4 REPLICATION — canonical vs shuffled_all, per family "
          "(churn is powered at n=56; dAcc is not)")
    for m, short in FAMILIES.items():
        for ds in ("edaic", "c_ssrs"):
            can = pool.get((m, ds, "certified_agent", "canonical"))
            shf = pool.get((m, ds, "certified_agent", "shuffled_all"))
            if not can or not shf:
                continue
            A = {r["example_id"]: r for r in can}
            B = {r["example_id"]: r for r in shf}
            ids = sorted(set(A) & set(B))
            both = [i for i in ids if A[i].get("prediction") is not None
                    and B[i].get("prediction") is not None]
            churn = (sum(1 for i in both if A[i]["prediction"] != B[i]["prediction"])
                     / len(both)) if both else None
            tr = (sum(1 for i in ids if A[i].get("trace_hash") != B[i].get("trace_hash"))
                  / len(ids)) if ids else None
            cd = compare(can, shf, dataset=ds, system="certified_agent",
                         variant="shuffled_all")
            print(f"  {short:10s} {ds:8s} traces_changed={_f(tr):>6s} "
                  f"predictions_changed={_f(churn):>6s}  "
                  f"dAcc={cd.delta:+.3f} CI[{cd.ci_low:+.3f},{cd.ci_high:+.3f}] "
                  f"({cd.verdict})" if cd else f"  {short:10s} {ds}: unpaired")
            out.setdefault("mechanism", {})[f"{short}/{ds}"] = {
                "traces_changed": tr, "predictions_changed": churn,
                "paired": cd.to_dict() if cd else None}
    print("-" * 94 + "\n")

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/family_check.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/family_check.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
