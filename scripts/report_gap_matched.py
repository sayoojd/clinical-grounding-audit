from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import load_all

KNOWLEDGE_OPS = {"MAP_TO_CONCEPT", "TRAVERSE_EDGE", "APPLY_RULE"}
SYSTEMS = ["cot", "kg_rag", "medreason", "ontology_graphrag", "certified_agent"]
REPORT_ORDER = ["cot", "kg_rag", "medreason", "ontology_graphrag", "mentallama",
                "certified_agent"]


def per_trace(steps):
    tot = kload = gkload = 0.0
    n_k = n_g = 0
    for s in steps:
        c = float(s.get("c_hat") or 0.0)
        tot += c
        if s.get("op") in KNOWLEDGE_OPS:
            n_k += 1
            kload += c
            if s.get("g") == 1:
                n_g += 1
                gkload += c
    ent = (n_g / n_k) if n_k else None
    grf = (gkload / tot) if tot > 0 else None
    grf_k = (gkload / kload) if kload > 0 else None
    shares = None
    if tot > 0:
        shares = (gkload / tot, (kload - gkload) / tot, 1.0 - kload / tot)
    return ent, grf, grf_k, shares


def _boot(vals, n=10000, seed=0):
    import numpy as _np
    v = _np.asarray([x for x in vals if x is not None], float)
    if v.size == 0:
        return None, None, None
    rng = _np.random.default_rng(seed)
    m = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(v.mean()), float(_np.percentile(m, 2.5)), float(_np.percentile(m, 97.5))


def main() -> int:
    from cgr.eval.analyze import pooled_records, restrict_to_eval_set
    views = [v for v in load_all("runs")
             if v.system in SYSTEMS and v.variant == "canonical"
             and v.dataset in ("edaic", "c_ssrs")]
    pool: dict[tuple[str, str], list] = defaultdict(list)
    for (ds, sysn, _var), recs in pooled_records(views).items():
        pool[(ds, sysn)] = restrict_to_eval_set(ds, recs)
    mviews = [v for v in load_all("runs", model_id=None)
              if (v.manifest.get("config", {}) or {}).get("model_id") == "klyang/MentaLLaMA-chat-7B"
              and v.system == "zeroshot" and v.variant == "canonical"
              and v.dataset in ("edaic", "c_ssrs")]
    for (ds, _s, _var), recs in pooled_records(mviews).items():
        pool[(ds, "mentallama")] = restrict_to_eval_set(ds, recs)

    print("\n" + "=" * 88)
    print("ENTAILMENT MINUS GRF GAP UNDER MATCHED DENOMINATORS")
    print("gap = Ent − GRF (published, mixed) | gap_k = Ent − GRF_k (matched)")
    print("=" * 88)

    out: dict = {}
    for ds in ("edaic", "c_ssrs"):
        print(f"\n--- {ds} ---")
        print(f"  {'system':16s} {'n':>4s} {'Ent':>6s} {'GRF':>6s} {'GRF_k':>6s} "
              f"{'gap':>7s} {'gap_k':>7s}")
        rows = {}
        for s in REPORT_ORDER:
            recs = pool.get((ds, s), [])
            ents, gaps, gaps_k, grfks, sh = [], [], [], [], []
            for r in recs:
                steps = r.get("trace")
                if not isinstance(steps, list) or not steps:
                    continue
                ent, grf, grf_k, shares = per_trace(steps)
                if ent is None:
                    continue
                ents.append(ent)
                if grf is not None:
                    gaps.append(ent - grf)
                if grf_k is not None:
                    gaps_k.append(ent - grf_k)
                    grfks.append(grf_k)
                if shares is not None:
                    sh.append(shares)
            if not ents:
                continue
            gk_m, gk_lo, gk_hi = _boot(grfks)
            row = {"n": len(ents), "ent": float(np.mean(ents)),
                   "gap": float(np.mean(gaps)) if gaps else None,
                   "gap_k": float(np.mean(gaps_k)) if gaps_k else None,
                   "grf_k_ci": [gk_lo, gk_hi],
                   "load_shares": {
                       "grounded_knowledge": float(np.mean([x[0] for x in sh])),
                       "ungrounded_knowledge": float(np.mean([x[1] for x in sh])),
                       "non_knowledge": float(np.mean([x[2] for x in sh])),
                   } if sh else None}
            row["grf"] = row["ent"] - row["gap"] if row["gap"] is not None else None
            row["grf_k"] = gk_m
            rows[s] = row
            print(f"  {s:16s} {row['n']:4d} {row['ent']:6.3f} "
                  f"{row['grf']:6.3f} {row['grf_k']:6.3f} "
                  f"{row['gap']:7.3f} {row['gap_k']:7.3f}")
        by_gap = sorted((s for s in rows if rows[s]["gap"] is not None),
                        key=lambda s: -rows[s]["gap"])
        by_gap_k = sorted((s for s in rows if rows[s]["gap_k"] is not None),
                          key=lambda s: -rows[s]["gap_k"])
        same = by_gap == by_gap_k
        print(f"  ordering by gap   : {' > '.join(by_gap)}")
        print(f"  ordering by gap_k : {' > '.join(by_gap_k)}"
              f"   -> {'PRESERVED' if same else 'CHANGES'}")
        out[ds] = {"systems": rows, "order_gap": by_gap,
                   "order_gap_k": by_gap_k, "ordering_preserved": same}

    print("\n" + "-" * 88)
    all_pos = all(r["gap_k"] is not None and r["gap_k"] > 0
                  for d in out.values() for r in d["systems"].values())
    print(f"  gap_k > 0 in every cell: {all_pos}" if all_pos else
          "  WARNING: some gap_k <= 0 under the matched denominator")
    print("-" * 88 + "\n")
    out["all_gap_k_positive"] = bool(all_pos)

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/gap_matched.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/gap_matched.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
