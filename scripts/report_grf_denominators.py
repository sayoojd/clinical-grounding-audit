"""GRF under alternative denominators (exploratory robustness check)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import load_all, pooled_records, restrict_to_eval_set
from cgr.faithful.metrics import KNOWLEDGE_OPS

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "tables", "grf_denominators.json")
SYSTEMS = ("cot", "kg_rag", "medreason", "ontology_graphrag", "certified_agent")


def main() -> int:
    kops = {o.value for o in KNOWLEDGE_OPS}
    pool = pooled_records(load_all("runs"))
    out = {"what": __doc__.strip().splitlines()[0],
           "status": "exploratory; outside the pre-specified confirmatory family",
           "cells": {}}
    for ds in ("edaic", "c_ssrs"):
        for sysn in SYSTEMS:
            recs = restrict_to_eval_set(ds, pool.get((ds, sysn, "canonical")) or [])
            g, ne, nec, cs = [], [], [], []
            for r in recs:
                st = r.get("trace") or []
                if r.get("inert") or not st or any(s.get("c_hat") is None for s in st):
                    continue
                if not any(s.get("op") in kops for s in st):
                    continue
                load = lambda keep: sum(float(s["c_hat"]) for s in st if keep(s))
                tot = load(lambda s: True)
                t_ne = load(lambda s: s.get("op") != "ASSERT_EVIDENCE")
                t_nec = load(lambda s: s.get("op") not in ("ASSERT_EVIDENCE", "CONCLUDE"))
                gk = load(lambda s: s.get("op") in kops and s.get("g") == 1)
                if tot > 0:
                    g.append(gk / tot)
                    cs.append(load(lambda s: s.get("op") == "CONCLUDE") / tot)
                if t_ne > 0:
                    ne.append(gk / t_ne)
                if t_nec > 0:
                    nec.append(gk / t_nec)
            out["cells"][f"{ds}/{sysn}"] = {
                "n": len(g), "grf": float(np.mean(g)), "grf_no_evidence": float(np.mean(ne)),
                "grf_no_evidence_no_conclude": float(np.mean(nec)),
                "conclude_share": float(np.mean(cs))}
            c = out["cells"][f"{ds}/{sysn}"]
            print(f"  {ds:7s} {sysn:18s} n={c['n']:3d}  GRF {c['grf']:.3f}  no-ev {c['grf_no_evidence']:.3f}  "
                  f"no-ev-no-concl {c['grf_no_evidence_no_conclude']:.3f}  conclude share {c['conclude_share']:.3f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.relpath(OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
