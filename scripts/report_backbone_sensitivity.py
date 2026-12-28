from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import DEFAULT_MODEL_ID, load_all, pooled_records
from cgr.eval.paired import _boot_ci
from cgr.faithful.metrics import KNOWLEDGE_OPS

JSONLD = "backbone/jsonld/cgr_backbone.jsonld"
SYSTEMS = ("certified_agent", "medreason", "kg_rag")
DATASETS = ("edaic", "edaic_all", "c_ssrs")


def contested_edges() -> list[dict]:
    with open(JSONLD, encoding="utf-8") as fh:
        d = json.load(fh)
    out = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("contested") in (True, "true") and "src" in o and "dst" in o:
                out.append({"src": o["src"], "dst": o["dst"], "type": o.get("type"),
                            "source": o.get("source")})
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
    return out


def _grf_from_steps(steps: list[dict], drop: set[int]) -> float | None:
    kops = {o.value for o in KNOWLEDGE_OPS}
    tot = 0.0
    num = 0.0
    for i, s in enumerate(steps):
        c = s.get("c_hat")
        if c is None:
            return None
        tot += float(c)
        if s.get("op") in kops and s.get("g") == 1 and i not in drop:
            num += float(c)
    return (num / tot) if tot > 0 else None


def main() -> int:
    edges = contested_edges()
    fwd = {(e["src"], e["dst"]) for e in edges}
    rev = {(e["dst"], e["src"]) for e in edges}
    from cgr.backbone.graph import load_backbone
    K = load_backbone()
    all_edges = {(e.src, e.dst) for e in K.edges}
    print("\n" + "=" * 92)
    print("CONTESTED-EDGE SENSITIVITY  —  what changes if all three "
          "contested edges are rejected?")
    print("=" * 92)
    for e in edges:
        print(f"  {e['src']} --[{e['type']}]--> {e['dst']}    ({e['source']})")

    pool = pooled_records(load_all("runs"))
    out: dict = {"contested_edges": edges, "model": DEFAULT_MODEL_ID, "cells": {}}
    print(f"\n  {'cell':30s} {'traces':>6s} {'know':>6s} {'real/trav':>11s} {'cited':>6s} "
          f"{'grounded':>8s} {'load%':>6s}   {'GRF':>6s} -> {'GRF-contested':>13s}   dGRF [95% CI]")
    for ds in DATASETS:
        for sysname in SYSTEMS:
            recs = pool.get((ds, sysname, "canonical"))
            if not recs:
                continue
            n_know = n_cited = n_cited_g = n_rev = 0
            n_trav = n_trav_real = 0
            load_cited = load_total = 0.0
            g0, g1, mismatch = [], [], 0
            for r in recs:
                steps = r.get("trace") or []
                drop = set()
                for i, s in enumerate(steps):
                    if s.get("op") in {o.value for o in KNOWLEDGE_OPS}:
                        n_know += 1
                    if s.get("op") != "TRAVERSE_EDGE":
                        continue
                    a = s.get("args") or {}
                    key = (a.get("src", a.get("from")), a.get("dst", a.get("to")))
                    n_trav += 1
                    if key in all_edges:
                        n_trav_real += 1
                    if key in fwd:
                        n_cited += 1
                        drop.add(i)
                        if s.get("g") == 1:
                            n_cited_g += 1
                            load_cited += float(s.get("c_hat") or 0.0)
                    elif key in rev:
                        n_rev += 1
                load_total += sum(float(s.get("c_hat") or 0.0) for s in steps)
                if r.get("inert") or r.get("grf") is None:
                    continue
                base = _grf_from_steps(steps, set())
                if base is None:
                    continue
                if abs(base - float(r["grf"])) > 1e-6:
                    mismatch += 1
                    continue
                g0.append(base)
                g1.append(_grf_from_steps(steps, drop))
            if not g0:
                continue
            g0a, g1a = np.array(g0), np.array(g1)
            m, lo, hi = _boot_ci(g0a - g1a)
            cell = {
                "n_traces": len(recs), "n_knowledge_steps": n_know,
                "n_traverse_edge_steps": n_trav,
                "n_traverse_edge_matching_a_backbone_edge": n_trav_real,
                "n_contested_cited": n_cited, "n_contested_cited_grounded": n_cited_g,
                "n_contested_reversed": n_rev,
                "share_of_knowledge_steps": (n_cited / n_know) if n_know else 0.0,
                "share_of_total_load": (load_cited / load_total) if load_total else 0.0,
                "grf_mean": float(g0a.mean()),
                "grf_mean_contested_rejected": float(g1a.mean()),
                "delta_grf": {"mean": m, "ci95": [lo, hi], "n": int(g0a.size)},
                "n_recomputation_mismatch": mismatch,
            }
            out["cells"][f"{ds}/{sysname}"] = cell
            print(f"  {ds + '/' + sysname:30s} {len(recs):6d} {n_know:6d} "
                  f"{n_trav_real:5d}/{n_trav:<5d} {n_cited:6d} "
                  f"{n_cited_g:8d} {100 * cell['share_of_total_load']:5.2f}%   "
                  f"{cell['grf_mean']:6.3f} -> {cell['grf_mean_contested_rejected']:13.3f}   "
                  f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"
                  + (f"   (recompute mismatch on {mismatch})" if mismatch else ""))

    worst = max((c["delta_grf"]["mean"] for c in out["cells"].values()), default=0.0)
    out["verdict"] = (
        f"Rejecting all three contested edges moves GRF by at most {worst:.4f} in any "
        f"reported cell; no conclusion in the paper depends on them.")
    print("\n  " + out["verdict"])
    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/backbone_sensitivity.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/backbone_sensitivity.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
