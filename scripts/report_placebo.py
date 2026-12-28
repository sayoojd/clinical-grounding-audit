from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.paired import compare
from cgr.util.provenance import find_runs, load_run

MODEL = "Qwen/Qwen3-8B"
DATASETS = ("edaic_all", "c_ssrs", "dep_severity", "sdcnl")


def _pool(model: str = MODEL, big_n_only: bool = False):
    from cgr.eval.analyze import effective_correct, load_all, pooled_records
    views = [v for v in load_all("runs", model_id=model)
             if v.system == "certified_agent" and v.dataset in DATASETS
             and (not big_n_only
                  or ((v.manifest.get("config", {}) or {}).get("n_examples") or 0) >= 200)]
    return {(ds, var): [{**r, "correct": effective_correct(r)} for r in recs]
            for (ds, _s, var), recs in pooled_records(views).items()}


def _wilson(k: int, n: int):
    if n == 0:
        return None, None, None
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def _churn(can, oth):
    A = {r["example_id"]: r for r in can}
    B = {r["example_id"]: r for r in oth}
    ids = sorted(set(A) & set(B))
    both = [i for i in ids if A[i].get("prediction") is not None
            and B[i].get("prediction") is not None]
    flips = sum(1 for i in both if A[i]["prediction"] != B[i]["prediction"])
    tr = sum(1 for i in ids if A[i].get("trace_hash") != B[i].get("trace_hash"))
    p, lo, hi = _wilson(flips, len(both))
    return {"n_paired": len(both), "flips": flips, "flip_rate": p,
            "flip_ci": [lo, hi],
            "traces_changed": (tr / len(ids)) if ids else None}


def _block_stats():
    from cgr.agent.certified import AgentConfig, CertifiedAgent
    from cgr.backbone.graph import load_backbone
    from cgr.eval.runner import build_backbone_variant

    class _S:
        labels = ["none", "low", "moderate", "high"]

    K = load_backbone()
    cfg = AgentConfig(task="risk", labels=list(_S.labels), task_description="t")
    ctx = ("feeling hopeless and exhausted, cannot sleep, thoughts of death, "
           "made a plan, lost interest in everything")
    base = set(CertifiedAgent(K, _S(), cfg)._edge_block(ctx).splitlines())
    out = {}
    for var in ("placebo", "shuffled_all"):
        V = build_backbone_variant(K, var, 0)
        lines = set(CertifiedAgent(V, _S(), cfg)._edge_block(ctx).splitlines())
        out[var] = {
            "lines": len(lines),
            "lines_shared_with_canonical": len(base & lines),
            "share_identical": (len(base & lines) / len(base)) if base else None,
        }
    out["canonical_lines"] = len(base)
    return out


def main() -> int:
    pool = _pool()
    print("\n" + "=" * 92)
    print("PLACEBO CONTROL — content-specific churn, or generic prompt "
          "brittleness?  (certified agent, powered pools)")
    print("=" * 92)

    out: dict = {"block_edit_magnitude": _block_stats()}
    b = out["block_edit_magnitude"]
    print(f"\nknowledge-block edit magnitude (identical lines vs canonical):")
    for var in ("placebo", "shuffled_all"):
        print(f"  {var:13s} lines={b[var]['lines']:3d} "
              f"shared={b[var]['share_identical']:.0%}  "
              f"({'graph UNCHANGED' if var == 'placebo' else 'graph destroyed'})")

    for ds in DATASETS:
        can = pool.get((ds, "canonical"))
        if not can:
            continue
        print(f"\n--- {ds} ---")
        print(f"  {'arm':13s} {'n':>4s} {'pred churn [95% CI]':>24s} "
              f"{'traces':>7s} {'dAcc [95% CI]':>22s}")
        for var in ("placebo", "shuffled_all"):
            oth = pool.get((ds, var))
            if not oth:
                print(f"  {var:13s}    (no runs yet)")
                continue
            ch = _churn(can, oth)
            cd = compare(can, oth, dataset=ds, system="certified_agent",
                         variant=var)
            acc = (f"{cd.delta:+.3f} [{cd.ci_low:+.3f},{cd.ci_high:+.3f}]"
                   if cd else "—")
            print(f"  {var:13s} {ch['n_paired']:4d} "
                  f"{ch['flip_rate']:.3f} [{ch['flip_ci'][0]:.3f},"
                  f"{ch['flip_ci'][1]:.3f}]      {ch['traces_changed']:.2f} "
                  f"  {acc:>22s}")
            out.setdefault(ds, {})[var] = {**ch,
                                           "paired_dacc": cd.to_dict() if cd else None}

    print("\n" + "-" * 92)
    verdicts = {}
    for ds in DATASETS:
        d = out.get(ds, {})
        pl, sh = d.get("placebo"), d.get("shuffled_all")
        if not (pl and sh and pl["flip_rate"] is not None):
            verdicts[ds] = "incomplete"
            continue
        sep = pl["flip_ci"][1] < sh["flip_ci"][0]
        excess = sh["flip_rate"] - pl["flip_rate"]
        if sep:
            v = (f"CONTENT-SPECIFIC: placebo churn {pl['flip_rate']:.0%} "
                 f"[{pl['flip_ci'][0]:.0%},{pl['flip_ci'][1]:.0%}] vs shuffled_all "
                 f"{sh['flip_rate']:.0%} — non-overlapping CIs; excess "
                 f"{excess:+.0%} is attributable to edge CONTENT.")
        else:
            v = (f"NOT SEPARATED: placebo churn {pl['flip_rate']:.0%} overlaps "
                 f"shuffled_all {sh['flip_rate']:.0%}. The randomiser claim must "
                 f"be re-scoped to generic prompt-perturbation sensitivity.")
        verdicts[ds] = v
        print(f"  {ds:10s} {v}")
    out["verdicts"] = verdicts
    print("-" * 92 + "\n")

    phi = {}
    pool2: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rd in find_runs(root="runs"):
        try:
            m, recs = load_run(rd)
        except Exception:
            continue
        c = m.get("config", {}) or {}
        if (m.get("status") == "ok" and c.get("model_id") == "microsoft/phi-4"
                and c.get("system") == "certified_agent"
                and c.get("n_examples") == 56 and c.get("seed") == 0):
            pool2[(c.get("dataset"), c.get("backbone_variant", "canonical"))
                  ].extend(recs)
    print("cross-family (phi-4, n=56): placebo vs shuffled_all churn")
    for ds in ("edaic", "c_ssrs"):
        can = pool2.get((ds, "canonical"))
        if not can:
            continue
        for var in ("placebo", "shuffled_all"):
            oth = pool2.get((ds, var))
            if not oth:
                continue
            ch = _churn(can, oth)
            phi.setdefault(ds, {})[var] = ch
            print(f"  {ds:8s} {var:13s} n={ch['n_paired']:3d} "
                  f"flips={ch['flip_rate']:.0%} "
                  f"[{ch['flip_ci'][0]:.0%},{ch['flip_ci'][1]:.0%}]")
    out["phi4_n56"] = phi

    pp = _pool(model="microsoft/phi-4", big_n_only=True)
    if pp:
        print("phi-4 POWERED placebo (edaic_all 275 / c_ssrs 500):")
        for ds in ("edaic_all", "c_ssrs"):
            can = pp.get((ds, "canonical"))
            if not can:
                continue
            for var in ("placebo", "shuffled_all"):
                oth = pp.get((ds, var))
                if not oth:
                    continue
                ch = _churn(can, oth)
                cd = compare(can, oth, dataset=ds, system="certified_agent",
                             variant=var)
                out.setdefault("phi4_powered", {}).setdefault(ds, {})[var] = {
                    **ch, "paired_dacc": cd.to_dict() if cd else None}
                print(f"  {ds:10s} {var:13s} n={ch['n_paired']:3d} "
                      f"flips={ch['flip_rate']:.0%} "
                      f"[{ch['flip_ci'][0]:.0%},{ch['flip_ci'][1]:.0%}]")

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/placebo_verdict.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote paper/tables/placebo_verdict.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
