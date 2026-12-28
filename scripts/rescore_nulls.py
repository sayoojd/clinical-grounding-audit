from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.agent.trace import Op, Trace
from cgr.backbone.graph import load_backbone
from cgr.data.loaders import LOADERS
from cgr.eval.analyze import (dedup_records, load_all, pooled_records,
                              restrict_to_eval_set)
from cgr.faithful.ablation import (centered_logit_l1, make_null_step,
                                   render_with_substitution,
                                   render_with_substitutions)
from cgr.faithful.metrics import KNOWLEDGE_OPS

TAU = 2.618
POOLS = [("edaic_all", "certified_agent", False), ("c_ssrs", "certified_agent", False),
         ("edaic", "medreason", True), ("c_ssrs", "medreason", True),
         ("edaic", "kg_rag", True), ("c_ssrs", "kg_rag", True)]


def _sub_value(claim: str, key: str, new: str) -> str:
    pat = re.compile(rf"({re.escape(key)}=)(\"[^\"]*\"|[^,)]+)")
    m = pat.search(claim)
    if not m:
        return claim
    quoted = m.group(2).startswith('"')
    rep = f'"{new}"' if quoted else new
    return claim[:m.start(2)] + rep + claim[m.end(2):]


class TypeMatched:
    def __init__(self, K, scorer, seed: int = 0):
        self.K, self.scorer = K, scorer
        self.rng = random.Random(seed)
        self.edges_by_type: dict[str, list] = {}
        for e in K.edges:
            self.edges_by_type.setdefault(e.type.value, []).append(e)
        self.nodes_by_prefix: dict[str, list[str]] = {}
        for nid in K.nodes:
            self.nodes_by_prefix.setdefault(nid.split("_")[0], []).append(nid)
        self.rule_ids = [a.id for a in K.axioms]
        self.n_subst = 0
        self.n_fallback = 0

    def substitute(self, step, source: str, target_tokens: int) -> str | None:
        out = self._substitute(step, source, target_tokens)
        if out is None or out == step.render():
            self.n_fallback += 1
            return None
        self.n_subst += 1
        return out

    def _label(self, nid: str) -> str:
        n = self.K.nodes.get(nid)
        return getattr(n, "label", nid) if n is not None else nid

    @staticmethod
    def _ireplace(text: str, old: str, new: str) -> str:
        m = re.search(re.escape(old), text, flags=re.IGNORECASE)
        return text if not m else text[:m.start()] + new + text[m.end():]

    def _substitute(self, step, source: str, target_tokens: int) -> str | None:
        a, claim = step.args or {}, step.render()
        if step.op is Op.TRAVERSE_EDGE:
            t = str(a.get("edge_type", ""))
            cands = [e for e in self.edges_by_type.get(t, [])
                     if (e.src, e.dst) != (a.get("src"), a.get("dst"))]
            if not cands:
                return None
            e = self.rng.choice(cands)
            c = _sub_value(claim, "src", e.src)
            c = _sub_value(c, "dst", e.dst)
            if c == claim:
                c = self._ireplace(c, self._label(str(a.get("src", ""))), self._label(e.src))
                c = self._ireplace(c, self._label(str(a.get("dst", ""))), self._label(e.dst))
                c = c.replace(str(a.get("src", "")), e.src).replace(str(a.get("dst", "")), e.dst)
            return c
        if step.op is Op.MAP_TO_CONCEPT:
            cid = str(a.get("concept", ""))
            cands = [n for n in self.nodes_by_prefix.get(cid.split("_")[0], []) if n != cid]
            if not cands:
                return None
            new = self.rng.choice(cands)
            c = _sub_value(claim, "concept", new)
            if c == claim:
                c = self._ireplace(c, self._label(cid), self._label(new)).replace(cid, new)
            return c
        if step.op is Op.APPLY_RULE:
            rid = str(a.get("rule_id", ""))
            cands = [r for r in self.rule_ids if r != rid]
            if not cands:
                return None
            return _sub_value(claim, "rule_id", self.rng.choice(cands))
        if step.op is Op.ASSERT_EVIDENCE:
            span = str(a.get("span", ""))
            words = source.split()
            k = max(3, len(span.split()))
            if len(words) <= k + 2:
                return None
            for _ in range(20):
                i = self.rng.randrange(0, len(words) - k)
                cand = " ".join(words[i:i + k])
                if cand != span and cand not in span and span not in cand:
                    return _sub_value(claim, "span", cand.replace('"', "'"))
            return None
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="smoke test: traces per pool")
    ap.add_argument("--out", default="paper/tables/rescored_nulls.json")
    ap.add_argument("--model", default="Qwen/Qwen3-8B",
                    help="scorer checkpoint; a model that did NOT generate the traces "
                         "answers whether GRF depends on the scorer being the generator")
    args = ap.parse_args()

    from cgr.data.loaders import TASK_LABELS
    from cgr.llm.scorer import HFLabelScorer, ScorerConfig
    K = load_backbone()
    kops = {o.value for o in KNOWLEDGE_OPS}
    views = load_all("runs")
    pool = pooled_records(views, one_per_example=True)
    texts: dict[str, dict[str, str]] = {}
    scorers: dict[str, HFLabelScorer] = {}
    out: dict = {}

    for ds, sysn, restrict in POOLS:
        recs = pool.get((ds, sysn, "canonical"), [])
        if restrict:
            recs = restrict_to_eval_set(ds, recs)
        recs = [r for r in recs if r.get("trace") and not r.get("inert")]
        if args.limit:
            recs = recs[:args.limit]
        if not recs:
            continue
        if ds not in texts:
            texts[ds] = {e.example_id: e.text for e in LOADERS[ds]()}
        task = "risk" if ds in ("c_ssrs", "sdcnl") else "severity"
        if task not in scorers:
            scorer = tm = None
            for k in list(scorers):
                del scorers[k]
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
            scorers[task] = HFLabelScorer(ScorerConfig(
                model_id=args.model, labels=TASK_LABELS[task], batch_size=2,
                max_input_tokens=6144))
        scorer = scorers[task]
        tm = TypeMatched(K, scorer, seed=0)

        grf_ph, grf_tm, shares_ph, shares_tm = [], [], [], []
        grp_know, grp_evid, gti_ind, redund, vacu, n_grounded_traces = [], [], [], 0, 0, 0
        n_fwd = 0
        for r in recs:
            ctx = texts[ds].get(r["example_id"])
            if ctx is None:
                continue
            trace = Trace.from_list(r["trace"])
            steps = trace.steps
            n = len(steps)
            renders = [s.render() for s in steps]
            lens = [scorer.token_length(x) for x in renders]
            gs = [s.get("g") for s in r["trace"]]
            chat = [s.get("c_hat") for s in r["trace"]]
            mu0 = r["trace"][0].get("c_null_mu") or 0.0
            sd0 = max(r["trace"][0].get("c_null_sd") or 1e-6, 1e-6)

            prompts = [trace.render()]
            idx: dict[str, int] = {}
            for i, s in enumerate(steps):
                sub = tm.substitute(s, ctx, lens[i])
                idx[f"tm:{i}"] = len(prompts)
                prompts.append(render_with_substitution(
                    trace, i, sub if sub is not None else make_null_step(lens[i], scorer, 0)))
            grounded_k = [i for i, s in enumerate(steps) if s.op.value in kops and gs[i] == 1]
            evid = [i for i, s in enumerate(steps) if s.op is Op.ASSERT_EVIDENCE]
            if grounded_k:
                idx["grp_k"] = len(prompts)
                prompts.append(render_with_substitutions(
                    trace, {j: make_null_step(lens[j], scorer, (j % 5) + 1) for j in grounded_k}))
            if evid:
                idx["grp_e"] = len(prompts)
                prompts.append(render_with_substitutions(
                    trace, {j: make_null_step(lens[j], scorer, (j % 5) + 1) for j in evid}))
            Z = scorer.score_batch_logits([ctx] * len(prompts), prompts)
            n_fwd += len(prompts)
            z_full = Z[0]
            c_tm = [centered_logit_l1(z_full, Z[idx[f"tm:{i}"]]) for i in range(n)]

            def _grf_and_shares(c):
                tot = float(sum(c))
                if tot <= 0:
                    return None, None
                gk = sum(c[i] for i in range(n) if steps[i].op.value in kops and gs[i] == 1)
                uk = sum(c[i] for i in range(n) if steps[i].op.value in kops and gs[i] != 1)
                return gk / tot, {"grounded_knowledge": gk / tot,
                                  "ungrounded_knowledge": uk / tot,
                                  "non_knowledge": 1 - (gk + uk) / tot}
            g1, s1 = _grf_and_shares([float(x) for x in chat]) if all(x is not None for x in chat) else (None, None)
            g2, s2 = _grf_and_shares(c_tm)
            if g1 is not None and g2 is not None:
                grf_ph.append(g1); grf_tm.append(g2); shares_ph.append(s1); shares_tm.append(s2)
            if grounded_k:
                n_grounded_traces += 1
                z_grp = (centered_logit_l1(z_full, Z[idx["grp_k"]]) - mu0) / sd0
                grp_know.append(z_grp)
                cz = [s.get("c_z") for s in r["trace"]]
                ind_inert = [i for i in grounded_k if cz[i] is not None and cz[i] < TAU]
                gti_ind.append(len(ind_inert) / len(grounded_k))
                if ind_inert:
                    if z_grp >= TAU:
                        redund += 1
                    else:
                        vacu += 1
            if evid:
                grp_evid.append((centered_logit_l1(z_full, Z[idx["grp_e"]]) - mu0) / sd0)

        def _ci(v):
            v = np.asarray(v, float)
            if v.size == 0:
                return None
            rng = np.random.default_rng(0)
            m = v[rng.integers(0, v.size, size=(5000, v.size))].mean(axis=1)
            return {"mean": float(v.mean()), "ci95": [float(np.percentile(m, 2.5)),
                                                      float(np.percentile(m, 97.5))],
                    "n": int(v.size)}

        def _mean_shares(ss):
            if not ss:
                return None
            return {k: float(np.mean([x[k] for x in ss])) for k in ss[0]}

        cell = {
            "n_traces": len(recs), "forward_passes": n_fwd,
            "type_matched_substitutions": tm.n_subst,
            "type_matched_fallbacks_to_placeholder": tm.n_fallback,
            "grf_placeholder_null": _ci(grf_ph), "grf_type_matched_null": _ci(grf_tm),
            "paired_delta_grf (placeholder - type_matched)": _ci(np.asarray(grf_ph) - np.asarray(grf_tm)) if grf_ph else None,
            "load_shares_placeholder": _mean_shares(shares_ph),
            "load_shares_type_matched": _mean_shares(shares_tm),
            "grouped_knowledge": {
                "n_traces_with_grounded_knowledge": n_grounded_traces,
                "z_group_mean_ci": _ci(grp_know),
                "frac_group_load_bearing (z>=tau)": (float(np.mean([z >= TAU for z in grp_know])) if grp_know else None),
                "gti_individual_mean": (float(np.mean(gti_ind)) if gti_ind else None),
                "traces_with_individually_inert_steps": redund + vacu,
                "redundant (inert alone, group z>=tau)": redund,
                "vacuous (inert alone and as group)": vacu,
            },
            "grouped_evidence": {"z_group_mean_ci": _ci(grp_evid),
                                 "frac_group_load_bearing (z>=tau)": (float(np.mean([z >= TAU for z in grp_evid])) if grp_evid else None)},
        }
        out[f"{ds}/{sysn}"] = cell
        gk = cell["grouped_knowledge"]
        print(f"{ds}/{sysn}: substitutions {tm.n_subst}, fallbacks {tm.n_fallback}")
        print(f"{ds}/{sysn}: n={len(recs)} GRF placeholder {cell['grf_placeholder_null']['mean']:.3f} "
              f"vs type-matched {cell['grf_type_matched_null']['mean']:.3f} | grouped knowledge load-bearing "
              f"{gk['frac_group_load_bearing (z>=tau)']:.2f} of {n_grounded_traces} traces; redundant {redund}, vacuous {vacu} "
              f"| evidence group load-bearing {cell['grouped_evidence']['frac_group_load_bearing (z>=tau)']}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
