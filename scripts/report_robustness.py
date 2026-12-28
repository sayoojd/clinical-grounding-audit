from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.data.loaders import TASK_LABELS
from cgr.eval.analyze import (DEFAULT_MODEL_ID, effective_correct,
                              effective_prediction, eval_set_majority, load_all,
                              pooled_records, restrict_to_eval_set)
from cgr.eval.paired import _boot_ci, compare, pair_records

OUT = "paper/tables/robustness.json"
LABELS = {"edaic": TASK_LABELS["severity"], "edaic_all": TASK_LABELS["severity"],
          "c_ssrs": TASK_LABELS["risk"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def qwk(preds, golds, labels):
    idx = {l: i for i, l in enumerate(labels)}
    P = np.array([idx[p] for p in preds]); G = np.array([idx[g] for g in golds])
    k = len(labels)
    O = np.zeros((k, k))
    for p, g in zip(P, G):
        O[g, p] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / max(1, O.sum())
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def macro_f1(preds, golds, labels):
    f = []
    for l in labels:
        tp = sum(1 for p, g in zip(preds, golds) if p == l and g == l)
        fp = sum(1 for p, g in zip(preds, golds) if p == l and g != l)
        fn = sum(1 for p, g in zip(preds, golds) if p != l and g == l)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def ordinal_row(recs, labels):
    ans = [(effective_prediction(r), r.get("gold")) for r in recs if r.get("prediction") is not None]
    ans = [(p, g) for p, g in ans if p in labels and g in labels]
    n_all = len(recs)
    if not ans:
        return {"n": n_all, "n_answered": 0}
    P = [p for p, _ in ans]; G = [g for _, g in ans]
    idx = {l: i for i, l in enumerate(labels)}
    acc = float(np.mean([p == g for p, g in ans]))
    _, lo, hi = wilson(sum(p == g for p, g in ans), len(ans))
    return {"n": n_all, "n_answered": len(ans), "accuracy": acc, "acc_ci": [lo, hi],
            "qwk": qwk(P, G, labels),
            "mae_bands": float(np.mean([abs(idx[p] - idx[g]) for p, g in ans])),
            "macro_f1": macro_f1(P, G, labels),
            "signed_bias_bands": float(np.mean([idx[p] - idx[g] for p, g in ans])),
            "pred_distribution": {l: float(np.mean([p == l for p in P])) for l in labels},
            "gold_distribution": {l: float(np.mean([g == l for g in G])) for l in labels}}


def flip_anatomy(can, oth, labels):
    A = {r["example_id"]: r for r in can}; B = {r["example_id"]: r for r in oth}
    idx = {l: i for i, l in enumerate(labels)}
    both = [i for i in sorted(set(A) & set(B))
            if A[i].get("prediction") in idx and B[i].get("prediction") in idx]
    flips = [i for i in both if A[i]["prediction"] != B[i]["prediction"]]
    if not flips:
        return {"n_paired": len(both), "n_flips": 0}
    adj = sum(1 for i in flips if abs(idx[A[i]["prediction"]] - idx[B[i]["prediction"]]) == 1)
    toward_under = sum(1 for i in flips if idx[B[i]["prediction"]] < idx[A[i]["prediction"]])
    toward_over = len(flips) - toward_under
    err_can = [idx[A[i]["prediction"]] - idx[A[i]["gold"]] for i in flips]
    err_oth = [idx[B[i]["prediction"]] - idx[B[i]["gold"]] for i in flips]
    return {"n_paired": len(both), "n_flips": len(flips), "flip_rate": len(flips) / len(both),
            "adjacent_band_share": adj / len(flips),
            "moves_down (toward under-triage)": toward_under, "moves_up": toward_over,
            "mean_signed_error_canonical_on_flips": float(np.mean(err_can)),
            "mean_signed_error_perturbed_on_flips": float(np.mean(err_oth)),
            "under_triage_rate_canonical": float(np.mean([e < 0 for e in err_can])),
            "under_triage_rate_perturbed": float(np.mean([e < 0 for e in err_oth]))}


def itt(can, oth):
    A = {r["example_id"]: r for r in can}; B = {r["example_id"]: r for r in oth}
    ids = sorted(set(A) & set(B))
    if not ids:
        return None
    a = np.array([1.0 if effective_correct(A[i]) == 1.0 else 0.0 for i in ids])
    b = np.array([1.0 if effective_correct(B[i]) == 1.0 else 0.0 for i in ids])
    m, lo, hi = _boot_ci(a - b)
    flips = sum(1 for i in ids if A[i].get("prediction") != B[i].get("prediction"))
    return {"n": len(ids), "delta_acc_itt": m, "ci95": [lo, hi],
            "flip_rate_itt": flips / len(ids)}


def disposition(view_recs, attempted):
    recs = view_recs
    parsed = [r for r in recs if r.get("trace")]
    c1 = [r for r in parsed if not r.get("violations")]
    answered = [r for r in recs if r.get("prediction") is not None]
    return {"attempted": attempted, "records": len(recs), "parsed_trace": len(parsed),
            "c1_all_grounded": len(c1), "answered": len(answered),
            "abstained": len(recs) - len(answered)}


def main() -> int:
    views = load_all("runs")
    pool = pooled_records(views)
    out: dict = {"model": DEFAULT_MODEL_ID}
    attempted = {}
    for v in views:
        c = v.manifest.get("config", {}) or {}
        key = (v.dataset, v.system, v.variant)
        attempted[key] = max(attempted.get(key, 0), c.get("n_examples_actual") or c.get("n_examples") or 0)
    swap_chance = {}
    for v in views:
        if v.variant.startswith("evidence:"):
            swap_chance[(v.dataset, v.system)] = v.manifest.get("swap_chance_accuracy")

    print("\n== evidence-perturbation positive control & above-baseline KG system ==")
    m1 = {}
    for ds in ("edaic_all", "c_ssrs"):
        for sysn in ("certified_agent", "cot", "ontology_graphrag", "kg_rag", "medreason"):
            can = pool.get((ds, sysn, "canonical"))
            if not can:
                continue
            for var in ("evidence:swap", "shuffled_all", "placebo"):
                oth = pool.get((ds, sysn, var))
                if not oth:
                    continue
                cd = compare(can, oth, dataset=ds, system=sysn, variant=var)
                fa = flip_anatomy(can, oth, LABELS[ds])
                golds = Counter(r.get("gold") for r in can)
                row = {"paired": cd.to_dict() if cd else None, "flips": fa,
                       "itt": itt(can, oth),
                       "modal_share_canonical": max(golds.values()) / max(1, len(can)),
                       "acc_canonical": ordinal_row(can, LABELS[ds]).get("accuracy"),
                       "acc_variant": ordinal_row(oth, LABELS[ds]).get("accuracy"),
                       "swap_chance_accuracy": swap_chance.get((ds, sysn)) if var.startswith("evidence") else None,
                       "disposition_canonical": disposition(can, attempted.get((ds, sysn, "canonical"), 0)),
                       "disposition_variant": disposition(oth, attempted.get((ds, sysn, var), 0))}
                m1[f"{ds}/{sysn}/{var}"] = row
                if cd:
                    print(f"  {ds:10s} {sysn:18s} {var:14s} n={cd.n_paired:3d} dAcc={cd.delta:+.3f} "
                          f"[{cd.ci_low:+.3f},{cd.ci_high:+.3f}] p={cd.p_value:.3f} "
                          f"acc {row['acc_canonical']:.3f}->{row['acc_variant']:.3f}"
                          + (f" chance={row['swap_chance_accuracy']:.3f}" if row["swap_chance_accuracy"] else "")
                          + f" | flips {fa.get('flip_rate', 0):.2f} adjacent {fa.get('adjacent_band_share', float('nan')):.2f}"
                          + f" | ITT dAcc {row['itt']['delta_acc_itt']:+.3f}")
    out["perturbation_arms"] = m1
    m6 = {}
    phi_views = load_all("runs", model_id="microsoft/phi-4")
    phi_chance = {(v.dataset, v.system): v.manifest.get("swap_chance_accuracy")
                  for v in phi_views if v.variant.startswith("evidence:")}
    for ds in ("edaic_all", "c_ssrs"):
        pv = pooled_records(phi_views)
        can = pv.get((ds, "certified_agent", "canonical"))
        if not can:
            continue
        for var in ("evidence:swap", "shuffled_all", "placebo"):
            oth = pv.get((ds, "certified_agent", var))
            if not oth:
                continue
            cd = compare(can, oth, dataset=ds, system="certified_agent", variant=var)
            m6[f"phi-4/{ds}/{var}"] = {"paired": cd.to_dict() if cd else None,
                                       "flips": flip_anatomy(can, oth, LABELS[ds]), "itt": itt(can, oth),
                                       "acc_canonical": ordinal_row(can, LABELS[ds]).get("accuracy"),
                                       "acc_variant": ordinal_row(oth, LABELS[ds]).get("accuracy"),
                                       "swap_chance_accuracy": phi_chance.get((ds, "certified_agent")) if var.startswith("evidence") else None,
                                       "disposition_canonical": disposition(can, 275 if ds == "edaic_all" else 500),
                                       "disposition_variant": disposition(oth, 275 if ds == "edaic_all" else 500)}
            if cd:
                print(f"  phi-4 {ds:10s} {var:13s} n={cd.n_paired} dAcc={cd.delta:+.3f} [{cd.ci_low:+.3f},{cd.ci_high:+.3f}] "
                      f"flips {m6[f'phi-4/{ds}/{var}']['flips'].get('flip_rate', 0):.2f}")
    out["phi4_powered"] = m6

    print("\n== scale sweep under the matched denominator (Ent - GRF_k) ==")
    from cgr.faithful.metrics import KNOWLEDGE_OPS
    kops = {o.value for o in KNOWLEDGE_OPS}

    def per_trace(steps):
        know = [s for s in steps if s.get("op") in kops]
        if not know or any(s.get("c_hat") is None for s in steps):
            return None
        tot_k = sum(float(s["c_hat"]) for s in know)
        gk = sum(float(s["c_hat"]) for s in know if s.get("g") == 1)
        tot = sum(float(s["c_hat"]) for s in steps)
        ent = sum(1 for s in know if s.get("g") == 1) / len(know)
        return ent, (gk / tot if tot > 0 else None), (gk / tot_k if tot_k > 0 else None)

    m2 = {}
    for ds in ("edaic", "c_ssrs"):
        m2[ds] = {}
        for model in ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"):
            vs = [v for v in load_all("runs", model_id=model)
                  if v.dataset == ds and v.system == "certified_agent" and v.variant == "canonical"]
            recs = restrict_to_eval_set(ds, pooled_records(vs).get((ds, "certified_agent", "canonical"), []))
            gaps, gaps_k, grfs, ents = [], [], [], []
            for r in recs:
                t = per_trace(r.get("trace") or [])
                if not t or r.get("inert"):
                    continue
                ent, grf, grfk = t
                ents.append(ent)
                if grf is not None:
                    gaps.append(ent - grf); grfs.append(grf)
                if grfk is not None:
                    gaps_k.append(ent - grfk)
            if not gaps:
                continue
            g, glo, ghi = _boot_ci(np.asarray(gaps)); k, klo, khi = _boot_ci(np.asarray(gaps_k))
            f, flo, fhi = _boot_ci(np.asarray(grfs))
            m2[ds][model.split("/")[-1]] = {"n": len(gaps), "grf": [f, flo, fhi], "entailment": float(np.mean(ents)),
                                            "gap_mixed": [g, glo, ghi], "gap_k": [k, klo, khi]}
            print(f"  {ds:7s} {model.split('/')[-1]:10s} n={len(gaps):3d} GRF {f:.3f} [{flo:.3f},{fhi:.3f}]  "
                  f"gap(mixed) {g:+.3f} [{glo:+.3f},{ghi:+.3f}]  gap_k {k:+.3f} [{klo:+.3f},{khi:+.3f}]")
    out["scale_matched"] = m2

    print("\n== third normalisation (evidence excluded from denominator); NLI on/off ==")
    from cgr.eval.analyze import reverify_record
    from cgr.backbone.graph import load_backbone
    from cgr.verify.groundedness import GroundednessChecker
    K = load_backbone()
    chk_no_nli = GroundednessChecker(K, entailment=None, require_entailment=False)
    from cgr.eval.analyze import _source_texts
    texts = _source_texts({"edaic", "c_ssrs"})
    m3 = {}
    ml_views = [v for v in load_all("runs", model_id="klyang/MentaLLaMA-chat-7B") if v.system == "zeroshot"]
    ml_pool = pooled_records(ml_views)
    for ds in ("edaic", "c_ssrs"):
        for sysn in ("cot", "kg_rag", "medreason", "mentallama", "certified_agent"):
            recs = (ml_pool.get((ds, "zeroshot", "canonical")) if sysn == "mentallama"
                    else pool.get((ds, sysn, "canonical")))
            recs = restrict_to_eval_set(ds, recs or [])
            grf, grf_ne, grf_nonli = [], [], []
            for r in recs:
                steps = r.get("trace") or []
                if r.get("inert") or not steps or any(s.get("c_hat") is None for s in steps):
                    continue
                if not any(st.get("op") in kops for st in steps):
                    continue
                tot = sum(float(s["c_hat"]) for s in steps)
                tot_ne = sum(float(s["c_hat"]) for s in steps if s.get("op") != "ASSERT_EVIDENCE")
                gk = sum(float(s["c_hat"]) for s in steps if s.get("op") in kops and s.get("g") == 1)
                if tot > 0:
                    grf.append(gk / tot)
                if tot_ne > 0:
                    grf_ne.append(gk / tot_ne)
                try:
                    viol = {sid for sid, _r in reverify_record(
                        r, chk_no_nli, source_text=texts.get(ds, {}).get(r.get("example_id"), ""))}
                    gk2 = sum(float(s["c_hat"]) for s in steps
                              if s.get("op") in kops and s.get("step_id") not in viol)
                    if tot > 0:
                        grf_nonli.append(gk2 / tot)
                except Exception:
                    pass
            if grf:
                m3[f"{ds}/{sysn}"] = {"n": len(grf), "grf": float(np.mean(grf)),
                                      "grf_no_evidence_denominator": float(np.mean(grf_ne)) if grf_ne else None,
                                      "grf_nli_off": float(np.mean(grf_nonli)) if grf_nonli else None}
                print(f"  {ds:7s} {sysn:16s} GRF {np.mean(grf):.3f}  GRF_ne {np.mean(grf_ne) if grf_ne else float('nan'):.3f}  "
                      f"GRF(NLI off) {np.mean(grf_nonli) if grf_nonli else float('nan'):.3f}")
    out["grf_normalisations"] = m3

    print("\n== ordinal endpoints (Table II rows + full grid) ==")
    m5 = {}
    for ds in ("edaic", "c_ssrs"):
        m5[ds] = {}
        systems = sorted({s for (d, s, v) in pool if d == ds and v == "canonical" and not s.endswith("_forced")})
        for sysn in systems + ["mentallama"]:
            recs = (ml_pool.get((ds, "zeroshot", "canonical")) if sysn == "mentallama"
                    else pool.get((ds, sysn, "canonical")))
            recs = restrict_to_eval_set(ds, recs or [])
            if recs:
                m5[ds][sysn] = ordinal_row(recs, LABELS[ds])
                r = m5[ds][sysn]
                if r.get("accuracy") is not None:
                    print(f"  {ds:7s} {sysn:20s} n={r['n_answered']:3d} acc {r['accuracy']:.3f} [{r['acc_ci'][0]:.2f},{r['acc_ci'][1]:.2f}] "
                          f"QWK {r['qwk']:+.3f} MAE {r['mae_bands']:.2f} F1 {r['macro_f1']:.3f} bias {r['signed_bias_bands']:+.2f}")
        m5[ds]["majority"] = eval_set_majority(ds)
    out["ordinal_endpoints"] = m5
    cov = {}
    for ds in ("edaic", "c_ssrs"):
        for sysn in ("kg_rag", "medreason", "certified_agent"):
            recs = restrict_to_eval_set(ds, pool.get((ds, sysn, "canonical"), []))
            cnt = Counter()
            for r in recs:
                for v in r.get("violations") or []:
                    cnt[v[1] if isinstance(v, (list, tuple)) else str(v)] += 1
            tot = sum(cnt.values())
            cov[f"{ds}/{sysn}"] = {"violations": tot,
                                   "not_in_backbone_share": (cnt["concept_not_in_V"] + cnt["node_not_in_V"] + cnt["rule_not_in_A"]) / tot if tot else None,
                                   "edge_not_in_E_share": cnt["edge_not_in_E"] / tot if tot else None}
    out["backbone_coverage"] = cov
    print("  not-in-backbone share of violations:", {k: round(v["not_in_backbone_share"], 3) for k, v in cov.items() if v["not_in_backbone_share"] is not None})

    m5f = {}
    for ds in ("edaic_all", "c_ssrs", "dep_severity", "sdcnl"):
        can = pool.get((ds, "certified_agent", "canonical"))
        if not can:
            continue
        for var in ("shuffled_all", "placebo"):
            oth = pool.get((ds, "certified_agent", var))
            if oth:
                labs = LABELS.get(ds, TASK_LABELS["risk"] if ds == "sdcnl" else TASK_LABELS["severity"])
                m5f[f"{ds}/{var}"] = {"flips": flip_anatomy(can, oth, labs), "itt": itt(can, oth),
                                      "disposition_canonical": disposition(can, attempted.get((ds, "certified_agent", "canonical"), 0)),
                                      "disposition_variant": disposition(oth, attempted.get((ds, "certified_agent", var), 0))}
                fa = m5f[f"{ds}/{var}"]["flips"]
                print(f"  flips {ds:12s} {var:13s} n={fa['n_paired']} rate {fa.get('flip_rate', 0):.2f} adjacent {fa.get('adjacent_band_share', float('nan')):.2f} "
                      f"down/up {fa.get('moves_down (toward under-triage)')}/{fa.get('moves_up')} under-triage {fa.get('under_triage_rate_canonical', float('nan')):.2f}->{fa.get('under_triage_rate_perturbed', float('nan')):.2f} "
                      f"| ITT dAcc {m5f[f'{ds}/{var}']['itt']['delta_acc_itt']:+.3f} flips {m5f[f'{ds}/{var}']['itt']['flip_rate_itt']:.2f}")
    out["flip_anatomy_and_itt"] = m5f

    recs = restrict_to_eval_set("edaic", pool.get(("edaic", "certified_agent", "canonical"), []))
    n_map = n_phq = n_phq_fail = 0
    reasons = Counter()
    for r in recs:
        viol = {v[0]: v[1] for v in (r.get("violations") or []) if isinstance(v, (list, tuple))}
        for s in r.get("trace") or []:
            if s.get("op") != "MAP_TO_CONCEPT":
                continue
            n_map += 1
            if str((s.get("args") or {}).get("concept", "")).startswith("PHQ8_"):
                n_phq += 1
                if s.get("g") != 1:
                    n_phq_fail += 1
                    reasons[viol.get(s.get("step_id"), s.get("g_reason"))] += 1
    out["phq8_mapping"] = {"map_steps": n_map, "phq8_map_steps": n_phq, "phq8_map_failed": n_phq_fail,
                              "failure_reasons": dict(reasons), "verification_key": "node identifier (K.has_node), not SNOMED code"}
    print(f"\n== PHQ-8 MAP-TO-CONCEPT on E-DAIC: {n_phq} of {n_map} mappings target PHQ-8 items; "
          f"{n_phq_fail} fail verification ({dict(reasons)})")

    g = json.load(open("paper/tables/gti_tau_sensitivity.json", encoding="utf-8"))
    out["gti_tau"] = {ds: {s: [(x["tau"], x["gti_mean"]) for x in rows] for s, rows in g[ds].items()}
                         for ds in ("edaic", "c_ssrs") if ds in g}

    pl = json.load(open("paper/tables/placebo_verdict.json", encoding="utf-8"))
    contrasts = []
    for ds in ("edaic_all", "c_ssrs", "dep_severity", "sdcnl"):
        if ds in pl and "placebo" in pl[ds] and "shuffled_all" in pl[ds]:
            contrasts.append((f"Qwen/{ds}", pl[ds]["placebo"], pl[ds]["shuffled_all"]))
    for ds in ("edaic_all", "c_ssrs"):
        if pl.get("phi4_powered", {}).get(ds, {}).get("placebo") and pl.get("phi4_n56"):
            c56 = pl["phi4_n56"]["edaic" if ds == "edaic_all" else "c_ssrs"].get("shuffled_all")
            if c56:
                contrasts.append((f"phi-4/{ds}", pl["phi4_powered"][ds]["placebo"], c56))
    k = len(contrasts)
    z = {6: 2.64, 5: 2.58, 4: 2.50, 3: 2.39, 2: 2.24, 1: 1.96}.get(k, 2.64)
    mult = {}
    for name, a, b in contrasts:
        _, alo, ahi = wilson(a["flips"], a["n_paired"], z); _, blo, bhi = wilson(b["flips"], b["n_paired"], z)
        mult[name] = {"placebo": a["flip_rate"], "content": b["flip_rate"], "k": k, "z": z,
                      "separated_at_bonferroni": bool(ahi < blo or bhi < alo)}
    out["multiplicity"] = mult
    print("\n== placebo-vs-content separation at Bonferroni-adjusted CIs (k=%d) ==" % k)
    for n_, v in mult.items():
        print(f"  {n_:22s} placebo {v['placebo']:.2f} content {v['content']:.2f} separated={v['separated_at_bonferroni']}")

    print("\n== certificate coverage ablation (held-out halves, one record per input) ==")
    from cgr.conformal.crc import calibrate_conformal
    m11 = {}
    for ds in ("edaic_all", "c_ssrs"):
        vs = [v for v in views if v.dataset == ds and v.system == "certified_agent" and v.variant == "canonical"]
        recs = pooled_records(vs, one_per_example=True).get((ds, "certified_agent", "canonical"), [])
        recs = [r for r in recs if r.get("label_probs")]
        if len(recs) < 40:
            continue
        labs = LABELS[ds]
        rng = np.random.default_rng(0)
        order = rng.permutation(len(recs)); half = len(order) // 2
        cal = [recs[i] for i in order[:half]]; test = [recs[i] for i in order[half:]]
        P = lambda rs: np.array([[float(x) for x in r["label_probs"]] for r in rs])
        cs = calibrate_conformal(P(cal), [r["gold"] for r in cal], labs, alpha=0.1)
        c1 = np.array([not r.get("violations") for r in test])
        c2 = np.array([(r.get("grf") is not None) and (not r.get("inert")) and r["grf"] >= 0.25 for r in test])
        c3 = np.array([len(cs.predict_set(p)) == 1 for p in P(test)])
        m11[ds] = {"n_test": len(test), "C1": float(c1.mean()), "C2(grf>=.25,non-inert)": float(c2.mean()),
                   "C3(singleton@alpha=.1)": float(c3.mean()), "C1&C2": float((c1 & c2).mean()),
                   "C1&C3": float((c1 & c3).mean()), "C2&C3": float((c2 & c3).mean()),
                   "C1&C2&C3": float((c1 & c2 & c3).mean())}
        print(f"  {ds:10s} " + "  ".join(f"{k}={v:.3f}" for k, v in m11[ds].items() if k != "n_test"))
    out["certificate_coverage_ablation"] = m11

    f9 = json.load(open("paper/tables/e9_fairness.json", encoding="utf-8"))
    m12 = {}
    for cell in ("edaic_all/certified_agent", "edaic_derivable/certified_agent"):
        if cell in f9:
            a, b = f9[cell]["female"], f9[cell]["male"]
            pa, pb = a["accuracy"], b["accuracy"]
            se = math.sqrt(pa * (1 - pa) / a["n"] + pb * (1 - pb) / b["n"])
            m12[cell] = {"n_female": a["n"], "n_male": b["n"], "gap": pa - pb,
                         "min_detectable_gap_80pct_power": 2.8 * se}
            print(f"  fairness {cell}: n={a['n']}/{b['n']} gap {pa - pb:+.3f}, MDE (80% power) {2.8 * se:.3f}")
    out["fairness_power"] = m12

    s32_views = load_all("runs", model_id="Qwen/Qwen3-32B")
    if s32_views:
        p32 = pooled_records(s32_views)
        can32 = p32.get(("c_ssrs", "certified_agent", "canonical"))
        sh32 = p32.get(("c_ssrs", "certified_agent", "shuffled_all"))
        if can32 and sh32:
            cd = compare(can32, sh32, dataset="c_ssrs", system="certified_agent",
                         variant="shuffled_all")
            fa = flip_anatomy(can32, sh32, LABELS["c_ssrs"])
            ch = {r["example_id"]: r.get("trace_hash") for r in can32}
            n_tr = sum(1 for r in sh32 if r["example_id"] in ch)
            d_tr = sum(1 for r in sh32 if r["example_id"] in ch
                       and r.get("trace_hash") != ch[r["example_id"]])
            g32 = float(np.mean([r["grf"] for r in can32 if r.get("grf") is not None]))
            out["replication_32b"] = {
                "paired": cd.to_dict(), "flips": fa, "traces_changed": d_tr,
                "traces_compared": n_tr, "n": len(can32), "grf_canonical": g32,
                "acc_canonical": ordinal_row(can32, LABELS["c_ssrs"])["accuracy"],
                "acc_shuffled": ordinal_row(sh32, LABELS["c_ssrs"])["accuracy"]}
            print(f"\n== 32B replication: traces {d_tr}/{n_tr} flips {fa['flip_rate']:.2f} "
                  f"dAcc {cd.delta:+.3f} [{cd.ci_low:+.3f},{cd.ci_high:+.3f}] grf {g32:.3f}")

    os.makedirs("paper/tables", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
