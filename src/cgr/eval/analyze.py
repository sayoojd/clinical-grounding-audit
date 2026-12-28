from __future__ import annotations

import collections
import json
import os
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from ..util.provenance import find_runs, load_run
from .stats import (
    TestResult,
    bootstrap_ci,
    bootstrap_diff_ci,
    cliffs_delta,
    holm_bonferroni,
    interpret_cliffs_delta,
    mcnemar_test,
    ordinal_metrics,
    permutation_test,
    wilcoxon_test,
)


@dataclass
class RunView:
    manifest: dict[str, Any]
    records: list[dict[str, Any]]

    @property
    def system(self) -> str:
        return (self.manifest.get("summary", {}) or {}).get("system") or \
            (self.manifest.get("config", {}) or {}).get("system") or ""

    @property
    def dataset(self) -> str:
        return (self.manifest.get("config", {}) or {}).get("dataset") or ""

    @property
    def is_system_run(self) -> bool:
        return bool(self.dataset and self.system and self.records)

    @property
    def system_version(self) -> str | None:
        pr = ((self.manifest.get("summary") or {}).get("system_meta") or {}).get("prompts")
        if not isinstance(pr, dict) or not pr:
            return None
        return ";".join(f"{k}={(v or {}).get('version')}" for k, v in sorted(pr.items()))

    @property
    def variant(self) -> str:
        return (self.manifest.get("config", {}) or {}).get("backbone_variant",
                                                           "canonical")

    @property
    def seed(self) -> int:
        return int(self.manifest.get("seed", 0))

    @property
    def experiment(self) -> str:
        return self.manifest.get("experiment", "?")

    def field(self, key: str) -> list[Any]:
        return [r.get(key) for r in self.records if key in r]

    def by_example(self, key: str) -> dict[str, Any]:
        return {r["example_id"]: r.get(key) for r in self.records if "example_id" in r}


def rescore_record(rec: dict[str, Any], tau: float
                   ) -> tuple[float | None, float | None, float | None]:
    from ..faithful.metrics import KNOWLEDGE_OPS

    steps = rec.get("trace") or []
    gs = [s.get("g") for s in steps]
    czs = [s.get("c_z") for s in steps]
    chs = [s.get("c_hat") for s in steps]
    if not steps or any(g is None for g in gs) or any(c is None for c in czs):
        return rec.get("grf"), rec.get("gti"), rec.get("entailment_rate")

    kops = {o.value for o in KNOWLEDGE_OPS}
    know = [i for i, s in enumerate(steps) if s.get("op") in kops]
    grounded = [i for i in know if gs[i] == 1]

    gti = (sum(1 for i in grounded if czs[i] < tau) / len(grounded)) if grounded else None
    entail = (len(grounded) / len(know)) if know else None

    total = sum(c for c in chs if c is not None)
    if rec.get("inert") or not total or total <= 0:
        grf = None
    else:
        grf = sum(chs[i] for i in grounded if chs[i] is not None) / total
    return grf, gti, entail


def gti_sensitivity_curve(
    views: Iterable["RunView"], dataset: str,
    taus: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 2.618, 3.0, 4.0),
) -> dict[str, list[dict[str, Any]]]:
    by_system: dict[str, list[dict[str, Any]]] = {}
    for v in views:
        if v.dataset != dataset or v.variant != "canonical":
            continue
        by_system.setdefault(v.system, []).extend(v.records)
    out: dict[str, list[dict[str, Any]]] = {}
    for sysname, recs in sorted(by_system.items()):
        rows = []
        for tau in taus:
            vals = [g for _grf, g, _e in (rescore_record(r, tau) for r in recs)
                    if g is not None]
            m, lo, hi = bootstrap_ci(vals, n_boot=10_000, seed=0)
            rows.append({"tau": tau, "gti_mean": m, "ci95": [lo, hi], "n": len(vals)})
        out[sysname] = rows
    return out


MAIN_EXPERIMENTS = ("E2", "E3", "E5")

DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"


def load_all(root: str = "runs", experiment: str | None = None,
             system_runs_only: bool = True,
             main_experiments_only: bool = True,
             model_id: str | None = DEFAULT_MODEL_ID) -> list[RunView]:
    out = []
    for d in find_runs(experiment, root=root):
        try:
            m, r = load_run(d)
        except (OSError, json.JSONDecodeError):
            continue
        if m.get("status") == "failed":
            continue
        if "finished_utc" not in m:
            continue
        v = RunView(m, r)
        if system_runs_only and not v.is_system_run:
            continue
        if (system_runs_only and main_experiments_only and experiment is None
                and v.experiment not in MAIN_EXPERIMENTS):
            continue
        if system_runs_only and model_id is not None:
            run_model = (m.get("config", {}) or {}).get("model_id")
            if run_model is not None and run_model != model_id:
                continue
        out.append(v)

    if system_runs_only:
        out.sort(key=lambda v: v.manifest.get("timestamp_utc", ""), reverse=True)
        seen: dict[tuple, str] = {}
        deduped: list[RunView] = []
        for v in out:
            cfg = v.manifest.get("config", {}) or {}
            key = (v.system, v.dataset, v.variant, v.seed,
                   cfg.get("n_examples"), cfg.get("model_id"))
            if key in seen:
                print(f"  note: dropping duplicate run {v.experiment}/"
                      f"{v.system}/{v.dataset}/{v.variant}/seed{v.seed} — identical "
                      f"config already loaded from {seen[key]} (double-counting "
                      f"would shrink its CI)", flush=True)
                continue
            seen[key] = v.experiment
            deduped.append(v)
        out = deduped
    return out


def dedup_records(views: Iterable[RunView], one_per_example: bool = True
                  ) -> list[dict[str, Any]]:
    views = _same_version(list(views))
    views = _drop_identical_replicates(views)
    vs_sorted = sorted(
        views, key=lambda v: (-((v.manifest.get("config", {}) or {})
                                .get("n_examples") or 0), v.seed))
    recs: list[dict[str, Any]] = []
    seen: dict[Any, int] = {}
    for v in vs_sorted:
        for r in v.records:
            eid = r.get("example_id")
            if eid is None:
                recs.append(r)
                continue
            key = eid if one_per_example else (eid, v.seed)
            if key in seen:
                prev = recs[seen[key]]
                if prev.get("grf") is None and r.get("grf") is not None:
                    recs[seen[key]] = r
                continue
            seen[key] = len(recs)
            recs.append(r)
    return recs


_BUILD_PATHS = {
    "agent": ("prompts/agent_typed_trace.txt", "prompts/agent_revise.txt", "src/cgr/agent"),
    "baseline": ("prompts/baseline_cot.txt", "prompts/baseline_cot_emotion.txt",
                 "prompts/baseline_kg_rag.txt", "prompts/baseline_medreason.txt",
                 "prompts/baseline_zeroshot.txt", "src/cgr/baselines"),
}
_SHARED_PATHS = ("src/cgr/verify", "src/cgr/faithful")
_BUILD_CACHE: dict[tuple[str, str, str], bool] = {}


def _same_build(sha_a: str, sha_b: str, family: str) -> bool:
    if not sha_a or not sha_b:
        return False
    if sha_a == sha_b:
        return True
    key = (sha_a, sha_b, family)
    if key not in _BUILD_CACHE:
        import subprocess
        paths = list(_BUILD_PATHS.get(family, ())) + list(_SHARED_PATHS)
        try:
            r = subprocess.run(["git", "diff", "--quiet", sha_a, sha_b, "--", *paths],
                               capture_output=True, timeout=30)
            _BUILD_CACHE[key] = r.returncode == 0
        except Exception:
            _BUILD_CACHE[key] = False
    return _BUILD_CACHE[key]


def _same_version(views: list[RunView]) -> list[RunView]:
    if len(views) < 2:
        return views
    ref = max(views, key=lambda v: v.manifest.get("timestamp_utc") or "")
    ref_sha = ref.manifest.get("git_sha") or ""
    keep = []
    ref_k = (ref.manifest.get("config", {}) or {}).get("backbone_version")
    for v in views:
        fam = "agent" if v.system.startswith("certified_agent") else "baseline"
        sha = v.manifest.get("git_sha") or ""
        same_k = (v.manifest.get("config", {}) or {}).get("backbone_version") == ref_k
        same_ver = v.system_version == ref.system_version
        provable_diff = (not same_ver) or (not same_k) or (
            bool(sha) and bool(ref_sha) and not _same_build(sha, ref_sha, fam))
        if v is ref or not provable_diff:
            keep.append(v)
    dropped = len(views) - len(keep)
    if dropped:
        print(f"  note: {v.dataset}/{v.system}: dropping {dropped} run(s) built before a change "
              f"to this system's own files — a different system, not another seed", flush=True)
    return keep


def _drop_identical_replicates(views: list[RunView]) -> list[RunView]:
    import hashlib
    kept, seen = [], set()
    for v in sorted(views, key=lambda v: (v.seed if v.seed is not None else 0)):
        sig = hashlib.md5(str(sorted(
            (r.get("example_id"), r.get("prediction"), round(r.get("grf") or -1.0, 9))
            for r in v.records)).encode()).hexdigest()
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(v)
    return kept


def pooled_records(views: Iterable[RunView], one_per_example: bool = True
                   ) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[RunView]] = {}
    for v in views:
        groups.setdefault((v.dataset, v.system, v.variant), []).append(v)
    return {k: dedup_records(vs, one_per_example) for k, vs in groups.items()}


_EVAL_IDS: dict[str, set[str] | None] = {}


def eval_set_ids(dataset: str) -> set[str] | None:
    if dataset not in ("edaic", "c_ssrs"):
        return None
    if dataset not in _EVAL_IDS:
        from ..data.loaders import LOADERS, load_edaic, stratified_sample
        if dataset == "edaic":
            _EVAL_IDS[dataset] = {e.example_id for e in load_edaic(split="test")}
        else:
            _EVAL_IDS[dataset] = {e.example_id for e in
                                  stratified_sample(LOADERS["c_ssrs"](), 100, seed=0)}
    return _EVAL_IDS[dataset]


def eval_set_majority(dataset: str) -> float | None:
    from collections import Counter
    from ..data.loaders import LOADERS, load_edaic, stratified_sample
    if dataset == "edaic":
        ex = load_edaic(split="test")
    elif dataset == "c_ssrs":
        ex = stratified_sample(LOADERS["c_ssrs"](), 100, seed=0)
    else:
        return None
    c = Counter(e.gold for e in ex)
    return max(c.values()) / len(ex)


def restrict_to_eval_set(dataset: str, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = eval_set_ids(dataset)
    if ids is None:
        return recs
    return [r for r in recs if r.get("example_id") in ids]


BINARY_RISK_DATASETS = {"sdcnl": ({"moderate", "high"}, "high", "none")}


def effective_prediction(rec: dict[str, Any]) -> str | None:
    p = rec.get("prediction")
    spec = BINARY_RISK_DATASETS.get(rec.get("dataset") or "")
    if p is None or spec is None:
        return p
    pos, pos_lab, neg_lab = spec
    return pos_lab if p in pos else neg_lab


def effective_correct(rec: dict[str, Any]) -> float | None:
    p = effective_prediction(rec)
    if p is None:
        return None
    return float(p == rec.get("gold"))


def table_main_results(views: Iterable[RunView], n_boot: int = 10_000,
                       tau: float | None = None) -> list[dict[str, Any]]:
    from ..faithful.metrics import DEFAULT_TAU

    tau = DEFAULT_TAU if tau is None else tau
    rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[RunView]] = {}
    for v in views:
        groups.setdefault((v.dataset, v.system, v.variant), []).append(v)

    for (ds, sysname, variant), vs in sorted(groups.items()):
        recs = dedup_records(vs)
        n_dropped = sum(len(v.records) for v in vs) - len(recs)
        recs = restrict_to_eval_set(ds, recs)
        if n_dropped:
            print(f"  note: {ds}/{sysname}/{variant}: dropped {n_dropped} "
                  f"overlapping record(s) from smaller-n runs (kept the superset)",
                  flush=True)
        if not recs:
            continue
        labels = vs[0].manifest["config"]["labels"]
        preds = [effective_prediction(r) for r in recs]
        golds = [r.get("gold") for r in recs]
        task = ordinal_metrics(preds, golds, labels)

        rescored = [rescore_record(r, tau) for r in recs]
        grf = [g for g, _t, _e in rescored if g is not None]
        gti = [t for _g, t, _e in rescored if t is not None]
        ent = [e for _g, _t, e in rescored if e is not None]
        n_no_knowledge = sum(1 for _g, _t, e in rescored if e is None)
        inert = [bool(r.get("inert")) for r in recs if "inert" in r]
        viol = [len(r.get("violations", [])) / max(1, r.get("n_steps", 1))
                for r in recs if "n_steps" in r]

        def ci(vals):
            m, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=0)
            return {"mean": m, "ci95": [lo, hi], "n": len(vals)}

        rows.append({
            "dataset": ds, "system": sysname, "backbone_variant": variant,
            "n_runs": len(vs), "seeds": sorted({v.seed for v in vs}),
            "n": task["n"], "n_answered": task["n_answered"],
            "abstention_rate": task["n_abstained"] / max(1, task["n"]),
            "accuracy": task["accuracy"], "mae": task["mae"], "rmse": task["rmse"],
            "ccc": task["ccc"], "macro_f1": task["macro_f1"],
            "per_class": task["per_class"],
            "GRF": ci(grf), "GTI": ci(gti),
            "entailment_rate": ci(ent),
            "inert_rate": float(np.mean(inert)) if inert else None,
            "violation_rate": ci(viol),
            "mean_retries": float(np.mean([r.get("retries", 0) for r in recs])),
            "tau_used_for_gti": tau,
            "n_traces_with_no_knowledge_steps": n_no_knowledge,
            "quoted": False,
        })
    return rows


def h2_verdict(views: Iterable[RunView], dataset: str) -> dict[str, Any]:
    rows = [r for r in table_main_results(views)
            if r["dataset"] == dataset and r["backbone_variant"] == "canonical"]
    if len(rows) < 3:
        return {"error": "need >=3 systems on the canonical backbone", "n_systems": len(rows)}

    acc = [r["accuracy"] for r in rows if r["accuracy"] is not None
           and r["GRF"]["mean"] == r["GRF"]["mean"]]
    grf = [r["GRF"]["mean"] for r in rows if r["accuracy"] is not None
           and r["GRF"]["mean"] == r["GRF"]["mean"]]
    if len(acc) >= 3 and np.std(grf) > 0 and np.std(acc) > 0:
        r_pearson = float(np.corrcoef(grf, acc)[0, 1])
        from scipy import stats as sps
        rho = float(sps.spearmanr(grf, acc).statistic)
    else:
        r_pearson = rho = float("nan")

    kg_systems = {"kg_rag", "ontology_graphrag", "medreason", "rag_dense"}
    kg_rows = [r for r in rows if r["system"] in kg_systems]

    return {
        "dataset": dataset,
        "n_systems": len(rows),
        "per_system": [
            {"system": r["system"], "accuracy": r["accuracy"],
             "entailment_rate": r["entailment_rate"]["mean"],
             "GRF": r["GRF"]["mean"], "GRF_ci": r["GRF"]["ci95"],
             "GTI": r["GTI"]["mean"], "GTI_ci": r["GTI"]["ci95"],
             "inert_rate": r["inert_rate"]}
            for r in sorted(rows, key=lambda x: x["system"])
        ],
        "corr_grf_accuracy_pearson": r_pearson,
        "corr_grf_accuracy_spearman": rho,
        "kg_systems_mean_entailment": (
            float(np.mean([r["entailment_rate"]["mean"] for r in kg_rows]))
            if kg_rows else None),
        "kg_systems_mean_grf": (
            float(np.mean([r["GRF"]["mean"] for r in kg_rows
                           if r["GRF"]["mean"] == r["GRF"]["mean"]])) if kg_rows else None),
        "kg_systems_mean_gti": (
            float(np.mean([r["GTI"]["mean"] for r in kg_rows
                           if r["GTI"]["mean"] == r["GTI"]["mean"]])) if kg_rows else None),
        "H2_entailment_exceeds_grf": (
            bool(np.mean([r["entailment_rate"]["mean"] for r in kg_rows]) >
                 np.mean([r["GRF"]["mean"] for r in kg_rows
                          if r["GRF"]["mean"] == r["GRF"]["mean"]]))
            if kg_rows else None),
        "H2_grf_uncorrelated_with_accuracy": (
            bool(abs(r_pearson) < 0.5) if not np.isnan(r_pearson) else None),
    }


def h5a_verdict(views: Iterable[RunView], dataset: str) -> dict[str, Any]:
    rows = table_main_results(views)
    by = {(r["system"], r["backbone_variant"]): r for r in rows if r["dataset"] == dataset}
    systems = sorted({s for s, _v in by})
    out: dict[str, Any] = {"dataset": dataset, "per_system": []}
    for s in systems:
        base = by.get((s, "canonical"))
        shuf = by.get((s, "shuffled"))
        if not base or not shuf:
            continue
        d_acc = (None if base["accuracy"] is None or shuf["accuracy"] is None
                 else base["accuracy"] - shuf["accuracy"])
        bg, sg = base["GRF"]["mean"], shuf["GRF"]["mean"]
        d_grf = None if (bg != bg or sg != sg) else bg - sg
        out["per_system"].append({
            "system": s,
            "accuracy_canonical": base["accuracy"], "accuracy_shuffled": shuf["accuracy"],
            "delta_accuracy": d_acc,
            "GRF_canonical": bg, "GRF_shuffled": sg, "delta_GRF": d_grf,
        })
    ours = next((p for p in out["per_system"]
                 if p["system"].startswith("certified_agent")), None)
    if ours:
        out["OUR_SYSTEM_DEGRADES"] = bool(
            (ours["delta_GRF"] or 0) > 0.05 or (ours["delta_accuracy"] or 0) > 0.02
        )
        out["gate_note"] = (
            "PASS: the certified agent's accuracy or GRF drops under a shuffled "
            "backbone."
            if out["OUR_SYSTEM_DEGRADES"] else
            "FAIL: the certified agent's accuracy and GRF do not drop under a "
            "shuffled backbone, contrary to the pre-specified prediction."
        )
    return out


def table_statistical_tests(
    views: Iterable[RunView], dataset: str, ours: str = "certified_agent"
) -> list[dict[str, Any]]:
    per_system: dict[str, dict[str, dict[str, Any]]] = {}
    for v in views:
        if v.dataset != dataset or v.variant != "canonical":
            continue
        d = per_system.setdefault(v.system, {})
        for r in v.records:
            if "example_id" in r:
                d[r["example_id"]] = r
    if ours not in per_system:
        return []

    tests: list[TestResult] = []
    meta: list[dict[str, Any]] = []
    ours_recs = per_system[ours]
    for sysname, recs in sorted(per_system.items()):
        if sysname == ours:
            continue
        shared = sorted(set(ours_recs) & set(recs))
        if len(shared) < 5:
            continue

        a_corr = [int(ours_recs[e].get("correct") or 0) for e in shared]
        b_corr = [int(recs[e].get("correct") or 0) for e in shared]
        t = mcnemar_test(a_corr, b_corr, name=f"accuracy:{ours}_vs_{sysname}")
        tests.append(t)
        meta.append({"metric": "accuracy", "baseline": sysname, "n": len(shared)})

        a_grf = [ours_recs[e].get("grf") for e in shared]
        b_grf = [recs[e].get("grf") for e in shared]
        pairs = [(x, y) for x, y in zip(a_grf, b_grf) if x is not None and y is not None]
        if len(pairs) >= 5:
            t = permutation_test([p[0] for p in pairs], [p[1] for p in pairs],
                                 name=f"GRF:{ours}_vs_{sysname}")
            tests.append(t)
            meta.append({"metric": "GRF", "baseline": sysname, "n": len(pairs)})

        a_gti = [ours_recs[e].get("gti") for e in shared]
        b_gti = [recs[e].get("gti") for e in shared]
        pairs = [(x, y) for x, y in zip(a_gti, b_gti) if x is not None and y is not None]
        if len(pairs) >= 5:
            t = wilcoxon_test([p[0] for p in pairs], [p[1] for p in pairs],
                              name=f"GTI:{ours}_vs_{sysname}")
            tests.append(t)
            meta.append({"metric": "GTI", "baseline": sysname, "n": len(pairs)})

        a_oe = [ours_recs[e].get("ordinal_error") for e in shared]
        b_oe = [recs[e].get("ordinal_error") for e in shared]
        pairs = [(x, y) for x, y in zip(a_oe, b_oe) if x is not None and y is not None]
        if len(pairs) >= 5:
            t = wilcoxon_test([p[0] for p in pairs], [p[1] for p in pairs],
                              name=f"ordinal_error:{ours}_vs_{sysname}")
            tests.append(t)
            meta.append({"metric": "ordinal_error", "baseline": sysname, "n": len(pairs)})

    corrected = holm_bonferroni(tests)
    return [
        {**m, **t.to_dict(),
         "effect_interpretation": interpret_cliffs_delta(t.effect_size)
         if t.effect_name == "cliffs_delta" else "",
         "significant_after_holm": bool((t.p_corrected or 1.0) < 0.05)}
        for m, t in zip(meta, corrected)
    ]


_TEXT_CACHE: dict[str, dict[str, str]] = {}


def _source_texts(datasets) -> dict[str, dict[str, str]]:
    from ..data.loaders import LOADERS
    for ds in datasets:
        if ds not in _TEXT_CACHE and ds in LOADERS:
            try:
                _TEXT_CACHE[ds] = {e.example_id: e.text for e in LOADERS[ds]()}
            except Exception:
                _TEXT_CACHE[ds] = {}
    return _TEXT_CACHE


def reverify_record(rec: dict[str, Any], checker, source_text: str = "") -> list[list[Any]]:
    from ..agent.trace import Op, Trace

    steps = rec.get("trace") or []
    if not steps:
        return rec.get("violations", [])
    trace = Trace.from_list(steps)
    original = {s["step_id"]: s.get("g") for s in steps}
    vr = checker.verify(trace, source_text, None)
    out: list[list[Any]] = []
    for s in trace.steps:
        if s.op is Op.ASSERT_EVIDENCE and not source_text:
            if original.get(s.step_id) == 0:
                out.append([s.step_id, "span_not_in_source"])
            continue
        if s.g == 0:
            out.append([s.step_id, s.g_reason])
    return out


def table_failure_taxonomy(views: Iterable[RunView],
                           reverify: bool = True) -> dict[str, dict[str, int]]:
    checker = None
    if reverify:
        try:
            from ..backbone.graph import load_backbone
            from ..verify.groundedness import GroundednessChecker

            checker = GroundednessChecker(load_backbone(), entailment=None,
                                          require_entailment=False)
        except Exception:
            checker = None

    main = [v for v in views if v.variant == "canonical"
            and v.dataset in ("edaic", "edaic_all", "c_ssrs")]
    groups: dict[str, list[RunView]] = {}
    for v in main:
        groups.setdefault(v.system, []).append(v)
    texts = _source_texts({v.dataset for v in main})
    out: dict[str, collections.Counter] = {}
    for sysname, vs in groups.items():
        c = out.setdefault(sysname, collections.Counter())
        by_ds: dict[str, list[RunView]] = {}
        for v in vs:
            by_ds.setdefault(v.dataset, []).append(v)
        recs = [(dsn, r) for dsn, dvs in by_ds.items() for r in dedup_records(dvs)]
        for dsn, r in recs:
            src = texts.get(dsn, {}).get(r.get("example_id"), "")
            viols = (reverify_record(r, checker, source_text=src) if checker is not None
                     else r.get("violations", []))
            for item in viols:
                reason = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else str(item)
                c[reason] += 1
    return {k: dict(v.most_common()) for k, v in sorted(out.items())}


def table_compute(views: Iterable[RunView]) -> list[dict[str, Any]]:
    rows = []
    groups: dict[tuple[str, str], list[RunView]] = {}
    for v in views:
        if v.variant != "canonical":
            continue
        groups.setdefault((v.dataset, v.system), []).append(v)
    for (ds, sysname), vs in sorted(groups.items()):
        recs = [r for v in vs for r in v.records]
        if not recs:
            continue
        tin = [r.get("tokens", {}).get("in", 0) for r in recs]
        tout = [r.get("tokens", {}).get("out", 0) for r in recs]
        fwd = [r.get("forward_passes", 0) for r in recs]
        lat = [r.get("latency_s", 0.0) for r in recs]
        wall = [float(((v.manifest.get("cost") or {}).get("wall_clock_s") or 0.0))
                for v in vs]
        n_wall = [len(v.records) for v in vs
                  if (v.manifest.get("cost") or {}).get("wall_clock_s")]
        rows.append({
            "dataset": ds, "system": sysname, "n_decisions": len(recs),
            "n_runs": len(vs),
            "tokens_in_per_decision": float(np.mean(tin)),
            "tokens_out_per_decision": float(np.mean(tout)),
            "wall_clock_s_per_decision": (float(sum(wall) / sum(n_wall))
                                          if n_wall and sum(n_wall) else None),
            "latency_s_recorded_mean_UNRELIABLE": float(np.mean(lat)),
            "forward_passes_per_decision": float(np.mean(fwd)),
            "retries_per_decision": float(np.mean([r.get("retries", 0) for r in recs])),
            "certificate_marginal_forward_passes": float(np.mean(fwd)),
        })
    return rows
