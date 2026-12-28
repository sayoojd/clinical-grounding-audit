"""Runs one system on one corpus under one backbone variant and writes its audit records."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..agent.trace import Trace
from ..backbone.graph import Backbone, load_backbone
from ..baselines.systems import SYSTEMS, SystemOutput
from ..data.loaders import (
    LOADERS,
    TASK_LABELS,
    TASK_ORDINAL,
    Example,
    stratified_sample,
)
from ..faithful.ablation import AblationConfig, CausalLoadEstimator
from ..faithful.metrics import (DEFAULT_TAU, KNOWLEDGE_OPS, aggregate,
                                compute_metrics)
from ..util.provenance import Run
from ..verify.groundedness import GroundednessChecker

TASK_DESCRIPTIONS = {
    "severity": (
        "Determine the participant's depression severity band on the PHQ-8 scale. "
        "The bands are: none (PHQ-8 0-4), mild (5-9), moderate (10-14), "
        "modsevere (15-19), severe (20-24)."
    ),
    "risk": (
        "Determine the person's suicide risk level following C-SSRS logic. "
        "The levels are: none (no ideation or behaviour), low (wish to be dead or "
        "non-specific ideation), moderate (ideation with a method considered), "
        "high (ideation with intent or a plan, or any suicidal behaviour or attempt)."
    ),
}

DATASET_TASK = {"edaic": "severity", "dep_severity": "severity",
                "edaic_derivable": "severity", "edaic_matched": "severity",
                "edaic_all": "severity",
                "c_ssrs": "risk", "sdcnl": "risk"}


@dataclass
class RunnerConfig:
    system: str
    dataset: str
    model_id: str
    n_examples: int = 60
    seed: int = 0
    tau: float = DEFAULT_TAU
    n_null_samples: int = 16
    authority: int = 4
    max_retries: int = 2
    backbone_variant: str = "canonical"
    variant_seed: int = 0
    use_nli: bool = True
    granularity: str = "step"
    batch_size: int = 4
    max_input_tokens: int = 8192
    experiment: str = "E2"


def build_backbone_variant(K: Backbone, variant: str, seed: int) -> Backbone:
    if variant == "canonical":
        return K
    if variant.startswith("evidence:"):
        return K
    if variant == "shuffled":
        return K.shuffled(seed)
    if variant == "shuffled_all":
        return K.shuffled_all(seed)
    if variant.startswith("source:"):
        return K.restricted(variant.split(":", 1)[1])
    if variant == "placebo":
        return K.placebo(seed)
    if variant.startswith("corrupted_all:"):
        return K.corrupted(float(variant.split(":", 1)[1]), seed, all_types=True)
    if variant.startswith("corrupted:"):
        return K.corrupted(float(variant.split(":", 1)[1]), seed)
    if variant == "undirected":
        return K.as_undirected()
    if variant == "flat":
        return K.as_flat_ontology()
    raise ValueError(f"unknown backbone variant {variant!r}")


def ordinal_error(pred: str | None, gold: str, labels: list[str]) -> float | None:
    if pred is None or pred not in labels:
        return None
    return abs(labels.index(pred) - labels.index(gold))


def _grf_span(span_loads, steps):
    if not span_loads:
        return None
    tot = sum(c for _, _, c in span_loads)
    if tot <= 0:
        return None
    num = sum(c for a, b, c in span_loads
              if steps[a].g == 1 and steps[b].g == 1
              and steps[a].op in KNOWLEDGE_OPS and steps[b].op in KNOWLEDGE_OPS)
    return num / tot


def run_experiment(cfg: RunnerConfig, scorer=None, nli=None, out_root: str = "runs") -> dict[str, Any]:
    task = DATASET_TASK[cfg.dataset]
    labels = TASK_LABELS[task]
    ordinal = TASK_ORDINAL[task]

    K_canonical = load_backbone()
    K = build_backbone_variant(K_canonical, cfg.backbone_variant, cfg.variant_seed)

    examples: list[Example] = LOADERS[cfg.dataset]()
    examples = stratified_sample(examples, cfg.n_examples, seed=cfg.seed)

    own_scorer = scorer is None
    if own_scorer:
        from ..llm.scorer import HFLabelScorer, ScorerConfig

        scorer = HFLabelScorer(ScorerConfig(
            model_id=cfg.model_id, labels=labels, batch_size=cfg.batch_size,
            max_input_tokens=cfg.max_input_tokens,
        ))
    if nli is None and cfg.use_nli:
        from ..llm.scorer import NLIEntailmentChecker

        nli = NLIEntailmentChecker()

    manifest_cfg = {
        **cfg.__dict__,
        "task": task,
        "labels": labels,
        "backbone_version": K.version,
        "backbone_hash": K.hash(),
        "backbone_canonical_hash": K_canonical.hash(),
        "n_examples_actual": len(examples),
        "decode": {"temperature": 0.0, "do_sample": False, "num_beams": 1},
        "n_devices": getattr(scorer, "n_devices", 1),
        "cross_gpu_copies_staged": bool(getattr(scorer, "cross_gpu_copies_staged", False)),
    }

    with Run(cfg.experiment, manifest_cfg, seed=cfg.seed, root=out_root) as run:
        checker = GroundednessChecker(
            K, entailment=nli, label_space=set(labels),
            require_entailment=cfg.use_nli, task=task,
        )
        sys_kw: dict[str, Any] = {}
        if cfg.system.startswith("certified_agent"):
            sys_kw = {"authority": cfg.authority, "max_retries": cfg.max_retries,
                      "task": task}
        system = SYSTEMS[cfg.system](
            scorer, K, labels, TASK_DESCRIPTIONS[task], **sys_kw
        )

        texts = [e.text for e in examples]
        swap_src: list[str] | None = None
        if cfg.backbone_variant.startswith("evidence:"):
            import random as _random
            rng = _random.Random(10_000 + cfg.variant_seed)
            n = len(examples)
            perm = list(range(n))
            for _ in range(1000):
                rng.shuffle(perm)
                if all(perm[i] != i for i in range(n)):
                    break
            texts = [examples[perm[i]].text for i in range(n)]
            swap_src = [examples[perm[i]].example_id for i in range(n)]
            run.set("swap_chance_accuracy", float(sum(
                examples[perm[i]].gold == examples[i].gold for i in range(n)) / max(1, n)))

        t0 = time.time()
        out: SystemOutput = system.run(texts)
        gen_s = time.time() - t0

        estimator = CausalLoadEstimator(
            scorer,
            AblationConfig(divergence="logit_l1", ordinal=ordinal, seed=cfg.seed,
                           n_null_samples=cfg.n_null_samples,
                           granularity=cfg.granularity),
        )

        all_metrics = []
        n_forward = 0
        violation_rates: list[float] = []
        n_clean_traces = 0
        n_no_reasoning = 0
        failure_taxonomy: dict[str, int] = {}
        for i, ex in enumerate(examples):
            trace: Trace = out.traces[i]
            vr = checker.verify(trace, texts[i], set(labels))
            from ..agent.trace import Op as _Op
            if len([st for st in trace.steps if st.op is not _Op.CONCLUDE]) == 0:
                n_no_reasoning += 1
            if len(trace) > 0:
                violation_rates.append(vr.violation_rate)
                n_clean_traces += int(vr.all_grounded)
                for _sid, reason in vr.violations:
                    failure_taxonomy[reason.value] = failure_taxonomy.get(reason.value, 0) + 1
            if len(trace) == 0:
                run.record({**ex.loggable(), "system": system.name,
                            "empty_trace": True, "prediction": out.labels[i],
                            "abstained": out.labels[i] is None})
                continue
            load = estimator.estimate(texts[i], trace)
            n_forward += load.n_forward_passes
            m = compute_metrics(trace, load, tau=cfg.tau)
            all_metrics.append(m)

            pred = out.labels[i]
            run.record({
                **ex.loggable(),
                "system": system.name,
                "backbone_variant": cfg.backbone_variant,
                "evidence_source_example_id": (swap_src[i] if swap_src else None),
                "trace": trace.to_list(),
                "trace_hash": trace.hash(),
                "grf": m.grf, "gti": m.gti, "ucm": m.ucm, "inert": m.inert,
                "grf_span": _grf_span(load.span_loads, trace.steps),
                "entailment_rate": m.entailment_rate,
                "total_load": m.total_load, "z_total": load.z_total,
                "label_probs": (None if load.p_full is None
                                else [float(x) for x in load.p_full]),
                "labels": labels,
                "n_steps": m.n_steps, "n_grounded": m.n_grounded,
                "violations": [[sid, r.value] for sid, r in vr.violations],
                "conflicts": out.conflicts[i] if out.conflicts else [],
                "retries": out.retries[i] if out.retries else 0,
                "prediction": pred,
                "abstained": pred is None,
                "correct": None if pred is None else int(pred == ex.gold),
                "ordinal_error": ordinal_error(pred, ex.gold, labels),
                "extraction_coverage": (out.extraction[i].coverage
                                        if out.extraction else None),
                "latency_s": out.latency_s,
                "tokens": {"in": out.tokens_in[i], "out": out.tokens_out[i]},
                "forward_passes": load.n_forward_passes,
            })

        from ..faithful.health import check_metric_health
        _recs = []
        try:
            import json as _json
            with open(os.path.join(run.dir, "records.jsonl"), encoding="utf-8") as _fh:
                _recs = [_json.loads(l) for l in _fh if l.strip()]
        except (OSError, ValueError):
            _recs = []
        health = check_metric_health(_recs, "logit_l1")
        if not health.ok:
            print("\n" + health.report() + "\n", flush=True)

        agg = aggregate(all_metrics)
        preds = out.labels
        answered = [(p, e.gold) for p, e in zip(preds, examples) if p is not None]
        acc = (sum(int(p == g) for p, g in answered) / len(answered)) if answered else None
        oerr = [ordinal_error(p, e.gold, labels) for p, e in zip(preds, examples)]
        oerr = [v for v in oerr if v is not None]

        summary = {
            "system": system.name,
            "tier": system.tier,
            "provenance": system.provenance,
            "dataset": cfg.dataset,
            "task": task,
            "backbone_variant": cfg.backbone_variant,
            "n": len(examples),
            "n_answered": len(answered),
            "abstention_rate": 1.0 - len(answered) / len(examples) if examples else 0.0,
            "accuracy": acc,
            "mae_ordinal": float(np.mean(oerr)) if oerr else None,
            "faithfulness": agg.to_dict(),
            "violation_rate": float(np.mean(violation_rates)) if violation_rates else 0.0,
            "c1_pass_rate": (n_clean_traces / len(violation_rates)) if violation_rates else 0.0,
            "n_no_reasoning_trace": n_no_reasoning,
            "no_reasoning_trace_rate": n_no_reasoning / max(1, len(examples)),
            "failure_taxonomy": dict(sorted(failure_taxonomy.items(),
                                            key=lambda kv: -kv[1])),
            "mean_retries": float(np.mean(out.retries)) if out.retries else 0.0,
            "generation_s": gen_s,
            "total_tokens_in": int(sum(out.tokens_in)),
            "total_tokens_out": int(sum(out.tokens_out)),
            "forward_passes": n_forward,
            "metric_health": health.to_dict(),
            "system_meta": out.meta,
        }
        run.set("summary", summary)
        run.artifact("summary.json", summary)
        run.add_cost(input_tokens=int(sum(out.tokens_in)),
                     output_tokens=int(sum(out.tokens_out)),
                     forward_passes=n_forward)

    if own_scorer:
        scorer.close()
    return summary
