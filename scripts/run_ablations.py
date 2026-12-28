from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cgr.data.loaders import TASK_LABELS
from cgr.eval.runner import DATASET_TASK, RunnerConfig, run_experiment
from run_experiments import completed_runs, run_identity


def build_plan(args) -> list[RunnerConfig]:
    plan: list[RunnerConfig] = []
    base = dict(model_id=args.model, n_examples=args.n, seed=args.seed,
                n_null_samples=args.n_null_samples, use_nli=not args.no_nli,
                batch_size=args.batch_size, max_input_tokens=args.max_input_tokens)

    for ds in args.datasets:
        for a in [0, 1, 2, 3, 4]:
            plan.append(RunnerConfig(system="certified_agent", dataset=ds,
                                     experiment="E5-authority", authority=a, **base))

        for retries in [0, 1, 2, 4]:
            plan.append(RunnerConfig(system="certified_agent", dataset=ds,
                                     experiment="E5-retries", authority=4,
                                     max_retries=retries, **base))

        for variant in ["undirected", "flat"]:
            plan.append(RunnerConfig(system="certified_agent", dataset=ds,
                                     experiment="E5-structure", authority=4,
                                     backbone_variant=variant, **base))

        plan.append(RunnerConfig(system="medreason", dataset=ds,
                                 experiment="E5-grounding-only", **base))
        plan.append(RunnerConfig(system="cot", dataset=ds,
                                 experiment="E5-no-backbone", **base))
    return plan


def _fmt(v, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and v != v:
        return "—"
    try:
        return f"{v:.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--datasets", nargs="+", default=["edaic"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-null-samples", type=int, default=12)
    ap.add_argument("--max-input-tokens", type=int, default=8192)
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    from cgr.llm.scorer import HFLabelScorer, NLIEntailmentChecker, ScorerConfig

    nli = None if args.no_nli else NLIEntailmentChecker()
    scorers: dict[str, object] = {}

    def get_scorer(task: str):
        if task not in scorers:
            if scorers:
                import gc

                import torch
                for k in list(scorers):
                    old = scorers.pop(k)
                    for attr in ("model", "tokenizer"):
                        if hasattr(old, attr):
                            delattr(old, attr)
                    del old
                gc.collect()
                torch.cuda.empty_cache()
            scorers[task] = HFLabelScorer(ScorerConfig(
                model_id=args.model, labels=TASK_LABELS[task],
                batch_size=args.batch_size, max_input_tokens=args.max_input_tokens))
        return scorers[task]

    plan = build_plan(args)
    done = completed_runs(args.out)
    before = len(plan)
    plan = [c for c in plan if run_identity(c) not in done]
    if before != len(plan):
        print(f"resuming: skipping {before - len(plan)} ablation run(s) already complete")
    print(f"planned {len(plan)} ablation run(s)\n")
    summaries = []
    for i, cfg in enumerate(plan, 1):
        tag = (f"{cfg.experiment}/{cfg.system}/a{cfg.authority}/r{cfg.max_retries}/"
               f"{cfg.backbone_variant}/{cfg.dataset}")
        print(f"[{i}/{len(plan)}] {tag} ...", flush=True)
        try:
            s = run_experiment(cfg, scorer=get_scorer(DATASET_TASK[cfg.dataset]),
                               nli=nli, out_root=args.out)
            summaries.append(s)
            f = s["faithfulness"]
            print(f"    acc={_fmt(s['accuracy'])} GRF={_fmt(f['grf_mean'])} "
                  f"GTI={_fmt(f['gti_mean'])} inert={_fmt(f['inert_rate'], 2)} "
                  f"viol={_fmt(s['violation_rate'])} "
                  f"retries={_fmt(s['mean_retries'], 2)}", flush=True)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            summaries.append({"failed": True, "config": cfg.__dict__,
                              "error": f"{type(exc).__name__}: {exc}"})

    path = os.path.join(args.out, "ablation_summaries.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
        for s in summaries:
            fh.write(json.dumps(s, default=str) + "\n")
    print(f"\nappended {len(summaries)} row(s) to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
