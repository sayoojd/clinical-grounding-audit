from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.data.loaders import TASK_LABELS
from cgr.eval.runner import DATASET_TASK, RunnerConfig, run_experiment


def run_identity(c) -> tuple:
    if isinstance(c, dict):
        return (c.get("experiment"), c.get("system"), c.get("dataset"),
                c.get("backbone_variant", "canonical"), c.get("seed"),
                c.get("n_examples"), c.get("model_id"),
                c.get("max_input_tokens"))
    return (c.experiment, c.system, c.dataset, c.backbone_variant, c.seed,
            c.n_examples, c.model_id, c.max_input_tokens)


def completed_runs(root: str = "runs") -> set[tuple]:
    done: set[tuple] = set()
    for d in glob.glob(os.path.join(root, "E*__*")):
        try:
            with open(os.path.join(d, "manifest.json"), encoding="utf-8") as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            continue
        if m.get("status") != "ok" or "finished_utc" not in m:
            continue
        done.add(run_identity(m.get("config", {})))
    return done

DEFAULT_MODEL = "Qwen/Qwen3-8B"

E2_SYSTEMS = [
    "zeroshot", "cot", "cot_emotion", "cot_selfconsistency",
    "rag_dense", "kg_rag", "ontology_graphrag", "medreason",
]
E3_SYSTEMS = ["certified_agent"]
E5_SYSTEMS = ["kg_rag", "medreason", "certified_agent"]
E5_VARIANTS = ["shuffled", "corrupted:0.25", "corrupted:0.5", "corrupted:0.75",
               "corrupted:1.0", "undirected", "flat"]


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
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--datasets", nargs="+", default=["edaic", "c_ssrs"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--experiments", nargs="+", default=["E2", "E3"])
    ap.add_argument("--systems", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="backbone variants for E5 (default: the full sweep). "
                         "Pass 'shuffled' alone to resolve the go/no-go gate first.")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-null-samples", type=int, default=12)
    ap.add_argument("--max-input-tokens", type=int, default=8192)
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--thinking", action="store_true",
                    help="enable the model's thinking channel (reasoning-model "
                         "tier); channel is stripped at decode, "
                         "budget auto-bumped; experiment tags get '-think'")
    ap.add_argument("--granularity", choices=["step", "span"], default="step",
                    help="ablation granularity; 'span' adds adjacent-pair "
                         "ablations and per-example grf_span; tags get '-gran'")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--no-skip-existing", action="store_true",
                    help="re-run systems that already have a complete run on disk "
                         "(default: skip them, so a restart resumes rather than "
                         "duplicating — duplicates would be POOLED by the analysis)")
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
                batch_size=args.batch_size, max_input_tokens=args.max_input_tokens,
                enable_thinking=args.thinking,
            ))
        return scorers[task]

    plan: list[RunnerConfig] = []
    for ds in args.datasets:
        task = DATASET_TASK[ds]
        for seed in args.seeds:
            if "E2" in args.experiments:
                for s in (args.systems or E2_SYSTEMS):
                    plan.append(RunnerConfig(
                        system=s, dataset=ds, model_id=args.model, n_examples=args.n,
                        seed=seed, experiment="E2", n_null_samples=args.n_null_samples,
                        use_nli=not args.no_nli, batch_size=args.batch_size,
                        max_input_tokens=args.max_input_tokens))
            if "E3" in args.experiments:
                for s in (args.systems or E3_SYSTEMS):
                    plan.append(RunnerConfig(
                        system=s, dataset=ds, model_id=args.model, n_examples=args.n,
                        seed=seed, experiment="E3", n_null_samples=args.n_null_samples,
                        use_nli=not args.no_nli, batch_size=args.batch_size,
                        max_input_tokens=args.max_input_tokens))
            if "E5" in args.experiments:
                for s in (args.systems or E5_SYSTEMS):
                    for v in (args.variants or E5_VARIANTS):
                        plan.append(RunnerConfig(
                            system=s, dataset=ds, model_id=args.model,
                            n_examples=args.n, seed=seed, experiment="E5",
                            backbone_variant=v, variant_seed=seed,
                            n_null_samples=args.n_null_samples,
                            use_nli=not args.no_nli, batch_size=args.batch_size,
                            max_input_tokens=args.max_input_tokens))

    for c in plan:
        if args.thinking:
            c.experiment += "-think"
        if args.granularity != "step":
            c.granularity = args.granularity
            c.experiment += "-gran"

    if not args.no_skip_existing:
        done = completed_runs(args.out)
        before = len(plan)
        plan = [c for c in plan if run_identity(c) not in done]
        if before != len(plan):
            print(f"resuming: skipping {before - len(plan)} run(s) already complete "
                  f"on disk")

    print(f"planned {len(plan)} run(s)\n")
    summaries = []
    for i, cfg in enumerate(plan, 1):
        tag = f"{cfg.experiment}/{cfg.system}/{cfg.dataset}/{cfg.backbone_variant}/seed{cfg.seed}"
        print(f"[{i}/{len(plan)}] {tag} ...", flush=True)
        try:
            s = run_experiment(cfg, scorer=get_scorer(DATASET_TASK[cfg.dataset]),
                               nli=nli, out_root=args.out)
            summaries.append(s)
            f = s["faithfulness"]
            print(f"    acc={_fmt(s['accuracy'])} mae={_fmt(s['mae_ordinal'])} "
                  f"GRF={_fmt(f['grf_mean'])} GTI={_fmt(f['gti_mean'])} "
                  f"inert={_fmt(f['inert_rate'], 2)} "
                  f"entail={_fmt(f['entailment_rate_mean'])} "
                  f"viol={_fmt(s['violation_rate'])}", flush=True)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            summaries.append({"failed": True, "config": cfg.__dict__,
                              "error": f"{type(exc).__name__}: {exc}"})

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "summaries.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
        for s in summaries:
            fh.write(json.dumps(s, default=str) + "\n")
    print(f"\nappended {len(summaries)} summary row(s) to {path}")
    n_failed = sum(1 for s in summaries if s.get("failed"))
    if n_failed:
        print(f"{n_failed} of {len(summaries)} run(s) FAILED — exiting nonzero")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
