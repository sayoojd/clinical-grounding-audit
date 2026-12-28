# From Grounding to Decision: An Interventional Audit of Knowledge-Guided Mental-Health Systems

Code, the knowledge backbone and the audit records for the paper of the same
title in the IEEE Journal of Biomedical and Health Informatics.

| Path | Contents |
|---|---|
| `src/cgr/` | The systems (certified agent and baselines), the groundedness verifier $g(s)$, the interventional causal load $\hat c(s)$, GRF and GTI, the backbone controls and the certificate |
| `scripts/` | Experiment runner, the reports that write the result tables, the backbone build and the 12-gram check |
| `backbone/` | The guideline-derived backbone $K$: OWL 2, JSON-LD, SNOMED CT mapping table, answer-set rules and build manifest |
| `prompts/` | Versioned prompts |
| `paper/claims.yaml` | Claims ledger (refuted claims are retained) |
| `DECISIONS.md` | Decision log |
| `paper/tables/` | Result tables |
| `records/` | Audit records |

## Audit records

`records/runs.jsonl` lists every run with its configuration (experiment, system,
model, corpus, task, backbone variant, seed, decoding) and its run-level summary.
`records/<run>.jsonl.gz` holds one line per example:

- `input_hash`: SHA-256 of the input text as built by `cgr.data.loaders`;
- `trace_hash`, `label_probs` (in the order of the run's `labels`), `prediction` and `abstained`;
- `steps`: per step, the operation `op`, the groundedness verdict `g`, the causal load `c_hat` and the standardised load `c_z`;
- `grf_span`: GRF under adjacent-pair ablation, for the granularity runs.

`records/E1__a0421c21.results.json` holds the metric validation. Trace text,
example identifiers and gold labels are withheld. Join on `input_hash` with the
corpora obtained from their distributors.

## Setup

Python 3.11 or 3.12.

```bash
pip install -e .          # reports, backbone, checks (CPU)
pip install -e ".[gpu]"   # running the systems
```

## Data

The corpora are not redistributed: E-DAIC (USC ICT academic EULA), the C-SSRS
Reddit, SDCNL and Reddit depression-severity corpora (their research terms), and
MIMIC-III for the optional FHIR demonstration (PhysioNet credentialed access).
Place them under `data/corpora/` or set `CGR_DATA_ROOT`:

```
data/corpora/wwwedaic_dataset/labels/{train,dev,test}_split.csv
data/corpora/wwwedaic_dataset/labels/Detailed_PHQ8_Labels.csv
data/corpora/reddit_c_ssrs/500_Reddit_users_posts_labels.csv
data/corpora/dep_severity/Reddit_depression_dataset.csv
data/corpora/sdcnl/testing-set.csv
```

Extract the E-DAIC transcripts with
`scripts/extract_edaic_transcripts.sh <E-DAIC data dir> data/edaic_transcripts`
(or set `CGR_EDAIC_TRANSCRIPTS`). `CGR_MODELS_DIR`, `CGR_MIMIC_ROOT` and
`CGR_SNOMED_CACHE` set the model cache, the MIMIC-III root and the SNOMED CT
lookup cache.

## Reproducing

Runs are written to `runs/`. Each run's arguments are in `records/runs.jsonl`,
for example:

```bash
python scripts/run_experiments.py --experiments E2 --datasets edaic c_ssrs --model Qwen/Qwen3-8B --n 56 --seeds 0
python scripts/run_experiments.py --experiments E5 --datasets edaic_all --variants shuffled_all placebo --model Qwen/Qwen3-8B
```

The reports read `runs/` and write `paper/tables/`:

```bash
python -m cgr.figures.make_all          # main results, statistical tests, compute, failure taxonomy
python -m cgr.eval.e4_e6_guarantee      # certificate guarantee and abstention
python -m cgr.eval.e1_metric_validation # metric validation on synthetic traces
python scripts/report_placebo.py        # likewise for the other report_*.py scripts
python -m cgr.eval.e10_standards        # HL7 FHIR Provenance demonstration
python scripts/build_backbone.py        # rebuild and re-verify the backbone exports
python scripts/check_no_verbatim.py     # 12-gram check over every file in the repository
```

## Licence

Code: MIT (`LICENSE`). Backbone, result tables and audit records: CC BY 4.0
(`LICENSE-DATA.md`). SNOMED CT identifiers and display terms remain subject to
SNOMED International's licence.

The systems are research prototypes; their outputs must not inform care.
