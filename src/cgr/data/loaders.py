from __future__ import annotations

import ast
import csv
import glob
import hashlib
import os
import random
from dataclasses import dataclass, field
from typing import Any, Literal

from ..backbone.spec import CSSRS_ORDER, PHQ8_CUTPOINTS

csv.field_size_limit(10_000_000)

ROOT = os.environ.get(
    "CGR_DATA_ROOT", "data/corpora"
)
TRANSCRIPTS = os.environ.get(
    "CGR_EDAIC_TRANSCRIPTS",
    "data/edaic_transcripts",
)

SEVERITY_LABELS = ["none", "mild", "moderate", "modsevere", "severe"]
SEVERITY_ORDINAL = [0.0, 1.0, 2.0, 3.0, 4.0]
RISK_LABELS = ["none", "low", "moderate", "high"]
RISK_ORDINAL = [0.0, 1.0, 2.0, 3.0]

REDDIT_DERIVED = {"c_ssrs", "dep_severity", "sdcnl", "swmh"}


@dataclass
class Example:
    example_id: str
    text: str
    gold: str
    task: Literal["severity", "risk"]
    dataset: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def input_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def reddit_derived(self) -> bool:
        return self.dataset in REDDIT_DERIVED

    def loggable(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "input_hash": self.input_hash,
            "dataset": self.dataset,
            "task": self.task,
            "gold": self.gold,
            "n_chars": len(self.text),
            "reddit_derived": self.reddit_derived,
            **{k: v for k, v in self.meta.items() if k != "text"},
        }


def phq8_band(score: int) -> str:
    for lo, hi, band in PHQ8_CUTPOINTS:
        if lo <= score <= hi:
            return band.replace("SEV_", "")
    raise ValueError(f"PHQ-8 score {score} outside 0-24")


def load_edaic(
    split: Literal["train", "dev", "test", "all"] = "test",
    max_words: int = 3000,
) -> list[Example]:
    base = f"{ROOT}/wwwedaic_dataset/labels"
    splits = ["train", "dev", "test"] if split == "all" else [split]
    detailed: dict[str, dict[str, str]] = {}
    dp = f"{base}/Detailed_PHQ8_Labels.csv"
    if os.path.exists(dp):
        with open(dp, encoding="utf-8", errors="replace") as fh:
            detailed = {r["Participant_ID"]: r for r in csv.DictReader(fh)}

    out: list[Example] = []
    for sp in splits:
        path = f"{base}/{sp}_split.csv"
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                pid = row["Participant_ID"]
                tpath = f"{TRANSCRIPTS}/{pid}_Transcript.csv"
                if not os.path.exists(tpath):
                    continue
                text = _read_edaic_transcript(tpath, max_words=max_words)
                if not text:
                    continue
                try:
                    score = int(float(row["PHQ_Score"]))
                except (KeyError, ValueError):
                    continue
                meta: dict[str, Any] = {
                    "split": sp,
                    "phq8_total": score,
                    "gender": row.get("Gender", ""),
                    "ptsd_severity": row.get("PTSD Severity", ""),
                }
                if pid in detailed:
                    meta["phq8_items"] = {
                        k: int(float(v)) for k, v in detailed[pid].items()
                        if k.startswith("PHQ_8") and k != "PHQ_8Total" and v != ""
                    }
                out.append(Example(f"edaic-{pid}", text, phq8_band(score),
                                   "severity", "edaic", meta))
    return out


EDAIC_MIN_ASR_CONFIDENCE = 0.5


def _read_edaic_transcript(
    path: str, max_words: int = 3000, min_confidence: float = EDAIC_MIN_ASR_CONFIDENCE
) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return ""
    if not rows:
        return ""
    cols = {c.lower().strip(): c for c in rows[0]}
    txt_col = cols.get("text") or cols.get("value") or list(rows[0])[-1]
    conf_col = cols.get("confidence")

    lines, words = [], 0
    for r in rows:
        t = str(r.get(txt_col, "")).strip()
        if not t or t in ("<sync>", "[syncing]"):
            continue
        if conf_col is not None:
            try:
                if float(r[conf_col]) < min_confidence:
                    continue
            except (KeyError, ValueError):
                pass
        lines.append(t)
        words += len(t.split())
        if words >= max_words:
            break
    return "PARTICIPANT (ASR transcript of a clinical interview):\n" + "\n".join(lines)


def load_c_ssrs(max_words: int = 2500) -> list[Example]:
    path = f"{ROOT}/reddit_c_ssrs/500_Reddit_users_posts_labels.csv"
    label_map = {lab: rs.replace("RISK_", "") for lab, _o, rs in CSSRS_ORDER}
    ordinal_map = {lab: o for lab, o, _rs in CSSRS_ORDER}
    out: list[Example] = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            raw = row.get("Post", "")
            try:
                posts = ast.literal_eval(raw)
                if not isinstance(posts, list):
                    posts = [str(raw)]
            except (ValueError, SyntaxError):
                posts = [str(raw)]
            words, chunks = 0, []
            for i, p in enumerate(posts):
                p = str(p).strip()
                if not p:
                    continue
                chunks.append(f"[POST {i + 1}] {p}")
                words += len(p.split())
                if words >= max_words:
                    break
            text = "\n\n".join(chunks)
            lab = row.get("Label", "").strip()
            if not text or lab not in label_map:
                continue
            out.append(Example(
                f"cssrs-{row['User']}", text, label_map[lab], "risk", "c_ssrs",
                {"cssrs_label": lab, "cssrs_ordinal": ordinal_map[lab],
                 "n_posts": len(posts)},
            ))
    return out


def load_dep_severity(max_words: int = 1200) -> list[Example]:
    path = f"{ROOT}/dep_severity/Reddit_depression_dataset.csv"
    m = {"minimum": "none", "mild": "mild", "moderate": "moderate", "severe": "severe"}
    out: list[Example] = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            lab = row.get("label", "").strip()
            text = " ".join(str(row.get("text", "")).split()[:max_words])
            if lab not in m or not text:
                continue
            out.append(Example(f"depsev-{i}", text, m[lab], "severity", "dep_severity",
                               {"original_label": lab,
                                "label_space_note": "no 'modsevere' band exists in this "
                                                    "corpus; E4 evaluates collapsed"}))
    return out


def load_sdcnl(split: str = "testing-set", max_words: int = 1200) -> list[Example]:
    path = f"{ROOT}/sdcnl/{split}.csv"
    out: list[Example] = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            title = str(row.get("title", "")).strip()
            body = str(row.get("selftext", "")).strip()
            text = " ".join((title + "\n" + body).split()[:max_words])
            v = str(row.get("is_suicide", "")).strip()
            if not text or v == "":
                continue
            try:
                is_suicide = int(float(v))
            except ValueError:
                continue
            out.append(Example(f"sdcnl-{i}", text, "high" if is_suicide else "none",
                               "risk", "sdcnl",
                               {"is_suicide": is_suicide, "binary": True,
                                "binarisation_note": "gold is binary; predictions are "
                                                     "thresholded at moderate"}))
    return out


def stratified_sample(
    examples: list[Example], n: int, seed: int = 0
) -> list[Example]:
    if n >= len(examples):
        return list(examples)
    rng = random.Random(seed)
    by_label: dict[str, list[Example]] = {}
    for e in examples:
        by_label.setdefault(e.gold, []).append(e)
    for v in by_label.values():
        rng.shuffle(v)
    out: list[Example] = []
    labels = sorted(by_label)
    i = 0
    while len(out) < n:
        lab = labels[i % len(labels)]
        if by_label[lab]:
            out.append(by_label[lab].pop())
        elif all(not by_label[l] for l in labels):
            break
        i += 1
    return out


def _load_edaic_all(*a, **kw):
    return load_edaic(split="all", *a, **kw)


def _load_edaic_derivable(*a, **kw):
    from .derivable import load_edaic_derivable
    return load_edaic_derivable(*a, **kw)


def _load_edaic_matched(*a, **kw):
    from .derivable import load_edaic_nonderivable
    return load_edaic_nonderivable(*a, **kw)


LOADERS = {
    "edaic": load_edaic,
    "edaic_derivable": _load_edaic_derivable,
    "edaic_matched": _load_edaic_matched,
    "edaic_all": _load_edaic_all,
    "c_ssrs": load_c_ssrs,
    "dep_severity": load_dep_severity,
    "sdcnl": load_sdcnl,
}

TASK_LABELS = {"severity": SEVERITY_LABELS, "risk": RISK_LABELS}
TASK_ORDINAL = {"severity": SEVERITY_ORDINAL, "risk": RISK_ORDINAL}
