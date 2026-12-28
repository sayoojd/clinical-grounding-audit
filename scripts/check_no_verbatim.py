"""12-gram check (Section VI-C): no verbatim corpus text in any released file."""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import gzip
import os
import re
import sys

csv.field_size_limit(10_000_000)

ROOT = os.environ.get("CGR_DATA_ROOT", "data/corpora")
TRANSCRIPTS = os.environ.get("CGR_EDAIC_TRANSCRIPTS", "data/edaic_transcripts")
NGRAM = 12
REDDIT = [
    ("reddit_c_ssrs/500_Reddit_users_posts_labels.csv", ("Post",), True),
    ("dep_severity/Reddit_depression_dataset.csv", ("text",), False),
    ("sdcnl/*.csv", ("title", "selftext"), False),
]


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", str(text).lower()).split()


def corpus_texts():
    for pattern, cols, is_list in REDDIT:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
            with open(path, encoding="utf-8", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    for col in cols:
                        raw = row.get(col) or ""
                        if is_list:
                            try:
                                items = ast.literal_eval(raw)
                            except (ValueError, SyntaxError):
                                items = [raw]
                            yield from (str(x) for x in (items if isinstance(items, list) else [raw]))
                        else:
                            yield raw
    for path in sorted(glob.glob(os.path.join(TRANSCRIPTS, "*_Transcript.csv"))):
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            cols = {c.lower().strip(): c for c in rows[0]}
            col = cols.get("text") or cols.get("value") or list(rows[0])[-1]
            yield " ".join(str(r.get(col, "")) for r in rows)


def build_index() -> tuple[set[int], int]:
    grams: set[int] = set()
    n = 0
    for text in corpus_texts():
        w = words(text)
        for i in range(0, max(0, len(w) - NGRAM + 1), 3):
            grams.add(hash(" ".join(w[i:i + NGRAM])))
        n += 1
    return grams, n


def released_files(repo: str) -> list[str]:
    out = []
    for base, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d != ".git"]
        out.extend(os.path.join(base, f) for f in files)
    return sorted(out)


def read_text(path: str) -> str:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(__file__), ".."))
    args = ap.parse_args()

    grams, n_texts = build_index()
    if not grams:
        print(f"no corpus text found under {ROOT} or {TRANSCRIPTS}; nothing was checked")
        return 2
    print(f"indexed {n_texts} corpus texts ({len(grams)} {NGRAM}-grams)")

    files = released_files(os.path.abspath(args.repo))
    hits = []
    for path in files:
        w = words(read_text(path))
        for i in range(max(0, len(w) - NGRAM + 1)):
            if hash(" ".join(w[i:i + NGRAM])) in grams:
                hits.append((path, " ".join(w[i:i + NGRAM])))
                break
    if hits:
        for path, gram in hits:
            print(f"FAIL {os.path.relpath(path, args.repo)}: {gram[:100]!r}")
        return 1
    print(f"PASS: no {NGRAM}-gram of corpus text in any of {len(files)} released files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
