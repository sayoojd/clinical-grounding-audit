#!/usr/bin/env bash
# Usage: scripts/extract_edaic_transcripts.sh <E-DAIC data dir with *_P.tar.gz> <output dir>
set -euo pipefail
SRC="${1:?E-DAIC data directory}"
OUT="${2:-data/edaic_transcripts}"
mkdir -p "$OUT"

extract_one() {
  f="$1"
  base=$(basename "$f" .tar.gz)
  pid=${base%_P}
  target="$OUT/${pid}_Transcript.csv"
  if [ -s "$target" ]; then echo "SKIP $pid"; return; fi
  tmp=$(mktemp -d "$OUT/.tmp_${pid}_XXXX")
  tar -xzf "$f" -C "$tmp" --wildcards --no-anchored '*Transcript.csv' 2>/dev/null || true
  found=$(find "$tmp" -name '*Transcript.csv' | head -1)
  if [ -n "$found" ]; then mv "$found" "$target"; echo "OK $pid"; else echo "FAIL $pid"; fi
  rm -rf "$tmp"
}
export -f extract_one
export SRC OUT

ls "$SRC"/*.tar.gz | xargs -P 6 -I{} bash -c 'extract_one "$@"' _ {}
echo "extracted $(ls "$OUT" | grep -c _Transcript.csv) transcripts into $OUT"
