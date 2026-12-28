from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.eval.analyze import load_all

MIN_USES = 15


def main() -> int:
    views = load_all("runs")
    use: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"entailed": [], "failed": []})
    concept_label: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for v in views:
        if v.variant != "canonical" or v.dataset not in ("edaic", "c_ssrs"):
            continue
        for r in v.records:
            pred = r.get("prediction")
            steps = r.get("trace")
            if pred is None or not isinstance(steps, list):
                continue
            for s in steps:
                if s.get("op") != "MAP_TO_CONCEPT":
                    continue
                concept = str((s.get("args") or {}).get("concept"))
                stratum = ("failed" if s.get("g_reason") == "entailment_failed"
                           else ("entailed" if s.get("g") == 1 else None))
                if stratum is None:
                    continue
                use[concept][stratum].append(pred)
                concept_label[concept][pred] += 1

    print("\n" + "=" * 88)
    print("REASONING-SHORTCUT PROBE (Marconato-style) — concepts that steer "
          "predictions without evidential support")
    print("=" * 88)
    print(f"\n  {'concept':26s} {'n_ent':>6s} {'n_fail':>6s} "
          f"{'P(maj|ent)':>11s} {'P(maj|fail)':>11s} {'suspect':>8s}")

    rows = []
    for concept, strata in sorted(use.items()):
        maj = max(concept_label[concept].items(), key=lambda kv: kv[1])[0]
        ne, nf = len(strata["entailed"]), len(strata["failed"])
        if ne < MIN_USES or nf < MIN_USES:
            continue
        pe = sum(1 for p in strata["entailed"] if p == maj) / ne
        pf = sum(1 for p in strata["failed"] if p == maj) / nf
        suspect = bool(pf >= pe - 0.05 and pf > 0.4)
        rows.append({"concept": concept, "majority_label": maj,
                     "n_entailed": ne, "n_failed": nf,
                     "p_majority_given_entailed": pe,
                     "p_majority_given_failed": pf,
                     "shortcut_suspect": suspect})
        print(f"  {concept:26s} {ne:6d} {nf:6d} {pe:11.3f} {pf:11.3f} "
              f"{'YES' if suspect else '—':>8s}")

    n_sus = sum(1 for r in rows if r["shortcut_suspect"])
    print("\n" + "-" * 88)
    print(f"  {n_sus}/{len(rows)} scoreable concepts are shortcut suspects: their "
          f"label-steering survives NLI failure.")
    print("  Interpretation is deliberately limited: this flags candidates for "
          "inspection, consistent with the")
    print("  randomiser finding (content steers predictions independently of "
          "evidential support); it does not")
    print("  adjudicate concept semantics.")
    print("-" * 88 + "\n")

    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/shortcut_probe.json", "w", encoding="utf-8") as fh:
        json.dump({"min_uses": MIN_USES, "concepts": rows,
                   "n_suspect": n_sus, "n_scoreable": len(rows)}, fh, indent=1)
    print("wrote paper/tables/shortcut_probe.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
