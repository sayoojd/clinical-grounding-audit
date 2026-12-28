from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.backbone.export import (
    check_owl_consistency,
    export_jsonld,
    export_owl,
    export_snomed_map,
    write_manifest,
)
from cgr.backbone.graph import load_backbone
from cgr.backbone.snomed_client import SnomedClient, SnomedError

CACHE = os.environ.get("CGR_SNOMED_CACHE", "cache/snomed_cache.json")


def main() -> int:
    K = load_backbone()
    report = K.validate()
    print(report.summary())
    for e in report.errors:
        print("  ERROR:", e)
    for w in report.warnings:
        print("  WARN :", w)
    if not report.ok:
        print("\nbackbone structural validation FAILED — refusing to release")
        return 1

    client = SnomedClient(cache_path=CACHE)
    verified: dict[str, dict] = {}
    problems: list[str] = []
    codes = sorted({n.snomed for n in K.nodes.values() if n.snomed})
    print(f"\nverifying {len(codes)} SNOMED CT concepts against {client.endpoint} ...")
    release = None
    for code in codes:
        try:
            c = client.lookup(code)
        except SnomedError as exc:
            problems.append(f"{code}: {exc}")
            continue
        verified[code] = c.as_dict()
        release = release or c.release
        if c.inactive:
            problems.append(f"{code} ({c.display}): INACTIVE in {c.release}")
    curated = {n.snomed: (n.snomed_display or "") for n in K.nodes.values() if n.snomed}
    for code, disp in curated.items():
        v = verified.get(code)
        if v and v["display"].strip().lower() != disp.strip().lower():
            problems.append(f"{code}: curated display {disp!r} != server display {v['display']!r}")

    print(f"  release: {release}")
    if problems:
        print(f"  {len(problems)} problem(s):")
        for p in problems:
            print("   -", p)
    else:
        print("  all concepts active and display-matched")

    owl_path = export_owl(K, "backbone/owl/cgr_backbone.owl")
    jsonld_path = export_jsonld(K, "backbone/jsonld/cgr_backbone.jsonld")
    csv_path = export_snomed_map(K, "backbone/snomed/snomed_map.csv", verified)
    print(f"\nwrote:\n  {owl_path}\n  {jsonld_path}\n  {csv_path}")

    consistent, msg = check_owl_consistency(owl_path)
    print(f"  OWL reasoning: {msg}")

    write_manifest(K, "backbone/manifest.json", {
        "snomed": {
            "endpoint": client.endpoint,
            "release": release,
            "n_codes": len(codes),
            "n_verified": len(verified),
            "problems": problems,
        },
        "owl_reasoner": {"consistent": consistent, "message": msg},
        "artifacts": {"owl": owl_path, "jsonld": jsonld_path, "snomed_map": csv_path,
                      "asp_rules": "backbone/rules.lp"},
    })
    print(f"  backbone/manifest.json  (hash {K.hash()})")
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())
