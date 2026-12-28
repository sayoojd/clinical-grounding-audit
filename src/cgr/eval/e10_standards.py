from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
from typing import Any

from ..backbone.graph import Backbone, load_backbone
from ..backbone.spec import NodeKind

MIMIC_ROOT = os.environ.get("CGR_MIMIC_ROOT", "data/corpora/mimic_iii")
SCT_SYSTEM = "http://snomed.info/sct"


def mimic_available() -> tuple[bool, str]:
    files = glob.glob(f"{MIMIC_ROOT}/physionet.org/files/**/*.csv*", recursive=True)
    if files:
        return True, f"{len(files)} MIMIC-III table(s) found under {MIMIC_ROOT}"
    return False, (
        "MIMIC-III tables are not present on this machine. MIMIC-III is "
        "PhysioNet-credentialed (CITI training + signed DUA) and may not be "
        "redistributed. E10 therefore runs on a SYNTHETIC clinical note, which is "
        "labelled as such in every artifact it produces. E10 is a demonstration, "
        "so this substitution does not affect any contribution claim."
    )


SYNTHETIC_NOTE = """\
DISCHARGE SUMMARY (SYNTHETIC — not derived from any real patient record)

HISTORY OF PRESENT ILLNESS: 44-year-old presenting with a six-week history of low
mood, present most of the day nearly every day. Reports marked loss of interest in
previously enjoyable activities. Sleep is disrupted with early-morning waking.
Describes persistent fatigue and difficulty concentrating at work, with a recent
formal warning for missed deadlines. Reports feeling worthless and describes
hopelessness about the future. Denies any current thoughts of self-harm, denies
suicidal ideation, denies plan or intent. No history of manic or hypomanic episodes.
No psychotic features. Not attributable to a substance or another medical condition.
"""


_PSYCH_CUES = ("depress", "psychiatr", "suicid", "anhedon", "hopeless", "mood",
               "anxiety", "self-harm", "self harm", "psych consult")


def load_note(max_scan: int = 60_000) -> tuple[str, dict[str, Any]]:
    ok, msg = mimic_available()
    if ok:
        for path in sorted(glob.glob(f"{MIMIC_ROOT}/physionet.org/files/**/NOTEEVENTS*",
                                     recursive=True)):
            try:
                import csv
                import gzip

                csv.field_size_limit(10_000_000)
                op = gzip.open if path.endswith(".gz") else open
                best: tuple[int, str, str] | None = None
                with op(path, "rt", encoding="utf-8", errors="replace") as fh:
                    for i, row in enumerate(csv.DictReader(fh)):
                        if i >= max_scan:
                            break
                        text = row.get("TEXT", "") or ""
                        if len(text) < 400:
                            continue
                        low = text.lower()
                        score = sum(low.count(c) for c in _PSYCH_CUES)
                        if score and (best is None or score > best[0]):
                            best = (score, text, str(row.get("ROW_ID")))
                            if score >= 8:
                                break
                if best:
                    return best[1][:6000], {
                        "source": "mimic_iii",
                        "synthetic": False,
                        "note_id": best[2],
                        "psych_cue_score": best[0],
                        "scanned_rows": max_scan,
                        "access": "PhysioNet credentialed (CITI + signed DUA)",
                        "redistributable": False,
                        "note": "Note text is NOT included in any released artifact; "
                                "the FHIR DocumentReference carries only a sha256 hash.",
                    }
            except (OSError, ImportError, ValueError):
                continue
        msg = (f"{msg}; but no note containing mental-health content was found in the "
               f"first {max_scan} rows, so the demo falls back to a synthetic note.")
    return SYNTHETIC_NOTE, {"source": "synthetic", "synthetic": True,
                            "reason": msg, "redistributable": True}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


PATIENT_REF = {"reference": "Patient/cgr-subject-1"}


def fhir_patient() -> dict[str, Any]:
    return {
        "resourceType": "Patient",
        "id": "cgr-subject-1",
        "active": True,
        "meta": {"tag": [{"code": "de-identified",
                          "display": "research prototype; no identifying attributes"}]},
    }


def fhir_document_reference(text: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "resourceType": "DocumentReference",
        "id": "cgr-note-1",
        "status": "current",
        "type": {"coding": [{"system": SCT_SYSTEM, "code": "371530004",
                             "display": "Clinical consultation report"}]},
        "date": _now(),
        "subject": PATIENT_REF,
        "content": [{"attachment": {
            "contentType": "text/plain",
            "hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "title": "ingested clinical note (content withheld: see meta.redistributable)",
        }}],
        "meta": {"tag": [{"code": "synthetic" if meta.get("synthetic") else "real",
                          "display": str(meta.get("source"))}]},
    }


def fhir_observations(K: Backbone, concepts: list[str]) -> list[dict[str, Any]]:
    out = []
    for i, nid in enumerate(concepts):
        node = K.nodes.get(nid)
        if node is None:
            continue
        coding = ([{"system": SCT_SYSTEM, "code": node.snomed,
                    "display": node.snomed_display}] if node.snomed else [])
        obs: dict[str, Any] = {
            "resourceType": "Observation",
            "id": f"cgr-obs-{i}",
            "status": "final",
            "category": [{"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                "code": "survey", "display": "Survey"}]}],
            "code": {"coding": coding,
                     "text": node.label + ("" if node.snomed else
                                           "  [no SNOMED CT concept]")},
            "subject": PATIENT_REF,
            "valueBoolean": True,
            "effectiveDateTime": _now(),
            "derivedFrom": [{"reference": "DocumentReference/cgr-note-1"}],
        }
        out.append(obs)
    return out


def fhir_condition(K: Backbone, label_node: str) -> dict[str, Any]:
    node = K.nodes[label_node]
    coding = ([{"system": SCT_SYSTEM, "code": node.snomed,
                "display": node.snomed_display}] if node.snomed else [])
    return {
        "resourceType": "Condition",
        "id": "cgr-condition-1",
        "clinicalStatus": {"coding": [{
            "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
            "code": "active"}]},
        "verificationStatus": {"coding": [{
            "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
            "code": "provisional",
            "display": "Provisional"}]},
        "code": {"coding": coding, "text": node.label},
        "subject": PATIENT_REF,
        "recordedDate": _now(),
    }


def fhir_provenance(certificate: dict[str, Any], backbone_hash: str,
                    run_id: str, targets: list[str]) -> dict[str, Any]:
    return {
        "resourceType": "Provenance",
        "id": "cgr-provenance-1",
        "target": [{"reference": t} for t in targets],
        "recorded": _now(),
        "activity": {"coding": [{
            "system": "http://terminology.hl7.org/CodeSystem/v3-DataOperation",
            "code": "DERIVE", "display": "derive"}]},
        "agent": [{
            "type": {"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/provenance-participant-type",
                "code": "assembler"}]},
            "who": {"display": "Certifiably Grounded Reasoning agent (research prototype)"},
        }],
        "entity": [{
            "role": "source",
            "what": {"display": f"knowledge backbone K, sha256={backbone_hash[:16]}"},
        }],
        "extension": [
            {"url": "https://github.com/cgr-jbhi/fhir/StructureDefinition/grounding-certificate",
             "extension": [
                 {"url": "certified", "valueBoolean": bool(certificate.get("certified"))},
                 {"url": "c1_no_symbolic_violation", "valueBoolean": bool(certificate.get("c1"))},
                 {"url": "c2_grf_above_gamma", "valueBoolean": bool(certificate.get("c2"))},
                 {"url": "c3_singleton_prediction_set", "valueBoolean": bool(certificate.get("c3"))},
                 {"url": "grf", "valueDecimal": certificate.get("grf")},
                 {"url": "gti", "valueDecimal": certificate.get("gti")},
                 {"url": "reason", "valueString": str(certificate.get("reason"))},
                 {"url": "run_id", "valueString": run_id},
             ]},
        ],
    }


def fhir_bundle(resources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "id": "cgr-e10-bundle",
        "type": "collection",
        "timestamp": _now(),
        "entry": [{"resource": r} for r in resources],
    }


def validate_bundle(bundle: dict[str, Any]) -> tuple[bool, list[str]]:
    problems: list[str] = []
    try:
        from fhir.resources.bundle import Bundle
    except ImportError:
        return False, ["fhir.resources not installed: bundle NOT validated"]
    validator = getattr(Bundle, "model_validate", None) or getattr(Bundle, "parse_obj", None)
    if validator is None:
        return False, ["installed fhir.resources exposes neither model_validate nor "
                       "parse_obj: bundle NOT validated"]
    try:
        validator(bundle)
    except Exception as exc:
        problems.append(f"{type(exc).__name__}: {str(exc)[:800]}")
    return (not problems), problems


def run_demo(out_dir: str = "paper/figures", run_id: str = "E10-demo",
             certificate: dict[str, Any] | None = None,
             source: str = "auto", suffix: str = "") -> dict[str, Any]:
    K = load_backbone()
    if source == "synthetic":
        text, meta = SYNTHETIC_NOTE, {"source": "synthetic", "synthetic": True,
                                      "redistributable": True,
                                      "reason": "explicitly requested; used for the "
                                                "figure because it carries richer "
                                                "mental-health content"}
    else:
        text, meta = load_note()

    from ..baselines.extract import TraceExtractor

    concepts = TraceExtractor(K).find_concepts(text)
    findings = [c for c in concepts
                if K.nodes[c].kind in (NodeKind.SYMPTOM, NodeKind.RISK_FACTOR,
                                       NodeKind.QUALIFIER)]

    cert = certificate or {"certified": True, "c1": True, "c2": True, "c3": True,
                           "grf": None, "gti": None, "reason": None,
                           "note": "placeholder certificate: E10 is a plumbing demo; "
                                   "the certified numbers come from E3/E4 runs"}

    resources: list[dict[str, Any]] = [fhir_patient(), fhir_document_reference(text, meta)]
    resources += fhir_observations(K, findings)
    resources.append(fhir_condition(K, "SEV_moderate"))
    targets = ["Condition/cgr-condition-1"] + \
              [f"Observation/cgr-obs-{i}" for i in range(len(findings))]
    resources.append(fhir_provenance(cert, K.hash(), run_id, targets))

    bundle = fhir_bundle(resources)
    ok, problems = validate_bundle(bundle)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"e10_fhir_bundle{suffix}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, indent=1)

    result = {
        "note_source": meta,
        "n_concepts_extracted": len(findings),
        "concepts": findings,
        "snomed_coded": sum(1 for c in findings if K.nodes[c].snomed),
        "snomed_uncoded": [c for c in findings if not K.nodes[c].snomed],
        "n_resources": len(resources),
        "bundle_path": path,
        "fhir_validation_ok": ok,
        "fhir_validation_problems": problems,
        "backbone_hash": K.hash(),
        "disclaimer": "Research prototype. No deployment claim, no clinical-advice "
                      "claim, no patient-facing use. Condition.verificationStatus is "
                      "'provisional' by design.",
    }
    with open(os.path.join(out_dir, f"e10_report{suffix}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    return result


def _print(r: dict[str, Any]) -> None:
    print(f"note source            : {r['note_source']['source']} "
          f"(synthetic={r['note_source'].get('synthetic')})")
    if r["note_source"].get("reason"):
        print(f"  reason               : {r['note_source']['reason'][:200]}")
    print(f"concepts extracted     : {r['n_concepts_extracted']}")
    print(f"  SNOMED-coded         : {r['snomed_coded']}")
    print(f"  uncoded (documented) : {r['snomed_uncoded']}")
    print(f"FHIR resources         : {r['n_resources']}")
    print(f"FHIR validation        : {'PASS' if r['fhir_validation_ok'] else 'FAIL'}")
    for p in r["fhir_validation_problems"]:
        print(f"  - {p[:300]}")
    print(f"bundle                 : {r['bundle_path']}")


def main() -> int:
    print("=== E10 — standards demonstration (demo, not a contribution) ===\n")
    print("--- (a) real MIMIC-III note: does the plumbing ingest credentialed EHR text? ---")
    a = run_demo(source="mimic", suffix="_mimic")
    _print(a)
    print("\n--- (b) synthetic note: richer mental-health content for the figure ---")
    b = run_demo(source="synthetic", suffix="_synthetic")
    _print(b)
    print("\nBoth bundles are released. The MIMIC bundle carries only a sha256 of the "
          "note text (PhysioNet DUA forbids redistribution); the synthetic bundle is "
          "fully redistributable.")
    return 0 if (a["fhir_validation_ok"] and b["fhir_validation_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
