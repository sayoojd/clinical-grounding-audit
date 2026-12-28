from __future__ import annotations

import csv
import datetime as dt
import json
import os
from typing import Any

from owlready2 import (
    AnnotationProperty,
    ObjectProperty,
    Thing,
    get_ontology,
    sync_reasoner_pellet,
)

from .graph import Backbone
from .spec import (
    AXIOMS,
    CSSRS_IDEATION_LEVELS,
    CSSRS_ORDER,
    PHQ8_BINARY_THRESHOLD,
    PHQ8_CUTPOINTS,
    PHQ8_ITEMS,
    PHQ8_MISSING_CRITERION,
    TIERS,
    EdgeType,
)

BASE_IRI = "https://github.com/cgr-jbhi/backbone/cgr#"
SCT_IRI = "http://snomed.info/id/"


def export_owl(K: Backbone, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    onto = get_ontology(BASE_IRI)

    with onto:
        class BackboneConcept(Thing):
            pass

        class snomedCode(AnnotationProperty):
            pass

        class snomedDisplay(AnnotationProperty):
            pass

        class snomedNote(AnnotationProperty):
            pass

        class backboneTier(AnnotationProperty):
            pass

        class backboneKind(AnnotationProperty):
            pass

        class edgeSource(AnnotationProperty):
            pass

        class contested(AnnotationProperty):
            pass

        class definitionText(AnnotationProperty):
            pass

        props: dict[str, Any] = {}
        for et in EdgeType:
            props[et.value] = type(et.value, (ObjectProperty,), {"namespace": onto})

        from owlready2 import TransitiveProperty

        props[EdgeType.TEMPORAL_PRECEDES.value].is_a.append(TransitiveProperty)

        classes: dict[str, Any] = {}
        for n in K.nodes.values():
            cls = type(n.id, (BackboneConcept,), {"namespace": onto})
            cls.label = [n.label]
            cls.backboneTier = [str(n.tier)]
            cls.backboneKind = [n.kind.value]
            if n.definition:
                cls.definitionText = [n.definition]
            if n.snomed:
                cls.snomedCode = [n.snomed]
                cls.snomedDisplay = [n.snomed_display or ""]
                cls.seeAlso = [f"{SCT_IRI}{n.snomed}"]
            if n.snomed_note:
                cls.snomedNote = [n.snomed_note]
            classes[n.id] = cls

        for e in K.edges:
            if e.src not in classes or e.dst not in classes:
                continue
            prop = props[e.type.value]
            classes[e.src].is_a.append(prop.some(classes[e.dst]))

        from owlready2 import AllDisjoint

        for e in K.edges:
            if e.type is EdgeType.CONTRAINDICATES and e.src in classes and e.dst in classes:
                AllDisjoint([classes[e.src], classes[e.dst]])

    onto.save(file=path, format="rdfxml")
    return path


def check_owl_consistency(path: str) -> tuple[bool, str]:
    try:
        onto = get_ontology(path).load()
        with onto:
            sync_reasoner_pellet(infer_property_values=False, debug=0)
        return True, "consistent (Pellet)"
    except Exception as exc:
        return False, f"reasoner unavailable or ontology inconsistent: {type(exc).__name__}: {exc}"


def export_jsonld(K: Backbone, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    context = {
        "@vocab": BASE_IRI,
        "sct": SCT_IRI,
        "id": "@id",
        "type": "@type",
        "label": "http://www.w3.org/2000/01/rdf-schema#label",
        **{et.value: {"@type": "@id"} for et in EdgeType},
    }
    graph: list[dict[str, Any]] = []
    for n in K.nodes.values():
        obj: dict[str, Any] = {
            "id": f"{BASE_IRI}{n.id}",
            "type": f"{BASE_IRI}{n.kind.value}",
            "label": n.label,
            "tier": n.tier,
            "definition": n.definition,
        }
        if n.snomed:
            obj["snomed"] = {"code": n.snomed, "display": n.snomed_display, "id": f"sct:{n.snomed}"}
        else:
            obj["snomed"] = None
            obj["snomedNote"] = n.snomed_note
        for e in K.out_edges(n.id):
            obj.setdefault(e.type.value, []).append(f"{BASE_IRI}{e.dst}")
        graph.append(obj)

    doc = {
        "@context": context,
        "@id": f"{BASE_IRI}K",
        "version": K.version,
        "hash": K.hash(),
        "provenance": K.provenance,
        "tiers": TIERS,
        "edges": [
            {"src": e.src, "dst": e.dst, "type": e.type.value, "source": e.source,
             "contested": e.contested, "note": e.note}
            for e in K.edges
        ],
        "axioms": [
            {"id": a.id, "statement": a.statement, "source": a.source, "asp": a.asp_predicate}
            for a in AXIOMS
        ],
        "instruments": {
            "phq8": {
                "items": [
                    {"node": nid, "label": lab, "edaic_column": col, "measures": tgt}
                    for nid, lab, col, tgt in PHQ8_ITEMS
                ],
                "cutpoints": [{"low": lo, "high": hi, "band": b} for lo, hi, b in PHQ8_CUTPOINTS],
                "binary_threshold": PHQ8_BINARY_THRESHOLD,
                "missing_criterion": PHQ8_MISSING_CRITERION,
            },
            "cssrs": {
                "corpus_labels": [
                    {"label": lab, "ordinal": o, "risk_state": rs} for lab, o, rs in CSSRS_ORDER
                ],
                "ideation_levels": [
                    {"level": lvl, "node": node} for lvl, node in CSSRS_IDEATION_LEVELS
                ],
            },
        },
        "@graph": graph,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    return path


def export_snomed_map(K: Backbone, path: str, verified: dict[str, dict] | None = None) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "node_id", "node_label", "node_kind", "tier", "snomed_code",
            "snomed_display_curated", "snomed_display_server", "snomed_fsn",
            "snomed_inactive", "snomed_release", "verification_status", "note",
        ])
        for n in sorted(K.nodes.values(), key=lambda x: (x.tier, x.id)):
            v = (verified or {}).get(n.snomed or "", {})
            if n.snomed is None:
                status = "no_acceptable_match"
            elif not v:
                status = "not_verified"
            elif v.get("inactive"):
                status = "INACTIVE_ON_SERVER"
            elif v.get("display", "").strip().lower() != (n.snomed_display or "").strip().lower():
                status = "display_mismatch"
            else:
                status = "verified"
            w.writerow([
                n.id, n.label, n.kind.value, n.tier, n.snomed or "",
                n.snomed_display or "", v.get("display", ""), v.get("fsn", ""),
                v.get("inactive", ""), v.get("release", ""), status, n.snomed_note,
            ])
    return path


def write_manifest(K: Backbone, path: str, extra: dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    report = K.validate()
    manifest = {
        "backbone_version": K.version,
        "backbone_hash": K.hash(),
        "provenance": K.provenance,
        "built_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "n_nodes": report.n_nodes,
        "n_edges": report.n_edges,
        "n_axioms": len(AXIOMS),
        "validation": {
            "ok": report.ok,
            "errors": report.errors,
            "warnings": report.warnings,
            "unmapped_nodes": report.unmapped_nodes,
            "contested_edges": report.contested_edges,
        },
        **extra,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return path
