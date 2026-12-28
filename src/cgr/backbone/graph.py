"""Backbone K with validation, content hash and the backbone controls of Section IV (edge shuffles, full permutation, corruption, undirected and flattened variants, surface-only placebo)."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, replace
from typing import Iterable

import networkx as nx

from .spec import (
    AXIOMS,
    BACKBONE_VERSION,
    CRITERION_A_SYMPTOMS,
    CSSRS_IDEATION_LEVELS,
    CSSRS_ORDER,
    EDGES,
    MANDATORY_SYMPTOMS,
    NODES,
    NODES_BY_ID,
    PHQ8_CUTPOINTS,
    PHQ8_ITEMS,
    PHQ8_MISSING_CRITERION,
    Edge,
    EdgeType,
    Node,
    NodeKind,
)

SAME_TIER_ALLOWED = {
    (NodeKind.SYMPTOM, NodeKind.SYMPTOM),
    (NodeKind.RISK_FACTOR, NodeKind.RISK_FACTOR),
    (NodeKind.RISK_STATE, NodeKind.RISK_STATE),
    (NodeKind.DIAGNOSIS, NodeKind.DIAGNOSIS),
    (NodeKind.EXCLUSION, NodeKind.DIAGNOSIS),
    (NodeKind.CRITERION, NodeKind.DIAGNOSIS),
    (NodeKind.QUALIFIER, NodeKind.DIAGNOSIS),
    (NodeKind.DIAGNOSIS, NodeKind.RISK_STATE),
}

DIRECTIONAL_TYPES = {
    EdgeType.CAUSES,
    EdgeType.EXACERBATES,
    EdgeType.INDICATES_RISK,
    EdgeType.TEMPORAL_PRECEDES,
}

INTENTIONALLY_ISOLATED = {"SEV_none", "RISK_none"}


@dataclass
class ValidationReport:
    ok: bool
    n_nodes: int
    n_edges: int
    errors: list[str]
    warnings: list[str]
    unmapped_nodes: list[str]
    contested_edges: int

    def summary(self) -> str:
        head = "PASS" if self.ok else "FAIL"
        return (f"[{head}] backbone: {self.n_nodes} nodes, {self.n_edges} edges, "
                f"{len(self.errors)} errors, {len(self.warnings)} warnings, "
                f"{len(self.unmapped_nodes)} unmapped, {self.contested_edges} contested")


class Backbone:
    def __init__(
        self,
        nodes: Iterable[Node] | None = None,
        edges: Iterable[Edge] | None = None,
        version: str = BACKBONE_VERSION,
        provenance: str = "canonical",
    ) -> None:
        self.nodes: dict[str, Node] = {n.id: n for n in (nodes if nodes is not None else NODES)}
        self.edges: list[Edge] = list(edges if edges is not None else EDGES)
        self.version = version
        self.provenance = provenance
        self.axioms = list(AXIOMS)
        self._index()

    def _index(self) -> None:
        self._by_type: dict[EdgeType, set[tuple[str, str]]] = {}
        self._out: dict[str, list[Edge]] = {}
        self._in: dict[str, list[Edge]] = {}
        self._pairs: set[tuple[str, str, str]] = set()
        for e in self.edges:
            self._by_type.setdefault(e.type, set()).add((e.src, e.dst))
            self._out.setdefault(e.src, []).append(e)
            self._in.setdefault(e.dst, []).append(e)
            self._pairs.add((e.src, e.dst, e.type.value))

    def has_node(self, node_id: str) -> bool:
        return node_id in self.nodes

    def has_edge(self, src: str, dst: str, edge_type: str | EdgeType) -> bool:
        t = edge_type.value if isinstance(edge_type, EdgeType) else str(edge_type)
        return (src, dst, t) in self._pairs

    def edges_between(self, src: str, dst: str) -> list[Edge]:
        return [e for e in self._out.get(src, []) if e.dst == dst]

    def out_edges(self, src: str) -> list[Edge]:
        return list(self._out.get(src, []))

    def in_edges(self, dst: str) -> list[Edge]:
        return list(self._in.get(dst, []))

    def snomed_of(self, node_id: str) -> str | None:
        n = self.nodes.get(node_id)
        return n.snomed if n else None

    def to_networkx(self, types: set[EdgeType] | None = None) -> nx.MultiDiGraph:
        g = nx.MultiDiGraph()
        for n in self.nodes.values():
            g.add_node(n.id, label=n.label, kind=n.kind.value, tier=n.tier, snomed=n.snomed)
        for e in self.edges:
            if types is None or e.type in types:
                g.add_edge(e.src, e.dst, key=e.type.value, type=e.type.value, source=e.source)
        return g

    def validate(self) -> ValidationReport:
        errors: list[str] = []
        warnings: list[str] = []

        for e in self.edges:
            if e.src not in self.nodes:
                errors.append(f"edge {e.src}->{e.dst} ({e.type.value}): unknown source node")
            if e.dst not in self.nodes:
                errors.append(f"edge {e.src}->{e.dst} ({e.type.value}): unknown target node")

        for e in self.edges:
            if e.src not in self.nodes or e.dst not in self.nodes:
                continue
            s, d = self.nodes[e.src], self.nodes[e.dst]
            if s.tier > d.tier:
                errors.append(
                    f"tier violation: {e.src}(t{s.tier}) -> {e.dst}(t{d.tier}) [{e.type.value}]"
                )
            elif s.tier == d.tier and (s.kind, d.kind) not in SAME_TIER_ALLOWED:
                errors.append(
                    f"unlisted same-tier arc: {e.src}({s.kind.value}) -> {e.dst}({d.kind.value})"
                )

        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        for e in self.edges:
            if e.type in {EdgeType.CAUSES, EdgeType.TEMPORAL_PRECEDES} and e.src in self.nodes:
                g.add_edge(e.src, e.dst)
        if not nx.is_directed_acyclic_graph(g):
            cyc = list(nx.simple_cycles(g))[:3]
            errors.append(f"causal sub-graph is cyclic: {cyc}")

        full = nx.DiGraph()
        full.add_nodes_from(self.nodes)
        full.add_edges_from((e.src, e.dst) for e in self.edges if e.src in self.nodes)
        for sym in CRITERION_A_SYMPTOMS:
            if not nx.has_path(full, sym, "DX_mdd"):
                errors.append(f"Criterion-A symptom {sym} has no path to DX_mdd")

        for nid, _lab, _col, tgt in PHQ8_ITEMS:
            if not self.has_edge(nid, tgt, EdgeType.MEASURES):
                errors.append(f"PHQ-8 item {nid} does not MEASURE its target {tgt}")

        seen: set[tuple[str, str, str]] = set()
        for e in self.edges:
            key = (e.src, e.dst, e.type.value)
            if key in seen:
                warnings.append(f"duplicate edge {key}")
            seen.add(key)

        for nid in self.nodes:
            if nid in INTENTIONALLY_ISOLATED:
                continue
            if not self._out.get(nid) and not self._in.get(nid):
                warnings.append(f"isolated node {nid}")

        unmapped = sorted(n.id for n in self.nodes.values() if n.snomed is None)
        contested = sum(1 for e in self.edges if e.contested)
        return ValidationReport(
            ok=not errors,
            n_nodes=len(self.nodes),
            n_edges=len(self.edges),
            errors=errors,
            warnings=warnings,
            unmapped_nodes=unmapped,
            contested_edges=contested,
        )

    def hash(self) -> str:
        payload = {
            "version": self.version,
            "nodes": sorted(
                [n.id, n.label, n.kind.value, n.snomed or "", n.tier] for n in self.nodes.values()
            ),
            "edges": sorted([e.src, e.dst, e.type.value, e.source] for e in self.edges),
            "axioms": sorted([a.id, a.statement] for a in self.axioms),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def shuffled_all(self, seed: int) -> "Backbone":
        rng = random.Random(seed)
        by_type: dict[EdgeType, list[Edge]] = {}
        for e in self.edges:
            by_type.setdefault(e.type, []).append(e)

        out: list[Edge] = []
        for etype, group in by_type.items():
            pairs = [(e.src, e.dst) for e in group]
            existing = set(pairs)
            for _ in range(20 * len(pairs)):
                if len(pairs) < 2:
                    break
                i, j = rng.randrange(len(pairs)), rng.randrange(len(pairs))
                if i == j:
                    continue
                (a, b), (c, d) = pairs[i], pairs[j]
                if len({a, b, c, d}) < 4:
                    continue
                if (a, d) in existing or (c, b) in existing:
                    continue
                existing.discard((a, b))
                existing.discard((c, d))
                pairs[i], pairs[j] = (a, d), (c, b)
                existing.add((a, d))
                existing.add((c, b))
            for (s, d), orig in zip(pairs, group):
                out.append(replace(orig, src=s, dst=d, source=f"SHUFFLED_ALL({seed})"))

        return Backbone(
            nodes=list(self.nodes.values()),
            edges=out,
            version=f"{self.version}+shuffled_all(seed={seed})",
            provenance=f"shuffled_all:seed={seed}",
        )

    SOURCE_FAMILIES = {
        "dsm": ("DSM-5", "PHQ-8"),
        "snomed": ("SNOMED CT",),
        "cssrs": ("C-SSRS", "Suicide-risk"),
    }

    def restricted(self, family: str) -> "Backbone":
        prefixes = self.SOURCE_FAMILIES.get(family)
        if not prefixes:
            raise ValueError(f"unknown source family {family!r} "
                             f"(known: {sorted(self.SOURCE_FAMILIES)})")
        kept = [e for e in self.edges
                if any((e.source or "").startswith(p) for p in prefixes)]
        return Backbone(
            nodes=list(self.nodes.values()),
            edges=kept,
            version=f"{self.version}+source({family})",
            provenance=f"source:{family}",
        )

    def placebo(self, seed: int) -> "Backbone":
        K2 = Backbone(
            nodes=list(self.nodes.values()),
            edges=list(self.edges),
            version=f"{self.version}+placebo(seed={seed})",
            provenance=f"placebo:seed={seed}",
        )
        K2.placebo_render_seed = seed
        return K2

    def shuffled(self, seed: int) -> "Backbone":
        rng = random.Random(seed)
        directional = [e for e in self.edges if e.type in DIRECTIONAL_TYPES]
        other = [e for e in self.edges if e.type not in DIRECTIONAL_TYPES]

        by_type: dict[EdgeType, list[Edge]] = {}
        for e in directional:
            by_type.setdefault(e.type, []).append(e)

        new_directional: list[Edge] = []
        for etype, group in by_type.items():
            pairs = [(e.src, e.dst) for e in group]
            existing = set(pairs)
            n_swaps = 20 * len(pairs)
            for _ in range(n_swaps):
                if len(pairs) < 2:
                    break
                i, j = rng.randrange(len(pairs)), rng.randrange(len(pairs))
                if i == j:
                    continue
                (a, b), (c, d) = pairs[i], pairs[j]
                if len({a, b, c, d}) < 4:
                    continue
                if (a, d) in existing or (c, b) in existing:
                    continue
                existing.discard((a, b))
                existing.discard((c, d))
                pairs[i], pairs[j] = (a, d), (c, b)
                existing.add((a, d))
                existing.add((c, b))
            for (s, d), orig in zip(pairs, group):
                new_directional.append(replace(orig, src=s, dst=d, source=f"SHUFFLED({seed})"))

        return Backbone(
            nodes=list(self.nodes.values()),
            edges=other + new_directional,
            version=f"{self.version}+shuffled(seed={seed})",
            provenance=f"shuffled:seed={seed}",
        )

    def corrupted(self, p: float, seed: int, all_types: bool = False) -> "Backbone":
        if not 0.0 <= p <= 1.0:
            raise ValueError("corruption fraction must be in [0, 1]")
        rng = random.Random(seed)
        node_ids = sorted(self.nodes)
        out: list[Edge] = []
        tag = "CORRUPTED_ALL" if all_types else "CORRUPTED"
        for e in self.edges:
            eligible = all_types or e.type in DIRECTIONAL_TYPES
            if not eligible or rng.random() >= p:
                out.append(e)
                continue
            for _ in range(50):
                s, d = rng.choice(node_ids), rng.choice(node_ids)
                if s != d and not self.has_edge(s, d, e.type):
                    out.append(replace(e, src=s, dst=d, source=f"{tag}(p={p},seed={seed})"))
                    break
            else:
                out.append(e)
        suffix = "corrupted_all" if all_types else "corrupted"
        return Backbone(
            nodes=list(self.nodes.values()),
            edges=out,
            version=f"{self.version}+{suffix}(p={p},seed={seed})",
            provenance=f"{suffix}:p={p}:seed={seed}",
        )

    def as_undirected(self) -> "Backbone":
        extra = [
            replace(e, src=e.dst, dst=e.src, source=f"{e.source}|REVERSED")
            for e in self.edges
            if e.type in DIRECTIONAL_TYPES and not self.has_edge(e.dst, e.src, e.type)
        ]
        return Backbone(list(self.nodes.values()), self.edges + extra,
                        version=f"{self.version}+undirected", provenance="undirected")

    def as_flat_ontology(self) -> "Backbone":
        flat = [replace(e, type=EdgeType.CRITERION_OF, source=f"{e.source}|FLATTENED")
                for e in self.edges]
        return Backbone(list(self.nodes.values()), flat,
                        version=f"{self.version}+flat", provenance="flat_ontology")

    def restricted_to_sources(self, keep: set[str]) -> "Backbone":
        kept = [e for e in self.edges if any(k in e.source for k in keep)]
        return Backbone(list(self.nodes.values()), kept,
                        version=f"{self.version}+sources({'+'.join(sorted(keep))})",
                        provenance=f"sources:{sorted(keep)}")


def load_backbone() -> Backbone:
    return Backbone()
