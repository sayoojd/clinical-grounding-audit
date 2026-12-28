from __future__ import annotations

from ..backbone.spec import PHQ8_ITEMS
from .loaders import Example, load_edaic

_ITEM_META = {col: (nid, label) for nid, label, col, _tgt in PHQ8_ITEMS}


def render_items(items: dict[str, int]) -> str:
    lines = ["PHQ-8 ITEM SCORES (0 = not at all, 1 = several days, "
             "2 = more than half the days, 3 = nearly every day):"]
    for col, (nid, label) in _ITEM_META.items():
        if col in items:
            lines.append(f"  {nid}  {label}: {items[col]}")
    lines.append("")
    lines.append("Apply the PHQ-8 band rule (AX_PHQ8_BAND) to these item scores to "
                 "derive the severity band. The total is NOT given; compute it.")
    return "\n".join(lines)


def load_edaic_derivable(split: str = "all", max_words: int = 3000) -> list[Example]:
    out: list[Example] = []
    for e in load_edaic(split, max_words=max_words):
        items = e.meta.get("phq8_items")
        if not items or len(items) < len(_ITEM_META):
            continue
        total = e.meta.get("phq8_total")
        if total is None or sum(items.values()) != int(total):
            continue
        e2 = Example(
            example_id=e.example_id + "-derivable",
            text=e.text + "\n\n" + render_items(items),
            gold=e.gold,
            task="severity",
            dataset="edaic_derivable",
            meta={**e.meta, "derivable": True, "base_example_id": e.example_id},
        )
        out.append(e2)
    return out


def load_edaic_nonderivable(split: str = "all", max_words: int = 3000) -> list[Example]:
    keep = {e.meta["base_example_id"] for e in load_edaic_derivable(split, max_words)}
    return [e for e in load_edaic(split, max_words=max_words) if e.example_id in keep]
