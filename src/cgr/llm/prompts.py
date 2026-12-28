from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

PROMPTS_DIR = os.environ.get(
    "CGR_PROMPTS_DIR",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts"),
)


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str
    sha256: str

    def format(self, **kw: object) -> str:
        return self.text.format(**kw)


_CACHE: dict[str, Prompt] = {}


def load_prompt(name: str) -> Prompt:
    if name in _CACHE:
        return _CACHE[name]
    path = os.path.abspath(os.path.join(PROMPTS_DIR, f"{name}.txt"))
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    first, _, body = raw.partition("\n")
    if not first.startswith("# version:"):
        raise ValueError(f"{path}: first line must be '# version: vN'")
    version = first.split(":", 1)[1].strip()
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    p = Prompt(name=name, version=version, text=body.lstrip("\n"), sha256=sha)
    _CACHE[name] = p
    return p


def prompt_versions(names: list[str]) -> dict[str, dict[str, str]]:
    return {n: {"version": load_prompt(n).version, "sha256": load_prompt(n).sha256}
            for n in names}
