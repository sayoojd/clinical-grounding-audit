from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable

RUNS_DIR = os.environ.get("CGR_RUNS_DIR", "runs")


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        )
        return bool(out.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return True


def config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def hash_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True,
        )
        gpus = [line.strip() for line in out.strip().splitlines() if line.strip()]
        return {"gpus": gpus, "n": len(gpus),
                "visible": os.environ.get("CUDA_VISIBLE_DEVICES", "all")}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"gpus": [], "n": 0, "visible": os.environ.get("CUDA_VISIBLE_DEVICES", "")}


@dataclass
class Run:
    experiment: str
    config: dict[str, Any]
    seed: int = 42
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    root: str = RUNS_DIR

    def __post_init__(self) -> None:
        self.dir = os.path.join(self.root, f"{self.experiment}__{self.run_id[:8]}")
        if os.path.exists(self.dir):
            raise FileExistsError(f"runs/ is append-only; {self.dir} already exists")
        os.makedirs(self.dir)
        self._records = open(os.path.join(self.dir, "records.jsonl"), "a", encoding="utf-8")
        self._t0 = dt.datetime.now(dt.timezone.utc)
        self._cost = {"input_tokens": 0, "output_tokens": 0, "usd": 0.0,
                      "forward_passes": 0, "wall_clock_s": 0.0}
        self._manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "config_hash": config_hash(self.config),
            "config": self.config,
            "seed": self.seed,
            "timestamp_utc": self._t0.isoformat(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "hardware": gpu_info(),
        }
        self._write_manifest()

    def set(self, key: str, value: Any) -> None:
        self._manifest[key] = value
        self._write_manifest()

    def _write_manifest(self) -> None:
        path = os.path.join(self.dir, "manifest.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._manifest, fh, indent=1, default=str)
        os.replace(tmp, path)

    def record(self, obj: dict[str, Any]) -> None:
        obj = dict(obj)
        obj.setdefault("run_id", self.run_id)
        self._records.write(json.dumps(obj, default=str) + "\n")
        self._records.flush()

    def add_cost(self, **kw: Any) -> None:
        for k, v in kw.items():
            self._cost[k] = self._cost.get(k, 0) + v

    def artifact(self, name: str, obj: Any) -> str:
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        with open(path, "w", encoding="utf-8") as fh:
            if isinstance(obj, str):
                fh.write(obj)
            else:
                json.dump(obj, fh, indent=1, default=str)
        return path

    def finish(self, status: str = "ok", note: str = "") -> str:
        self._cost["wall_clock_s"] = (
            dt.datetime.now(dt.timezone.utc) - self._t0
        ).total_seconds()
        self._manifest["cost"] = self._cost
        self._manifest["status"] = status
        self._manifest["note"] = note
        self._manifest["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        self._write_manifest()
        self._records.close()
        return self.dir

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finish("ok" if exc_type is None else "failed",
                    "" if exc_type is None else f"{exc_type.__name__}: {exc}")
        return False


def load_run(run_dir: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    records: list[dict[str, Any]] = []
    rp = os.path.join(run_dir, "records.jsonl")
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as fh:
            records = [json.loads(line) for line in fh if line.strip()]
    return manifest, records


def find_runs(experiment: str | None = None, root: str = RUNS_DIR) -> list[str]:
    if not os.path.isdir(root):
        return []
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "manifest.json")):
            if experiment is None or name.startswith(experiment + "__"):
                out.append(d)
    return out
