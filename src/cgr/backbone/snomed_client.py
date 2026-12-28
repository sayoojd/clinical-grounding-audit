from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Any

SCT_SYSTEM = "http://snomed.info/sct"
DEFAULT_ENDPOINT = "https://tx.fhir.org/r4"
SCT_CLINICAL_FINDING = "404684003"
SCT_DISORDER = "64572001"
SCT_PROCEDURE = "71388002"
SCT_EVENT = "272379006"
SCT_SITUATION = "243796009"
SCT_OBSERVABLE = "363787002"


@dataclass(frozen=True)
class SnomedConcept:
    code: str
    display: str
    fsn: str | None
    inactive: bool
    release: str
    endpoint: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SnomedError(RuntimeError):
    pass


class SnomedClient:
    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = 60.0,
        retries: int = 3,
        backoff: float = 2.0,
        cache_path: str | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.cache_path = cache_path
        self._cache: dict[str, Any] = {}
        if cache_path:
            try:
                with open(cache_path, encoding="utf-8") as fh:
                    self._cache = json.load(fh)
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    def _flush(self) -> None:
        if not self.cache_path:
            return
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(self._cache, fh, indent=1, sort_keys=True)

    def _request(self, url: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/fhir+json"}
        if data is not None:
            headers["Content-Type"] = "application/fhir+json"
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last = exc
                if attempt < self.retries - 1:
                    time.sleep(self.backoff * (attempt + 1))
        raise SnomedError(f"terminology request failed after {self.retries} tries: {last}") from last

    @staticmethod
    def _params_to_dict(res: dict) -> dict:
        out: dict[str, Any] = {"_designations": [], "_properties": []}
        for p in res.get("parameter", []):
            name = p.get("name")
            if name == "designation":
                out["_designations"].append(
                    {q["name"]: q.get("valueString") or q.get("valueCoding") or q.get("valueCode")
                     for q in p.get("part", [])}
                )
                continue
            if name == "property":
                prop = {}
                for q in p.get("part", []):
                    for k, v in q.items():
                        if k.startswith("value"):
                            prop[q["name"]] = v
                out["_properties"].append(prop)
                continue
            for k, v in p.items():
                if k.startswith("value"):
                    out[name] = v
        return out

    def lookup(self, code: str) -> SnomedConcept:
        key = f"lookup:{code}"
        if key in self._cache:
            return SnomedConcept(**self._cache[key])
        url = f"{self.endpoint}/CodeSystem/$lookup?system={SCT_SYSTEM}&code={code}"
        flat = self._params_to_dict(self._request(url))
        if "display" not in flat:
            raise SnomedError(f"SNOMED code {code} not found on {self.endpoint}")
        fsn = None
        for d in flat["_designations"]:
            use = d.get("use")
            if isinstance(use, dict) and use.get("code") == "900000000000003001":
                fsn = d.get("value")
                break
        inactive = False
        for prop in flat["_properties"]:
            if prop.get("code") == "inactive":
                inactive = bool(prop.get("value"))
        concept = SnomedConcept(
            code=str(code),
            display=flat["display"],
            fsn=fsn,
            inactive=inactive,
            release=flat.get("version", "unknown"),
            endpoint=self.endpoint,
        )
        self._cache[key] = concept.as_dict()
        self._flush()
        return concept

    def search(
        self,
        text: str,
        parent: str = SCT_CLINICAL_FINDING,
        count: int = 12,
    ) -> list[tuple[str, str]]:
        key = f"search:{parent}:{count}:{text.lower()}"
        if key in self._cache:
            return [tuple(x) for x in self._cache[key]]
        body = {
            "resourceType": "Parameters",
            "parameter": [
                {
                    "name": "valueSet",
                    "resource": {
                        "resourceType": "ValueSet",
                        "compose": {
                            "include": [
                                {
                                    "system": SCT_SYSTEM,
                                    "filter": [
                                        {"property": "concept", "op": "is-a", "value": parent}
                                    ],
                                }
                            ]
                        },
                    },
                },
                {"name": "filter", "valueString": text},
                {"name": "count", "valueInteger": count},
                {"name": "includeDesignations", "valueBoolean": False},
            ],
        }
        res = self._request(f"{self.endpoint}/ValueSet/$expand", body)
        hits = [
            (c["code"], c.get("display", ""))
            for c in res.get("expansion", {}).get("contains", [])
        ]
        self._cache[key] = hits
        self._flush()
        return hits

    def server_release(self) -> str:
        return self.lookup("404684003").release
