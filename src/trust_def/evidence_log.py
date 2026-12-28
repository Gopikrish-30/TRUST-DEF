"""Phase 7 — forensic event / evidence records.

Append-only JSONL event log. Each record captures model version, prediction,
scores, timestamp, dataset/split metadata. Optional hash chaining links each
record to the previous one so later tampering with an earlier record becomes
detectable on verification.

Caveat (research-plan 6.7 / 14.10): a hash chain detects post-hoc alteration of
stored records if the chain is protected and verified. It does NOT authenticate
the original sensor input or establish legal chain of custody.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


@dataclass
class EventRecord:
    event_id: str
    timestamp: float
    dataset: str
    split: str
    model: str
    model_version: str
    task: str
    predicted_class: str
    probability_vector: list[float]
    uncertainty: float
    drift_score: float | None
    ood_score: float | None
    trust_score: float | None
    policy_action: str
    feature_schema_version: str
    eval_label: str | None = None  # stored separately from inference output
    prev_hash: str = GENESIS
    record_hash: str = ""

    def canonical(self) -> str:
        d = asdict(self)
        d.pop("record_hash", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    def compute_hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()


class EvidenceLog:
    def __init__(self, path: str | Path, hash_chain: bool = True):
        self.path = Path(path)
        self.hash_chain = hash_chain
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._load_last_hash()

    def _load_last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with self.path.open("r") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    last = json.loads(line).get("record_hash", GENESIS)
        return last

    def append(self, record: EventRecord) -> EventRecord:
        if self.hash_chain:
            record.prev_hash = self._last_hash
            record.record_hash = record.compute_hash()
            self._last_hash = record.record_hash
        with self.path.open("a") as fh:
            fh.write(json.dumps(asdict(record), separators=(",", ":")) + "\n")
        return record

    def append_batch(self, records: list[EventRecord]) -> list[EventRecord]:
        """Append multiple records in a single buffered write while preserving exact hash chaining."""
        if not records:
            return []
        lines: list[str] = []
        last = self._last_hash
        for record in records:
            if self.hash_chain:
                record.prev_hash = last
                record.record_hash = record.compute_hash()
                last = record.record_hash
            lines.append(json.dumps(asdict(record), separators=(",", ":")) + "\n")
        self._last_hash = last
        with self.path.open("a", buffering=1024 * 1024) as fh:
            fh.writelines(lines)
        return records

    def verify(self) -> dict[str, Any]:
        """Re-walk the chain and confirm every link is intact."""
        if not self.path.exists():
            return {"ok": True, "n_records": 0, "note": "no log file"}
        prev = GENESIS
        n = 0
        with self.path.open("r") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                n += 1
                d = json.loads(line)
                stored_hash = d.get("record_hash", "")
                rec = EventRecord(**{k: v for k, v in d.items()})
                if self.hash_chain:
                    if d.get("prev_hash") != prev:
                        return {"ok": False, "n_records": n, "broken_at": i,
                                "reason": "prev_hash mismatch"}
                    if rec.compute_hash() != stored_hash:
                        return {"ok": False, "n_records": n, "broken_at": i,
                                "reason": "record_hash mismatch (altered record)"}
                    prev = stored_hash
        return {"ok": True, "n_records": n}
