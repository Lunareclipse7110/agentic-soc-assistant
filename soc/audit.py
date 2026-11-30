"""Append-only, hash-chained audit / quarantine log (local JSONL).

Every Guardian detection is written here. Each entry stores the SHA-256 of the
previous entry, so any later edit or deletion of a line breaks the chain and is
detected by ``verify_chain``. The log stores a *truncated* excerpt of the neutralized
payload as quarantine evidence - treat it as untrusted text when displaying it.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from soc.config import settings

GENESIS = "0" * 64


def _entry_hash(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLog:
    """Thread-safe append-only JSONL writer with a tamper-evident hash chain."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path: Path = path or (settings.audit_dir / "guardian_audit.jsonl")
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = json.loads(line)["entry_hash"]
        return last

    def append(self, record_id: str, event: str, details: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            body: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "record_id": record_id,
                "event": event,
                "details": details,
                "prev_hash": self._last_hash(),
            }
            entry = {**body, "entry_hash": _entry_hash(body)}
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(entry, ensure_ascii=True) + "\n")
            return entry

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def verify_chain(self) -> tuple[bool, str]:
        """Return (ok, message). Detects edited, reordered or deleted lines."""
        prev = GENESIS
        for n, entry in enumerate(self.read(), start=1):
            body = {k: v for k, v in entry.items() if k != "entry_hash"}
            if body.get("prev_hash") != prev:
                return False, f"chain broken at entry {n}: prev_hash mismatch"
            if _entry_hash(body) != entry.get("entry_hash"):
                return False, f"entry {n} was modified: hash mismatch"
            prev = entry["entry_hash"]
        return True, "audit chain intact"
