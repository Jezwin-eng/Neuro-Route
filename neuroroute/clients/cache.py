"""Disk cache for model outputs, keyed by (model, messages, options, format).

Baselines are slow on a 6 GB GPU, so they are run once and reused. A cache entry
stores the full CallResult including the ORIGINAL measured latency and cost, so a
cached baseline still reports honest numbers. Changing the model name, prompt, or
any generation parameter changes the key, so stale outputs are never reused.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .types import CallResult


def make_key(model: str, messages: list[dict[str, str]], options: dict[str, Any],
             fmt: Any, think: bool | None) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "options": options, "format": fmt, "think": think},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model TEXT, created REAL, result TEXT)"
        )
        self.db.commit()

    def get(self, key: str) -> CallResult | None:
        row = self.db.execute("SELECT result FROM responses WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        res = CallResult.from_dict(json.loads(row[0]))
        res.cached = True
        return res

    def put(self, key: str, result: CallResult) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO responses (key, model, created, result) VALUES (?,?,?,?)",
            (key, result.model, time.time(), json.dumps(result.to_dict(), ensure_ascii=False)),
        )
        self.db.commit()

    def invalidate_model(self, model: str) -> int:
        """Drop every entry for a model (use when its weights or settings change)."""
        cur = self.db.execute("DELETE FROM responses WHERE model=?", (model,))
        self.db.commit()
        return cur.rowcount

    def close(self) -> None:
        self.db.close()
