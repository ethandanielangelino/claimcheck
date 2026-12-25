"""Guards that keep a public demo cheap and fair."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path


class RateLimit:
    """At most `limit` requests per `window` seconds for each visitor. Kept in memory only."""

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit, self.window = limit, window
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, who: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            for key in [k for k, v in self.hits.items() if v and v[-1] <= now - self.window]:
                del self.hits[key]
            hits = self.hits[who]
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class DailyBudget:
    """A hard daily cap in US dollars. Money is set aside *before* each call, then corrected.

    The total is written to a file so a restart does not reset it. On a host whose disk is wiped
    on restart, also set a spending limit in the provider's own console.
    """

    def __init__(self, cap_usd: float, path: Path) -> None:
        self.cap, self.path = cap_usd, path
        self.lock = threading.Lock()

    def _read(self) -> dict[str, float | str]:
        today = datetime.now(UTC).date().isoformat()
        try:
            saved = json.loads(self.path.read_text())
            if saved["day"] == today:
                return saved
        except FileNotFoundError:
            pass
        except (ValueError, KeyError):
            return {"day": today, "usd": self.cap}  # unreadable: assume it is all spent
        return {"day": today, "usd": 0.0}

    def _add(self, usd: float) -> None:
        state = self._read()
        state["usd"] = max(0.0, float(state["usd"]) + usd)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        os.replace(temporary, self.path)

    def reserve(self, usd: float) -> bool:
        with self.lock:
            if float(self._read()["usd"]) + usd > self.cap:
                return False
            self._add(usd)
            return True

    def correct(self, reserved: float, actual: float) -> None:
        with self.lock:
            self._add(actual - reserved)

    def left(self) -> float:
        with self.lock:
            return max(0.0, self.cap - float(self._read()["usd"]))
