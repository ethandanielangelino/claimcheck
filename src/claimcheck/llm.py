"""Ask a large model to judge a claim. Every answer is saved, so nothing is paid for twice.

Newer Gemini models ignore the temperature setting, so a repeat run can differ slightly. The saved
answers in results/llm_cache/ are therefore the only exact way to reproduce the numbers. They hold
labels, token counts and timings, never source text.

Nothing is sent until CLAIMCHECK_GEMINI_TIER is set:
  free  the key's Google project has NO billing account linked, so Google cannot charge for it
  paid  billing is linked; CLAIMCHECK_SPEND_LIMIT_USD (default 0) is the hard limit
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

from .paths import CONFIG, RESULTS
from .schema import CONTRADICTED, LABELS, SUPPORTED, Example, Prediction

PROMPT_VERSION = "judge_v1"
FREE_CALLS = 200  # above this many new calls, a person must approve the estimate first
WORDS_TO_TOKENS = 1.5  # deliberately a little high, so estimates err on the safe side
OUTPUT_TOKENS_GUESS = 400  # "low" thinking plus a short JSON answer


def tier() -> str:
    """The code cannot see whether a key has billing, so a person must say so on purpose."""
    chosen = os.environ.get("CLAIMCHECK_GEMINI_TIER", "").strip().lower()
    if chosen not in {"free", "paid"}:
        raise SystemExit(
            "Gemini is switched off. To use it at no cost, make a key in a Google AI Studio project "
            "without billing, then set CLAIMCHECK_GEMINI_TIER=free in .env.local."
        )
    return chosen


def spend_limit() -> float:
    return float(os.environ.get("CLAIMCHECK_SPEND_LIMIT_USD") or "0")


def is_rate_limit(problem: Exception) -> bool:
    return getattr(problem, "code", None) == 429


class Transport(Protocol):
    def __call__(self, model: str, system: str, user: str) -> tuple[dict[str, Any], int, int]:
        """Returns (parsed answer, tokens in, tokens out including thinking)."""


def price(model: str, on: date | None = None) -> tuple[float, float]:
    """US dollars per million tokens (in, out) on a given day."""
    table = json.loads((CONFIG / "pricing.json").read_text())["llm_usd_per_million_tokens"]
    day = (on or datetime.now(UTC).date()).isoformat()
    for row in table[model]:
        if row["until"] is None or day <= row["until"]:
            return row["input"], row["output"]
    raise KeyError(model)


def cost(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = price(model)
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


def gemini_transport(model: str, system: str, user: str) -> tuple[dict[str, Any], int, int]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    reply = client.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "label": {"type": "STRING", "enum": list(LABELS)},
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["label", "confidence"],
            },
        ),
    )
    usage = reply.usage_metadata
    tokens_in = (usage.prompt_token_count or 0) if usage else 0
    tokens_out = 0
    if usage:
        tokens_out = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    return json.loads(reply.text or "{}"), tokens_in, tokens_out


def to_prediction(answer: dict[str, Any], usd: float) -> Prediction:
    """Turn a label and a confidence into probabilities that always agree with the label."""
    sure = 0.5 + min(max(float(answer["confidence"]), 0.0), 1.0) / 2
    rest = 1 - sure
    if answer["label"] == SUPPORTED:
        return Prediction(sure, rest / 2, usd)
    if answer["label"] == CONTRADICTED:
        return Prediction(rest / 2, sure, usd)
    return Prediction(rest / 2, rest / 2, usd)


class GeminiJudge:
    local = False

    def __init__(
        self,
        name: str,
        approved: bool = False,
        cache_dir: Path = RESULTS / "llm_cache",
        transport: Transport = gemini_transport,
        workers: int | None = None,
        limit: float | None = None,
        wait: float = 2.0,
    ) -> None:
        self.name = name
        self.approved = approved
        self.transport = transport
        self.free = tier() == "free"
        self.workers = workers or (1 if self.free else 8)
        self.wait = wait
        self.system = (CONFIG / "prompts" / f"{PROMPT_VERSION}.txt").read_text()
        self.path = cache_dir / f"{name}.jsonl"
        self.limit = spend_limit() if limit is None else limit
        self.lock = threading.Lock()
        self.saved: dict[str, dict[str, Any]] = {}
        self.latencies_ms: list[float] = []
        if self.path.exists():
            with open(self.path) as f:
                self.saved = {r["key"]: r for r in map(json.loads, f)}

    def key(self, ex: Example) -> str:
        raw = "\x1f".join([self.name, PROMPT_VERSION, ex.source, ex.claim])
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def spent(self) -> float:
        """Money actually charged. `usd` is the list price, which the cost dial needs."""
        return sum(r["billed_usd"] for r in self.saved.values())

    def estimate(self, examples: list[Example]) -> tuple[int, float]:
        """(new calls needed, estimated dollars)."""
        new = {self.key(e): e for e in examples if self.key(e) not in self.saved}
        words = sum(len(f"{self.system} {e.source} {e.claim}".split()) for e in new.values())
        return len(new), cost(
            self.name, int(words * WORDS_TO_TOKENS), len(new) * OUTPUT_TOKENS_GUESS
        )

    def _ask(self, ex: Example) -> None:
        if not self.free and self.spent() >= self.limit:
            raise SystemExit(f"Stopped: spending limit of ${self.limit:.2f} reached.")
        user = f"<source>\n{ex.source}\n</source>\n\n<claim>\n{ex.claim}\n</claim>"
        for attempt in range(5):
            started = time.perf_counter()
            try:
                answer, tokens_in, tokens_out = self.transport(self.name, self.system, user)
                if answer.get("label") not in LABELS:
                    raise ValueError(f"unexpected answer: {answer}")
                break
            except Exception as problem:
                if attempt == 4 and is_rate_limit(problem):
                    raise SystemExit(
                        f"Rate limit reached. {len(self.saved)} answers are saved. "
                        "Run the same command again later and it will carry on from here."
                    ) from None
                if attempt == 4:
                    raise
                time.sleep(self.wait * 2**attempt)
        usd = cost(self.name, tokens_in, tokens_out)
        row = {
            "key": self.key(ex),
            "id": ex.id,
            "model": self.name,
            "prompt": PROMPT_VERSION,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "label": answer["label"],
            "confidence": answer["confidence"],
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "usd": usd,
            "billed_usd": 0.0 if self.free else usd,
        }
        with self.lock:
            self.saved[row["key"]] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def predict(self, examples: list[Example]) -> list[Prediction]:
        calls, usd = self.estimate(examples)
        if calls:
            plan = "free tier, no charge" if self.free else f"limit ${self.limit:.2f}"
            print(f"{self.name}: {calls} new calls, list price about ${usd:.2f} ({plan})")
            if calls > FREE_CALLS and not self.approved:
                raise SystemExit("More than 200 calls. Check the numbers, then add --approve-cost.")
            if not self.free and self.spent() + usd > self.limit:
                raise SystemExit("The estimate is over the spending limit. Nothing was sent.")
            todo = {self.key(e): e for e in examples if self.key(e) not in self.saved}
            pool = ThreadPoolExecutor(self.workers)
            try:
                list(pool.map(self._ask, todo.values()))
            finally:  # after a stop, do not send the calls that are still queued
                pool.shutdown(cancel_futures=True)
        rows = [self.saved[self.key(e)] for e in examples]
        self.latencies_ms = [r["ms"] for r in rows]
        return [to_prediction(r, r["usd"]) for r in rows]
