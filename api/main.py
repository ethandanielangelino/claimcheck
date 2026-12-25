"""ClaimCheck API. `uvicorn api.main:app`

What visitors paste is checked in memory and then forgotten: it is never logged or saved.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from claimcheck.engine import check, to_json
from claimcheck.llm import OUTPUT_TOKENS_GUESS, PROMPT_VERSION, WORDS_TO_TOKENS, cost
from claimcheck.methods import Method, get_method
from claimcheck.paths import CONFIG, RESULTS, STORE
from claimcheck.schema import LABELS, Prediction

from .limits import DailyBudget, RateLimit

log = logging.getLogger("claimcheck")
MAX_SOURCE, MAX_TEXT, MAX_CLAIMS = 20_000, 6_000, 40
TIMEOUT_SECONDS = float(os.environ.get("CLAIMCHECK_TIMEOUT", "60"))
MODEL = os.environ.get("CLAIMCHECK_MODEL", "claimcheck.int8")
LARGE = os.environ.get("CLAIMCHECK_LARGE", "gemini-3.8-flash")
SITE = os.environ.get("CLAIMCHECK_SITE", "http://localhost:3000")

per_visitor = RateLimit(int(os.environ.get("CLAIMCHECK_PER_MINUTE", "10")))
everyone = RateLimit(60)
budget = DailyBudget(
    float(os.environ.get("CLAIMCHECK_DAILY_CAP_USD", "0")),
    Path(os.environ.get("CLAIMCHECK_SPEND_FILE", STORE / "spend.json")),
)
worker = ThreadPoolExecutor(1)  # one check at a time: the free host has two small CPU cores
state: dict[str, Any] = {}


def load_model() -> tuple[Method, bool]:
    """The trained model, or the word-overlap stand-in, clearly marked, until it exists."""
    try:
        return get_method(MODEL), False
    except SystemExit:
        log.warning("Model %s not found. Using the word-overlap stand-in.", MODEL)
        return get_method("word_overlap"), True


def saved_settings(method: str) -> tuple[float, float]:
    """(threshold, dial), both chosen on validation data by the evaluation scripts."""
    threshold, dial = 0.5, 0.0
    summary = RESULTS / "summary.json"
    if summary.exists():
        methods = json.loads(summary.read_text())["methods"]
        entry = methods.get(method) or methods.get(method.split(".")[0])
        if entry:
            threshold = entry["threshold"]["value"]
    if (RESULTS / "cascade.json").exists():
        dial = json.loads((RESULTS / "cascade.json").read_text())["recommended_dial"]
    return threshold, dial


@asynccontextmanager
async def start(_: FastAPI) -> AsyncIterator[None]:
    state["model"], state["stand_in"] = load_model()
    state["threshold"], state["dial"] = saved_settings(state["model"].name)
    yield


app = FastAPI(title="ClaimCheck", lifespan=start)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[SITE],
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)


class CheckRequest(BaseModel):
    source: str = Field(min_length=20, max_length=MAX_SOURCE)
    text: str = Field(min_length=10, max_length=MAX_TEXT)
    use_large_model: bool = False  # sends the text to Google, so the visitor must opt in


@app.exception_handler(RequestValidationError)
async def explain_limits(_: Request, problem: RequestValidationError) -> JSONResponse:
    # The default reply repeats the visitor's input back. This one does not.
    fields = sorted({str(e["loc"][-1]) for e in problem.errors()})
    return JSONResponse(
        {
            "detail": f"Check these fields: {', '.join(fields)}. The source needs 20 to "
            f"{MAX_SOURCE:,} characters and the AI text 10 to {MAX_TEXT:,}."
        },
        422,
    )


def visitor(request: Request) -> str:
    """The address our host's proxy saw. Earlier entries can be faked by the caller."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def ask_large(source: str, claim: str) -> Prediction | None:
    """One capped call. Any problem returns None, and the small model's answer stands."""
    from claimcheck.llm import gemini_transport, to_prediction

    system = (CONFIG / "prompts" / f"{PROMPT_VERSION}.txt").read_text()
    words = len(f"{system} {source} {claim}".split())
    reserved = cost(LARGE, int(words * WORDS_TO_TOKENS), OUTPUT_TOKENS_GUESS * 4)
    if not budget.reserve(reserved):
        return None
    actual = reserved  # if the call fails half-way, assume it was charged
    try:
        user = f"<source>\n{source}\n</source>\n\n<claim>\n{claim}\n</claim>"
        answer, tokens_in, tokens_out = gemini_transport(LARGE, system, user)
        actual = cost(LARGE, tokens_in, tokens_out)
        return to_prediction(answer, actual) if answer.get("label") in LABELS else None
    except Exception as problem:
        log.warning("Large model failed: %s", type(problem).__name__)
        return None
    finally:
        budget.correct(reserved, actual)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model": state["model"].name,
        "stand_in": state["stand_in"],
        "large_model_available": bool(os.environ.get("GEMINI_API_KEY")) and budget.left() > 0,
    }


@app.post("/check")
async def check_text(body: CheckRequest, request: Request) -> dict[str, Any]:
    if not per_visitor.allow(visitor(request)) or not everyone.allow("all"):
        raise HTTPException(429, "Too many checks. Please wait a minute and try again.")
    # Off unless the owner sets a daily cap above zero. Never use a free-tier key here: Google may
    # use free-tier text to improve its products, and this text belongs to visitors.
    large = body.use_large_model and bool(os.environ.get("GEMINI_API_KEY")) and budget.left() > 0
    started = time.perf_counter()
    deadline = time.monotonic() + TIMEOUT_SECONDS

    def large_in_time(source: str, claim: str) -> Prediction | None:
        return ask_large(source, claim) if time.monotonic() < deadline - 10 else None

    job = asyncio.get_running_loop().run_in_executor(
        worker,
        lambda: check(
            body.source, body.text, state["model"], state["threshold"],
            state["dial"] if large else 0.0, large_in_time if large else None, MAX_CLAIMS,
        ),
    )  # fmt: skip
    try:
        rows = await asyncio.wait_for(job, TIMEOUT_SECONDS)
    except TimeoutError:
        raise HTTPException(504, "This check took too long. Try a shorter text.") from None
    return {
        "claims": to_json(rows),
        "model": state["model"].name,
        "stand_in": state["stand_in"],
        "milliseconds": round((time.perf_counter() - started) * 1000),
    }
