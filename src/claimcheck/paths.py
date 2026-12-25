"""Where things live. Heavy files go in store/ (ignored by git); published numbers in results/."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("CLAIMCHECK_STORE", ROOT / "store"))
RESULTS = Path(os.environ.get("CLAIMCHECK_RESULTS", ROOT / "results"))
PROCESSED = STORE / "processed"
CONFIG = ROOT / "config"

load_dotenv(ROOT / ".env.local")
