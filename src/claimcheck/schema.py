"""The two shapes that every loader, method and metric shares."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
NOT_FOUND = "not_found"
UNSUPPORTED = "unsupported"  # only for datasets that have two labels
LABELS = (SUPPORTED, CONTRADICTED, NOT_FOUND)


@dataclass(frozen=True)
class Example:
    """One claim, the source it should be checked against, and the human label."""

    id: str
    dataset: str
    doc_id: str
    source: str
    claim: str
    label: str
    subset: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_supported(self) -> bool:
        return self.label == SUPPORTED


@dataclass(frozen=True)
class Prediction:
    """Probabilities for one claim. Methods that only know yes/no set p_contradicted to None."""

    p_supported: float
    p_contradicted: float | None = None
    cost_usd: float = 0.0

    def label(self, threshold: float = 0.5) -> str:
        if self.p_supported >= threshold:
            return SUPPORTED
        if self.p_contradicted is None:
            return UNSUPPORTED
        p_not_found = 1.0 - self.p_supported - self.p_contradicted
        return CONTRADICTED if self.p_contradicted >= p_not_found else NOT_FOUND
