"""Memory validator — v3.0 epistemic_state enforcement.

Validates that:
  - epistemic_state is in the allowed set (fact / verified_inference /
    hypothesis / speculation).
  - epistemic_state='fact' memories MUST cite at least one source via
    memory_sources, OR have confidence >= 0.9 (so high-confidence
    memories without sources can still pass — the rule is about
    epistemic reachability, not absolute source requirement).

Default epistemic_state for new memories: 'verified_inference'.
Backwards compat: existing memories default to 'verified_inference'
via column default in migration m21.
"""

from __future__ import annotations

import sqlite3
from typing import Tuple


ALLOWED_EPISTEMIC_STATES = {
    "fact",
    "verified_inference",
    "hypothesis",
    "speculation",
}

DEFAULT_EPISTEMIC_STATE = "verified_inference"

# Confidence threshold — if a memory has confidence >= this and no
# source citations, it's still acceptable as a 'fact'. This avoids
# punishing high-confidence memories that lack formal source links.
FACT_CONFIDENCE_FLOOR = 0.9


class MemoryValidationError:
    """Single validation issue for memory_save."""

    def __init__(self, severity: str, rule: str, message: str):
        self.severity = severity  # "error" (hard reject) | "warning" (soft warn)
        self.rule = rule
        self.message = message

    def __repr__(self) -> str:
        return f"[{self.severity.upper()}] {self.rule}: {self.message}"


def validate_epistemic_state(epistemic_state: str) -> Tuple[list, list]:
    """Validate the epistemic_state field value.

    Returns (errors, warnings). Empty errors = valid.
    """
    errors = []
    warnings = []

    if not epistemic_state:
        return errors, warnings  # will default in save()

    if epistemic_state not in ALLOWED_EPISTEMIC_STATES:
        errors.append(
            MemoryValidationError(
                "error",
                "invalid_epistemic_state",
                f"epistemic_state {epistemic_state!r} not allowed; "
                f"choose from {sorted(ALLOWED_EPISTEMIC_STATES)}",
            )
        )
    elif epistemic_state == "speculation":
        warnings.append(
            MemoryValidationError(
                "warning",
                "speculation_low_confidence",
                "memory saved as 'speculation' — decays fast (14-day half-life). "
                "Consider 'hypothesis' if you intend to verify later.",
            )
        )

    return errors, warnings


def validate_fact_grounding(
    c: sqlite3.Connection,
    memory_uri: str,
    epistemic_state: str,
    confidence: float,
) -> list:
    """For epistemic_state='fact', enforce source grounding.

    Hard reject (error) if:
      - epistemic_state is 'fact'
      - AND the memory has no source citations (memory_sources rows)
      - AND confidence < FACT_CONFIDENCE_FLOOR

    Returns list of MemoryValidationError (errors only — no warnings).
    """
    if epistemic_state != "fact":
        return []

    # Check for source citations
    row = c.execute(
        "SELECT COUNT(*) AS n FROM memory_sources WHERE memory_uri = ?",
        (memory_uri,),
    ).fetchone()
    has_sources = row["n"] > 0 if row else False

    if has_sources:
        return []  # facts with sources are always OK

    if confidence >= FACT_CONFIDENCE_FLOOR:
        # facts without sources are OK if very high confidence
        return []

    return [
        MemoryValidationError(
            "error",
            "fact_without_source",
            f"epistemic_state='fact' requires either: "
            f"(a) at least one source citation (memory_sources row), or "
            f"(b) confidence >= {FACT_CONFIDENCE_FLOOR} (got {confidence:.2f}). "
            f"Use 'verified_inference' if not source-grounded.",
        )
    ]


def classify_default(content: str, category: str, has_sources: bool) -> str:
    """Suggest a default epistemic_state when the agent doesn't specify.

    Heuristic:
      - has sources → 'fact' is reasonable (agent can verify by source)
      - category in {gotcha, error, blocker} → 'fact' (these are usually
        verified by their very nature — "X failed because Y" is observed)
      - category in {insight, decision, correction} → 'verified_inference'
      - category in {pattern, hypothesis, lesson} → 'hypothesis'
      - default → 'verified_inference'

    This is a hint only — the agent can override.
    """
    if has_sources:
        if category in ("gotcha", "error", "blocker"):
            return "fact"
        return "verified_inference"

    if category in ("gotcha", "error", "blocker"):
        # Errors and blockers are observed; high epistemic confidence by
        # default. But require source for 'fact' — leave as verified_inference
        # unless sources are present.
        return "verified_inference"

    if category in ("insight", "decision", "correction", "fact"):
        return "verified_inference"

    if category in ("pattern", "hypothesis", "lesson", "stunner"):
        return "hypothesis"

    return DEFAULT_EPISTEMIC_STATE
