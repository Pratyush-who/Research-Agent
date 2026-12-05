"""Automated quality evaluation metrics for generated research reports."""

import re
from typing import Any

from pydantic import BaseModel, Field

CITATION_PATTERN = re.compile(r"\[(\d+)\]")

REQUIRED_SECTIONS = (
    "executive summary",
    "conflicting information",
    "unsupported",
    "references",
)


class EvaluationReport(BaseModel):
    """Quantitative quality breakdown for a synthesized research report."""

    citation_coverage: float = Field(ge=0.0, le=1.0)
    invalid_citations: list[int] = Field(default_factory=list)
    claim_support_ratio: float = Field(ge=0.0, le=1.0)
    conflict_detection_count: int = Field(ge=0)
    unsupported_claim_count: int = Field(ge=0)
    has_required_sections: bool
    overall_score: float = Field(ge=0.0, le=1.0)


def evaluate_report(
    markdown_content: str,
    citations: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> EvaluationReport:
    """Score a generated report on citation validity/coverage, claim support, and structure."""
    valid_indices = {int(c["index"]) for c in citations if "index" in c}
    used_indices = {int(match) for match in CITATION_PATTERN.findall(markdown_content)}

    invalid_citations = sorted(used_indices - valid_indices)
    valid_used = used_indices & valid_indices

    if valid_indices:
        citation_coverage = len(valid_used) / len(valid_indices)
    else:
        citation_coverage = 1.0 if not used_indices else 0.0

    total_claims = len(claims)
    verified_count = sum(
        1 for c in claims if c.get("verification_status") == "verified"
    )
    conflict_count = sum(
        1 for c in claims if c.get("verification_status") == "conflicting"
    )
    unsupported_count = sum(
        1 for c in claims if c.get("verification_status") == "unsupported"
    )

    claim_support_ratio = (verified_count / total_claims) if total_claims > 0 else 0.0

    lowered = markdown_content.lower()
    has_required_sections = all(sec in lowered for sec in REQUIRED_SECTIONS)

    # Penalize hallucinated citation indices
    citation_validity_score = 1.0 if not invalid_citations else 0.0
    structure_score = 1.0 if has_required_sections else 0.0

    overall_score = round(
        0.35 * citation_coverage
        + 0.25 * citation_validity_score
        + 0.25 * claim_support_ratio
        + 0.15 * structure_score,
        4,
    )

    return EvaluationReport(
        citation_coverage=round(citation_coverage, 4),
        invalid_citations=invalid_citations,
        claim_support_ratio=round(claim_support_ratio, 4),
        conflict_detection_count=conflict_count,
        unsupported_claim_count=unsupported_count,
        has_required_sections=has_required_sections,
        overall_score=overall_score,
    )
