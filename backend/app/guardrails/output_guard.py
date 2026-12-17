"""Output validation, secret scrubbing, and safe refusal enforcement."""

from pydantic import ValidationError as PydanticValidationError

from app.core.logging import redact_secrets
from app.guardrails.citation_validator import CitationValidationResult
from app.guardrails.hallucination_checker import HallucinationReport
from app.guardrails.output_guard_helpers import extract_json_dict
from app.schemas.chat import SAFE_REFUSAL_MESSAGE, StructuredRAGOutput, VerificationSummary


def extract_json_object(raw_text: str) -> dict | None:
    """Public wrapper extracting a JSON dictionary from raw LLM text."""
    return extract_json_dict(raw_text)


class OutputGuard:
    """Validates structured LLM responses, scrubs secrets, and enforces safe refusals."""

    @staticmethod
    def parse_structured_output(raw_text: str) -> StructuredRAGOutput:
        """Parse and validate raw LLM output into StructuredRAGOutput."""
        parsed_dict = extract_json_dict(raw_text)
        if parsed_dict is None:
            raise ValueError("Model output did not contain a valid JSON object.")
        try:
            return StructuredRAGOutput.model_validate(parsed_dict)
        except PydanticValidationError as exc:
            raise ValueError(f"Schema validation failed: {exc}") from exc

    @staticmethod
    def enforce(
        structured: StructuredRAGOutput,
        citation_result: CitationValidationResult,
        hallucination_report: HallucinationReport,
    ) -> tuple[StructuredRAGOutput, VerificationSummary]:
        """Combine citation, grounding, and secret guardrails into final safe output."""
        scrubbed_answer = redact_secrets(structured.answer)
        scrubbed_conflicts = [redact_secrets(c) for c in structured.conflicts_detected]

        # Case 1: Model explicitly reported insufficient evidence
        if structured.insufficient_evidence:
            final_output = StructuredRAGOutput(
                answer=SAFE_REFUSAL_MESSAGE,
                confidence=min(structured.confidence, 0.2),
                citations=[],
                insufficient_evidence=True,
                conflicts_detected=[],
            )
            summary = VerificationSummary(
                grounding_score=0.0,
                citations_verified=0,
                citations_rejected=citation_result.rejected_count,
                hallucination_flagged=False,
                verification_notes="Safe refusal triggered due to insufficient evidence.",
            )
            return final_output, summary

        # Case 2: Non-refusal answer had zero verified citations or failed hallucination check
        no_valid_citations = len(citation_result.verified_citations) == 0
        failed_grounding = not hallucination_report.is_grounded

        if no_valid_citations or failed_grounding:
            reason_parts = []
            if no_valid_citations:
                reason_parts.append("no verified supporting citations")
            if failed_grounding:
                reason_parts.append("failed factual grounding verification")
            notes = f"Blocked potential hallucination ({', '.join(reason_parts)})."
            if hallucination_report.notes:
                notes = f"{notes} {hallucination_report.notes}"

            final_output = StructuredRAGOutput(
                answer=SAFE_REFUSAL_MESSAGE,
                confidence=0.0,
                citations=[],
                insufficient_evidence=True,
                conflicts_detected=[],
            )
            summary = VerificationSummary(
                grounding_score=hallucination_report.grounding_score,
                citations_verified=len(citation_result.verified_citations),
                citations_rejected=citation_result.rejected_count,
                hallucination_flagged=True,
                verification_notes=notes,
            )
            return final_output, summary

        # Case 3: Verified grounded response
        final_output = StructuredRAGOutput(
            answer=scrubbed_answer,
            confidence=structured.confidence,
            citations=citation_result.verified_citations,
            insufficient_evidence=False,
            conflicts_detected=scrubbed_conflicts,
        )
        summary = VerificationSummary(
            grounding_score=hallucination_report.grounding_score,
            citations_verified=len(citation_result.verified_citations),
            citations_rejected=citation_result.rejected_count,
            hallucination_flagged=False,
            verification_notes=hallucination_report.notes or "All claims and citations verified.",
        )
        return final_output, summary
