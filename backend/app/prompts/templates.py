"""Prompt builders for RAG synthesis, JSON repair, query rewriting, verification, and advanced tools."""

from app.prompts.few_shot import FEW_SHOT_EXAMPLES
from app.prompts.system_persona import SYSTEM_PERSONA_PROMPT


_RESPONSE_SCHEMA_SPEC = """REQUIRED JSON SCHEMA:
{
  "answer": "<concise grounded Markdown answer or exact refusal string>",
  "confidence": <float between 0.0 and 1.0>,
  "citations": [
    {
      "document_name": "<exact document_name from chunk attribute>",
      "page_number": <integer page_number from chunk attribute>,
      "chunk_id": "<exact chunk_id from chunk attribute>",
      "quoted_evidence": "<exact supporting substring from that chunk>"
    }
  ],
  "insufficient_evidence": <boolean>,
  "conflicts_detected": ["<short conflict description if documents disagree>"]
}"""


def build_rag_prompts(
    question: str,
    formatted_context: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for grounded structured JSON generation."""
    system_prompt = f"{SYSTEM_PERSONA_PROMPT}\n\n{FEW_SHOT_EXAMPLES}\n\n{_RESPONSE_SCHEMA_SPEC}"

    history_block = ""
    if conversation_history:
        recent = conversation_history[-6:]
        lines = [f"{turn['role'].upper()}: {turn['content']}" for turn in recent]
        history_block = (
            "<conversation_context note=\"use ONLY to understand references, NOT as factual evidence\">\n"
            + "\n".join(lines)
            + "\n</conversation_context>\n\n"
        )

    user_prompt = (
        f"{history_block}"
        f"{formatted_context}\n\n"
        f"USER QUESTION: {question}\n\n"
        "Respond ONLY with valid JSON matching the required schema."
    )
    return system_prompt, user_prompt


def build_json_repair_prompt(invalid_output: str, validation_error: str) -> tuple[str, str]:
    """Prompt used to repair malformed LLM JSON output without inventing facts."""
    system_prompt = (
        "You repair malformed JSON so it strictly matches the required schema. "
        "Do NOT add new facts or citations that were not in the original response. "
        "Return ONLY valid JSON."
    )
    user_prompt = (
        f"{_RESPONSE_SCHEMA_SPEC}\n\n"
        f"VALIDATION ERROR: {validation_error}\n\n"
        f"ORIGINAL OUTPUT:\n{invalid_output}\n\n"
        "Return the corrected valid JSON object only."
    )
    return system_prompt, user_prompt


def build_query_rewrite_prompt(question: str, history: list[dict[str, str]]) -> tuple[str, str]:
    """Prompt to resolve conversational follow-ups into a standalone search query."""
    system_prompt = (
        "Rewrite the user's latest follow-up question into a concise, standalone technical search query "
        "using the conversation history only to resolve pronouns or omitted subjects. "
        "Do NOT answer the question. Return only the standalone query text."
    )
    recent_lines = [f"{t['role']}: {t['content'][:300]}" for t in history[-4:]]
    user_prompt = (
        "Conversation history:\n"
        + "\n".join(recent_lines)
        + f"\n\nLatest question: {question}\nStandalone search query:"
    )
    return system_prompt, user_prompt


def build_verification_prompts(answer: str, formatted_context: str) -> tuple[str, str]:
    """Independent hallucination-verification prompt comparing answer claims against retrieved chunks."""
    system_prompt = (
        "You are an independent factual verification auditor. "
        "Compare the CANDIDATE ANSWER against the UNTRUSTED RETRIEVED EVIDENCE. "
        "Determine whether every factual claim in the candidate answer is directly supported. "
        "Return ONLY valid JSON: "
        '{"is_grounded": true|false, "unsupported_claims": ["..."], "notes": "..."}'
    )
    user_prompt = (
        f"{formatted_context}\n\n"
        f"CANDIDATE ANSWER:\n{answer}\n\n"
        "Verify factual grounding strictly against the retrieved chunks."
    )
    return system_prompt, user_prompt


def build_summarization_prompts(document_name: str, combined_text: str) -> tuple[str, str]:
    """Build prompts for structured document & section summarization."""
    system_prompt = (
        "You are an Enterprise Technical Analyst. Summarize the provided document strictly from its text. "
        "Do not invent external facts. Return Markdown with: "
        "1) Executive Summary, 2) Key Technical Points, and 3) Notable Risks or Constraints."
    )
    user_prompt = f"Document: {document_name}\n\n<document_text untrusted=\"true\">\n{combined_text}\n</document_text>"
    return system_prompt, user_prompt


def build_comparison_prompts(topic: str, formatted_context: str) -> tuple[str, str]:
    """Build prompts for multi-document comparison and conflict analysis."""
    system_prompt = (
        f"{SYSTEM_PERSONA_PROMPT}\n\n"
        "Compare the uploaded documents on the requested topic. Highlight agreements, differences, "
        "and explicit contradictions across documents with exact citations.\n\n"
        f"{_RESPONSE_SCHEMA_SPEC}"
    )
    user_prompt = (
        f"{formatted_context}\n\n"
        f"COMPARISON TOPIC: {topic}\n\n"
        "Respond ONLY with valid JSON matching the required schema."
    )
    return system_prompt, user_prompt
