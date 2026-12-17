"""Modular prompt engineering templates for grounded enterprise RAG."""

from app.prompts.few_shot import FEW_SHOT_EXAMPLES
from app.prompts.system_persona import SYSTEM_PERSONA_PROMPT
from app.prompts.templates import (
    build_comparison_prompts,
    build_json_repair_prompt,
    build_query_rewrite_prompt,
    build_rag_prompts,
    build_summarization_prompts,
    build_verification_prompts,
)

__all__ = [
    "FEW_SHOT_EXAMPLES",
    "SYSTEM_PERSONA_PROMPT",
    "build_comparison_prompts",
    "build_json_repair_prompt",
    "build_query_rewrite_prompt",
    "build_rag_prompts",
    "build_summarization_prompts",
    "build_verification_prompts",
]
