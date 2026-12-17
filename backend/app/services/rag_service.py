"""End-to-end RAG orchestration service with latency telemetry, verification, and streaming."""

from collections.abc import AsyncIterator
import json
import logging
import time
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.db.models import DocumentRecord, QueryMetricRecord
from app.guardrails.citation_validator import CitationValidator
from app.guardrails.hallucination_checker import HallucinationChecker
from app.guardrails.input_guard import InputGuard
from app.guardrails.output_guard import OutputGuard
from app.llm.base import BaseLLMProvider
from app.memory.conversation_memory import ConversationMemoryService
from app.prompts.templates import (
    build_json_repair_prompt,
    build_query_rewrite_prompt,
    build_rag_prompts,
)
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.relevance import RelevanceValidator
from app.retrieval.reranker import BaseReranker
from app.schemas.chat import (
    SAFE_REFUSAL_MESSAGE,
    ChatResponse,
    PerformanceMetrics,
    StructuredRAGOutput,
    VerificationSummary,
)

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates query processing, hybrid retrieval, reranking, LLM generation, and guardrails."""

    def __init__(
        self,
        settings: Settings,
        hybrid_retriever: HybridRetriever,
        reranker: BaseReranker,
        llm_provider: BaseLLMProvider | None,
        memory_service: ConversationMemoryService,
    ):
        self.settings = settings
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.llm_provider = llm_provider
        self.memory_service = memory_service

        self.input_guard = InputGuard()
        self.context_builder = ContextBuilder(max_context_tokens=settings.max_context_tokens)
        self.relevance_validator = RelevanceValidator(
            min_rrf_score=settings.min_rrf_score,
            min_rerank_score=settings.min_rerank_score,
            reranker_enabled=settings.enable_reranker,
        )
        self.citation_validator = CitationValidator()
        self.hallucination_checker = HallucinationChecker(
            min_grounding_score=settings.min_grounding_score
        )
        self.query_processor = QueryProcessor()

    async def _rewrite_followup_if_needed(
        self,
        cleaned_question: str,
        history: list[dict[str, str]],
        document_names: list[str],
    ) -> str:
        processed = self.query_processor.process(
            query=cleaned_question,
            history=history,
            document_names=document_names,
        )
        if processed.has_conversational_reference and history and self.llm_provider is not None:
            try:
                sys_p, usr_p = build_query_rewrite_prompt(cleaned_question, history)
                res = await self.llm_provider.generate(sys_p, usr_p)
                rewritten = self.query_processor.normalize(res.text)
                if 3 <= len(rewritten) <= 400:
                    return rewritten
            except Exception as exc:
                logger.warning("LLM query rewrite failed (%s); using deterministic fallback.", type(exc).__name__)
        return processed.standalone_query

    async def answer_question(
        self,
        session: AsyncSession,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> ChatResponse:
        """Execute full verified RAG pipeline and persist turn + telemetry."""
        t_total_start = time.perf_counter()

        cleaned_question = self.input_guard.validate_query(question)
        conversation = await self.memory_service.get_or_create_conversation(
            session=session,
            conversation_id=conversation_id,
            initial_question=cleaned_question,
        )
        history = await self.memory_service.get_recent_history(session, conversation.id)

        doc_names = list(
            (await session.execute(select(DocumentRecord.filename).order_by(DocumentRecord.upload_timestamp.asc()))).scalars().all()
        )
        standalone_query = await self._rewrite_followup_if_needed(
            cleaned_question, history, doc_names
        )

        # Stage 2: Hybrid Retrieval
        t_ret_start = time.perf_counter()
        candidates = self.hybrid_retriever.retrieve(
            query=standalone_query,
            dense_top_k=self.settings.dense_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            hybrid_top_k=self.settings.hybrid_top_k,
            document_ids=document_ids,
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        # Stage 3: Cross-Encoder Reranking
        t_rerank_start = time.perf_counter()
        reranked = self.reranker.rerank(
            query=standalone_query,
            candidates=candidates,
            top_k=self.settings.rerank_top_k,
            min_score=self.settings.min_rerank_score,
        )
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        # Stage 5: Pre-generation Relevance Gate
        relevance = self.relevance_validator.assess(standalone_query, reranked)
        if not relevance.is_relevant:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            metrics = PerformanceMetrics(
                retrieval_latency_ms=round(retrieval_ms, 2),
                rerank_latency_ms=round(rerank_ms, 2),
                generation_latency_ms=0.0,
                verification_latency_ms=0.0,
                total_latency_ms=round(total_ms, 2),
                retrieved_chunks_count=len(candidates),
                reranked_chunks_count=len(reranked),
            )
            verification = VerificationSummary(
                grounding_score=0.0,
                citations_verified=0,
                citations_rejected=0,
                hallucination_flagged=False,
                verification_notes=relevance.reason,
            )
            _, assistant_msg = await self.memory_service.append_turn(
                session=session,
                conversation=conversation,
                question=cleaned_question,
                standalone_query=standalone_query,
                answer=SAFE_REFUSAL_MESSAGE,
                citations=[],
                confidence=0.0,
                insufficient_evidence=True,
                metrics=metrics,
                verification=verification,
            )
            await self._save_query_metric(
                session=session,
                conversation_id=conversation.id,
                question=cleaned_question,
                standalone_query=standalone_query,
                metrics=metrics,
                insufficient_evidence=True,
                hallucination_flagged=False,
            )
            return ChatResponse(
                conversation_id=conversation.id,
                message_id=assistant_msg.id,
                question=cleaned_question,
                standalone_query=standalone_query,
                answer=SAFE_REFUSAL_MESSAGE,
                confidence=0.0,
                citations=[],
                insufficient_evidence=True,
                conflicts_detected=[],
                metrics=metrics,
                verification=verification,
            )

        if self.llm_provider is None:
            raise LLMProviderError(
                "No LLM API key configured. Set GEMINI_API_KEY or OPENAI_API_KEY in your .env file."
            )

        # Stage 4: Context Assembly
        assembled = self.context_builder.build(reranked)
        sys_prompt, usr_prompt = build_rag_prompts(
            question=cleaned_question,
            formatted_context=assembled.formatted_context,
            conversation_history=history,
        )

        # Generation + Structured Output Validation (with 1 JSON repair retry)
        t_gen_start = time.perf_counter()
        llm_res = await self.llm_provider.generate(sys_prompt, usr_prompt)
        prompt_tokens = llm_res.prompt_tokens
        completion_tokens = llm_res.completion_tokens
        total_tokens = llm_res.total_tokens

        structured: StructuredRAGOutput | None = None
        try:
            structured = OutputGuard.parse_structured_output(llm_res.text)
        except ValueError as first_err:
            logger.warning("Primary LLM output failed schema validation; attempting JSON repair.")
            repair_sys, repair_usr = build_json_repair_prompt(llm_res.text, str(first_err))
            repair_res = await self.llm_provider.generate(repair_sys, repair_usr)
            prompt_tokens += repair_res.prompt_tokens
            completion_tokens += repair_res.completion_tokens
            total_tokens += repair_res.total_tokens
            try:
                structured = OutputGuard.parse_structured_output(repair_res.text)
            except ValueError:
                structured = StructuredRAGOutput(
                    answer=SAFE_REFUSAL_MESSAGE,
                    confidence=0.0,
                    citations=[],
                    insufficient_evidence=True,
                )

        generation_ms = (time.perf_counter() - t_gen_start) * 1000.0

        # Verification Stage: Citations + Hallucination Checking + Secret/Refusal Guard
        t_ver_start = time.perf_counter()
        citation_result = self.citation_validator.validate(
            structured.citations, assembled.included_passages
        )
        if structured.insufficient_evidence:
            from app.guardrails.hallucination_checker import HallucinationReport

            hal_report = HallucinationReport(
                is_grounded=False,
                grounding_score=0.0,
                notes="Model indicated insufficient evidence.",
            )
        else:
            hal_report = await self.hallucination_checker.verify(
                answer=structured.answer,
                passages=assembled.included_passages,
                formatted_context=assembled.formatted_context,
                llm_provider=self.llm_provider,
                enable_llm_check=self.settings.enable_llm_hallucination_check,
            )

        final_out, verification = OutputGuard.enforce(
            structured=structured,
            citation_result=citation_result,
            hallucination_report=hal_report,
        )
        verification_ms = (time.perf_counter() - t_ver_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        metrics = PerformanceMetrics(
            retrieval_latency_ms=round(retrieval_ms, 2),
            rerank_latency_ms=round(rerank_ms, 2),
            generation_latency_ms=round(generation_ms, 2),
            verification_latency_ms=round(verification_ms, 2),
            total_latency_ms=round(total_ms, 2),
            retrieved_chunks_count=len(candidates),
            reranked_chunks_count=len(reranked),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        _, assistant_msg = await self.memory_service.append_turn(
            session=session,
            conversation=conversation,
            question=cleaned_question,
            standalone_query=standalone_query,
            answer=final_out.answer,
            citations=final_out.citations,
            confidence=final_out.confidence,
            insufficient_evidence=final_out.insufficient_evidence,
            metrics=metrics,
            verification=verification,
        )
        await self._save_query_metric(
            session=session,
            conversation_id=conversation.id,
            question=cleaned_question,
            standalone_query=standalone_query,
            metrics=metrics,
            insufficient_evidence=final_out.insufficient_evidence,
            hallucination_flagged=verification.hallucination_flagged,
        )

        return ChatResponse(
            conversation_id=conversation.id,
            message_id=assistant_msg.id,
            question=cleaned_question,
            standalone_query=standalone_query,
            answer=final_out.answer,
            confidence=final_out.confidence,
            citations=final_out.citations,
            insufficient_evidence=final_out.insufficient_evidence,
            conflicts_detected=final_out.conflicts_detected,
            metrics=metrics,
            verification=verification,
        )

    async def stream_answer(
        self,
        session: AsyncSession,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Yield SSE-formatted progress, incremental tokens, and final verified ChatResponse."""
        yield _sse_event("status", {"stage": "retrieving", "message": "Searching and reranking documents..."})
        response = await self.answer_question(
            session=session,
            question=question,
            conversation_id=conversation_id,
            document_ids=document_ids,
        )
        yield _sse_event("status", {"stage": "verified", "message": "Citations and grounding verified."})

        # Stream verified answer in smooth token-like slices
        words = response.answer.split(" ")
        batch_size = 4
        for idx in range(0, len(words), batch_size):
            piece = " ".join(words[idx : idx + batch_size])
            if idx + batch_size < len(words):
                piece += " "
            yield _sse_event("token", {"text": piece})

        yield _sse_event("final", response.model_dump(mode="json"))

    @staticmethod
    async def _save_query_metric(
        session: AsyncSession,
        conversation_id: str,
        question: str,
        standalone_query: str,
        metrics: PerformanceMetrics,
        insufficient_evidence: bool,
        hallucination_flagged: bool,
    ) -> None:
        session.add(
            QueryMetricRecord(
                id=uuid.uuid4().hex,
                conversation_id=conversation_id,
                question=question,
                standalone_query=standalone_query,
                retrieval_latency_ms=metrics.retrieval_latency_ms,
                rerank_latency_ms=metrics.rerank_latency_ms,
                generation_latency_ms=metrics.generation_latency_ms,
                verification_latency_ms=metrics.verification_latency_ms,
                total_latency_ms=metrics.total_latency_ms,
                retrieved_chunks_count=metrics.retrieved_chunks_count,
                reranked_chunks_count=metrics.reranked_chunks_count,
                total_tokens=metrics.total_tokens,
                insufficient_evidence=insufficient_evidence,
                hallucination_flagged=hallucination_flagged,
            )
        )
        await session.flush()


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"
