"""Advanced RAG capabilities: document summarization and multi-document comparison."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError, LLMProviderError
from app.core.logging import redact_secrets
from app.core.tokenizer import TokenCounter
from app.db.models import DocumentChunkRecord, DocumentRecord
from app.guardrails.citation_validator import CitationValidator
from app.guardrails.hallucination_checker import HallucinationChecker
from app.guardrails.input_guard import InputGuard, sanitize_untrusted_passage
from app.guardrails.output_guard import OutputGuard
from app.llm.base import BaseLLMProvider
from app.prompts.templates import build_comparison_prompts, build_summarization_prompts
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import BaseReranker
from app.schemas.advanced import CompareResponse, SummarizeResponse
from app.schemas.chat import SAFE_REFUSAL_MESSAGE


class AdvancedRAGService:
    """Provides document summarization and cross-document comparison/conflict analysis."""

    def __init__(
        self,
        settings: Settings,
        hybrid_retriever: HybridRetriever,
        reranker: BaseReranker,
        llm_provider: BaseLLMProvider | None,
    ):
        self.settings = settings
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.llm_provider = llm_provider
        self._tokenizer = TokenCounter()
        self._context_builder = ContextBuilder(max_context_tokens=settings.max_context_tokens)
        self._citation_validator = CitationValidator()
        self._hallucination_checker = HallucinationChecker(min_grounding_score=settings.min_grounding_score)
        self._input_guard = InputGuard()

    async def summarize_document(
        self,
        session: AsyncSession,
        document_id: str,
        force_refresh: bool = False,
    ) -> SummarizeResponse:
        doc = await session.get(DocumentRecord, document_id)
        if doc is None:
            raise DocumentNotFoundError(document_id)

        if doc.summary and not force_refresh:
            return SummarizeResponse(
                document_id=doc.id,
                document_name=doc.filename,
                summary=doc.summary,
                page_count=doc.page_count,
                cached=True,
            )

        if self.llm_provider is None:
            raise LLMProviderError(
                "No LLM API key configured. Set GEMINI_API_KEY or OPENAI_API_KEY in your .env file."
            )

        stmt = (
            select(DocumentChunkRecord)
            .where(DocumentChunkRecord.document_id == document_id)
            .order_by(DocumentChunkRecord.chunk_index.asc())
        )
        chunks = (await session.execute(stmt)).scalars().all()

        selected_texts: list[str] = []
        for chunk in chunks:
            safe = sanitize_untrusted_passage(chunk.content)
            candidate_text = f"[Page {chunk.page_number}] {safe}"
            if self._tokenizer.count("\n\n".join([*selected_texts, candidate_text])) > self.settings.max_context_tokens:
                break
            selected_texts.append(candidate_text)

        sys_p, usr_p = build_summarization_prompts(doc.filename, "\n\n".join(selected_texts))
        res = await self.llm_provider.generate(sys_p, usr_p)
        summary = redact_secrets(res.text.strip())
        doc.summary = summary
        await session.flush()

        return SummarizeResponse(
            document_id=doc.id,
            document_name=doc.filename,
            summary=summary,
            page_count=doc.page_count,
            cached=False,
        )

    async def compare_documents(
        self,
        session: AsyncSession,
        topic: str,
        document_ids: list[str],
    ) -> CompareResponse:
        cleaned_topic = self._input_guard.validate_query(topic)
        if self.llm_provider is None:
            raise LLMProviderError(
                "No LLM API key configured. Set GEMINI_API_KEY or OPENAI_API_KEY in your .env file."
            )

        # Ensure every requested document exists
        for doc_id in document_ids:
            if await session.get(DocumentRecord, doc_id) is None:
                raise DocumentNotFoundError(doc_id)

        # Retrieve per document so each selected document contributes passages fairly
        per_doc_passages = []
        for doc_id in document_ids:
            cands = self.hybrid_retriever.retrieve(
                query=cleaned_topic,
                dense_top_k=6,
                bm25_top_k=6,
                hybrid_top_k=5,
                document_ids=[doc_id],
            )
            reranked = self.reranker.rerank(
                query=cleaned_topic,
                candidates=cands,
                top_k=3,
                min_score=self.settings.min_rerank_score,
            )
            per_doc_passages.extend(reranked)

        if not per_doc_passages:
            return CompareResponse(
                topic=cleaned_topic,
                comparison=SAFE_REFUSAL_MESSAGE,
                insufficient_evidence=True,
            )

        assembled = self._context_builder.build(per_doc_passages)
        sys_p, usr_p = build_comparison_prompts(cleaned_topic, assembled.formatted_context)
        llm_res = await self.llm_provider.generate(sys_p, usr_p)

        try:
            structured = OutputGuard.parse_structured_output(llm_res.text)
        except ValueError:
            return CompareResponse(
                topic=cleaned_topic,
                comparison=SAFE_REFUSAL_MESSAGE,
                insufficient_evidence=True,
            )

        cit_res = self._citation_validator.validate(structured.citations, assembled.included_passages)
        hal_rep = await self._hallucination_checker.verify(
            answer=structured.answer,
            passages=assembled.included_passages,
            formatted_context=assembled.formatted_context,
            llm_provider=self.llm_provider,
            enable_llm_check=self.settings.enable_llm_hallucination_check,
        )
        final_out, _ = OutputGuard.enforce(structured, cit_res, hal_rep)
        return CompareResponse(
            topic=cleaned_topic,
            comparison=final_out.answer,
            citations=final_out.citations,
            conflicts_detected=final_out.conflicts_detected,
            insufficient_evidence=final_out.insufficient_evidence,
        )
