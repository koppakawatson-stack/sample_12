"""Generate clean, realistic technical sample PDFs in sample_docs/ for testing and demos."""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


SAMPLE_DOCUMENTS: dict[str, list[list[str]]] = {
    "enterprise_rag_architecture.pdf": [
        [
            "ENTERPRISE AUTONOMOUS KNOWLEDGE ASSISTANT - ARCHITECTURE SPEC",
            "1. SYSTEM OVERVIEW",
            "The Enterprise Knowledge Assistant provides multi-document Retrieval-Augmented Generation",
            "for engineering, compliance, and operations teams. The backend is implemented with Python 3.12+,",
            "FastAPI, Pydantic v2, and SQLAlchemy async persistence.",
            "",
            "2. DOCUMENT INGESTION AND SEMANTIC CHUNKING",
            "- Uploaded PDFs are validated by extension, MIME type, size limit, and %PDF- magic bytes.",
            "- SHA-256 content hashes prevent duplicate document and vector ingestion.",
            "- PyMuPDF extracts page-level text while preserving page numbers and document metadata.",
            "- Scanned PDFs are detected automatically and routed to a pluggable OCR extension interface.",
            "- Structure-aware semantic chunking preserves headings, paragraphs, and bulleted lists.",
        ],
        [
            "3. HYBRID RETRIEVAL AND RERANKING PIPELINE",
            "Every user question undergoes normalization and conversational follow-up resolution before search.",
            "- Dense Retrieval: Hugging Face Sentence Transformers embeddings stored persistently in ChromaDB.",
            "- Sparse Retrieval: BM25Okapi keyword index synchronized with persisted document chunks.",
            "- Rank Fusion: Reciprocal Rank Fusion (RRF) combines dense and sparse rankings (k=60).",
            "- Contextual Reranking: Cross-Encoder (ms-marco-MiniLM-L-6-v2) scores query-passage pairs.",
            "- Relevance Gate: Low-confidence candidates are rejected prior to LLM synthesis.",
            "",
            "4. PERFORMANCE AND LATENCY SLA",
            "Target median retrieval latency is under 150 ms for corpora up to 50,000 chunks.",
            "Maximum PDF upload size in v1 specification was 10 MB per document.",
        ],
    ],
    "security_and_compliance_policy.pdf": [
        [
            "ENTERPRISE AI SECURITY AND GUARDRAILS POLICY",
            "1. PROMPT INJECTION DEFENSE",
            "All retrieved document passages are strictly untrusted external data. Before injection into",
            "the LLM prompt, passages are sanitized and wrapped inside <retrieved_evidence untrusted=\"true\"> tags.",
            "User queries attempting instruction overrides or secret exfiltration are blocked at input validation.",
            "",
            "2. HALLUCINATION MITIGATION AND CITATION VERIFICATION",
            "- The LLM must return structured JSON validated by Pydantic v2.",
            "- Every citation is cross-checked against retrieved chunk_id, document_name, page_number, and text overlap.",
            "- An independent verification stage compares answer claims against retrieved evidence.",
            "- When supporting evidence is missing, the assistant must return the safe refusal message.",
        ],
        [
            "3. SECRET MANAGEMENT AND RATE LIMITING",
            "- LLM API keys (Gemini API and OpenAI API) are loaded strictly from environment variables (.env).",
            "- Structured logging automatically redacts API keys, Bearer tokens, and credentials.",
            "- API endpoints enforce sliding-window rate limiting of 60 requests per minute per client.",
        ],
    ],
    "platform_release_notes_v2.pdf": [
        [
            "PLATFORM RELEASE NOTES - VERSION 2.0",
            "1. STORAGE AND UPLOAD ENHANCEMENTS",
            "Maximum PDF upload size was increased from 10 MB to 25 MB per document to support",
            "large technical manuals and multi-hundred-page compliance reports.",
            "",
            "2. ADVANCED KNOWLEDGE FEATURES",
            "- Multi-document comparison identifies agreements and conflicting specifications across files.",
            "- Document summarization generates executive summaries and technical risk highlights.",
            "- Knowledge gap tracking logs unanswered questions for documentation teams.",
            "- Real-time performance dashboard displays retrieval, generation, and total latency.",
        ],
    ],
}


def generate_samples(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, pages in SAMPLE_DOCUMENTS.items():
        target = output_dir / filename
        c = canvas.Canvas(str(target), pagesize=letter)
        for page_lines in pages:
            y = 745
            for line in page_lines:
                c.drawString(50, y, line)
                y -= 18
            c.showPage()
        c.save()
        created.append(target)
    return created


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2] / "sample_docs"
    files = generate_samples(base)
    for f in files:
        print(f"Generated: {f}")
