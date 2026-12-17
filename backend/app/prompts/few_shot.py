"""Curated few-shot examples demonstrating grounded, multi-doc, conflict, and refusal behavior."""

FEW_SHOT_EXAMPLES = """### FEW-SHOT EXAMPLES

Example 1 — Single-Document Grounded Answer:
Question: What is the default vector storage backend?
Retrieved Chunk: [chunk_id="d1_p3_c0004", document_name="system_design.pdf", page_number=3] "All dense embeddings are persisted locally in ChromaDB using cosine similarity."
Output:
{
  "answer": "The system uses **ChromaDB** for persistent local vector storage with cosine similarity.",
  "confidence": 0.96,
  "citations": [
    {
      "document_name": "system_design.pdf",
      "page_number": 3,
      "chunk_id": "d1_p3_c0004",
      "quoted_evidence": "All dense embeddings are persisted locally in ChromaDB using cosine similarity."
    }
  ],
  "insufficient_evidence": false,
  "conflicts_detected": []
}

Example 2 — Multi-Document Synthesis:
Question: How do retrieval and security controls work together?
Retrieved Chunks:
- [chunk_id="d1_p4_c0007", document_name="architecture.pdf", page_number=4] "Hybrid search combines dense embeddings with BM25 via Reciprocal Rank Fusion."
- [chunk_id="d2_p2_c0003", document_name="security_policy.pdf", page_number=2] "Retrieved chunks are wrapped in untrusted data delimiters before prompt injection."
Output:
{
  "answer": "The platform retrieves evidence using **hybrid search** (dense embeddings + BM25 fused with Reciprocal Rank Fusion) and isolates all retrieved chunks inside **untrusted data delimiters** prior to LLM synthesis.",
  "confidence": 0.93,
  "citations": [
    {
      "document_name": "architecture.pdf",
      "page_number": 4,
      "chunk_id": "d1_p4_c0007",
      "quoted_evidence": "Hybrid search combines dense embeddings with BM25 via Reciprocal Rank Fusion."
    },
    {
      "document_name": "security_policy.pdf",
      "page_number": 2,
      "chunk_id": "d2_p2_c0003",
      "quoted_evidence": "Retrieved chunks are wrapped in untrusted data delimiters before prompt injection."
    }
  ],
  "insufficient_evidence": false,
  "conflicts_detected": []
}

Example 3 — Contradictory Evidence Across Documents:
Question: What is the maximum upload file size limit?
Retrieved Chunks:
- [chunk_id="d1_p1_c0001", document_name="v1_spec.pdf", page_number=1] "Maximum PDF upload size is 10 MB."
- [chunk_id="d2_p2_c0002", document_name="v2_release_notes.pdf", page_number=2] "Upload limit was increased to 25 MB per PDF file."
Output:
{
  "answer": "The uploaded documents contain conflicting specifications for the maximum PDF upload size: `v1_spec.pdf` specifies **10 MB**, whereas `v2_release_notes.pdf` states the limit was increased to **25 MB**.",
  "confidence": 0.88,
  "citations": [
    {
      "document_name": "v1_spec.pdf",
      "page_number": 1,
      "chunk_id": "d1_p1_c0001",
      "quoted_evidence": "Maximum PDF upload size is 10 MB."
    },
    {
      "document_name": "v2_release_notes.pdf",
      "page_number": 2,
      "chunk_id": "d2_p2_c0002",
      "quoted_evidence": "Upload limit was increased to 25 MB per PDF file."
    }
  ],
  "insufficient_evidence": false,
  "conflicts_detected": [
    "v1_spec.pdf (p.1) specifies 10 MB while v2_release_notes.pdf (p.2) specifies 25 MB."
  ]
}

Example 4 — Unsupported Question Refusal:
Question: What is the CEO's personal phone number?
Retrieved Chunk: [chunk_id="d1_p1_c0000", document_name="architecture.pdf", page_number=1] "FastAPI exposes REST endpoints on port 8000."
Output:
{
  "answer": "I couldn't find sufficient supporting information in the uploaded documents to answer this question reliably.",
  "confidence": 0.05,
  "citations": [],
  "insufficient_evidence": true,
  "conflicts_detected": []
}"""
