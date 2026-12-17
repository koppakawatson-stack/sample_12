"""Structure-aware semantic chunker preserving headings, lists, and paragraphs."""

from dataclasses import dataclass
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.tokenizer import TokenCounter
from app.ingestion.extractor import ExtractedDocument
from app.schemas.document import ChunkMetadata


_HEADING_RE = re.compile(
    r"^(?:"
    r"#{1,6}\s+.+|"
    r"\d+(?:\.\d+)*[.)]?\s+[A-Z][^\n]{1,90}|"
    r"[A-Z][A-Z0-9\s:/&-]{3,70}|"
    r"(?:Section|Chapter|Appendix)\s+[A-Za-z0-9.]+[:.\s-].+"
    r")$"
)
_LIST_LINE_RE = re.compile(r"^(?:[-*•▪◦]|\d+[.)]|\([a-zA-Z0-9]+\))\s+")


@dataclass(slots=True)
class _SemanticBlock:
    text: str
    section_title: str | None = None


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100 or stripped.endswith("."):
        return False
    return bool(_HEADING_RE.match(stripped))


class SemanticDocumentChunker:
    """Splits extracted PDF pages into semantically coherent, overlapping chunks."""

    def __init__(
        self,
        chunk_size_tokens: int = 450,
        chunk_overlap_tokens: int = 75,
        min_chunk_chars: int = 40,
        encoding_name: str = "cl100k_base",
    ):
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.min_chunk_chars = min_chunk_chars
        self._tokenizer = TokenCounter(encoding_name=encoding_name)
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=self.count_tokens,
            separators=["\n\n", "\n- ", "\n* ", "\n• ", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            keep_separator=True,
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken (with offline-safe fallback)."""
        return self._tokenizer.count(text)

    def _group_page_into_blocks(
        self, page_text: str, active_section: str | None
    ) -> tuple[list[_SemanticBlock], str | None]:
        """Group lines into heading-bound paragraphs and intact list blocks."""
        lines = page_text.split("\n")
        blocks: list[_SemanticBlock] = []
        current_lines: list[str] = []
        current_section = active_section
        in_list = False

        def flush_current() -> None:
            nonlocal current_lines
            if current_lines:
                content = "\n".join(current_lines).strip()
                if content:
                    blocks.append(_SemanticBlock(text=content, section_title=current_section))
                current_lines = []

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                flush_current()
                in_list = False
                continue

            if _is_heading(line):
                flush_current()
                in_list = False
                current_section = line.lstrip("#").strip()
                current_lines.append(line)
                continue

            is_list_item = bool(_LIST_LINE_RE.match(line))
            if is_list_item:
                if not in_list and current_lines and not _is_heading(current_lines[-1]):
                    flush_current()
                in_list = True
                current_lines.append(line)
            else:
                if in_list:
                    flush_current()
                    in_list = False
                current_lines.append(line)

        flush_current()
        return blocks, current_section

    def chunk_document(
        self,
        extracted: ExtractedDocument,
        document_id: str,
        source: str,
        upload_timestamp: str,
    ) -> list[ChunkMetadata]:
        """Convert an ExtractedDocument into metadata-rich overlapping chunks."""
        chunks: list[ChunkMetadata] = []
        chunk_index = 0
        active_section: str | None = None

        for page in extracted.pages:
            if not page.text.strip():
                continue

            blocks, active_section = self._group_page_into_blocks(page.text, active_section)
            if not blocks:
                continue

            # Merge adjacent small semantic blocks on the same page up to chunk_size_tokens
            page_pieces: list[_SemanticBlock] = []
            buffer_texts: list[str] = []
            buffer_section: str | None = blocks[0].section_title

            for block in blocks:
                block_tokens = self.count_tokens(block.text)
                if block_tokens > self.chunk_size_tokens:
                    if buffer_texts:
                        page_pieces.append(
                            _SemanticBlock(
                                text="\n\n".join(buffer_texts),
                                section_title=buffer_section,
                            )
                        )
                        buffer_texts = []
                    for sub_text in self._recursive_splitter.split_text(block.text):
                        page_pieces.append(
                            _SemanticBlock(text=sub_text.strip(), section_title=block.section_title)
                        )
                    buffer_section = block.section_title
                    continue

                candidate = "\n\n".join([*buffer_texts, block.text]) if buffer_texts else block.text
                if self.count_tokens(candidate) <= self.chunk_size_tokens:
                    if not buffer_texts:
                        buffer_section = block.section_title
                    buffer_texts.append(block.text)
                else:
                    if buffer_texts:
                        page_pieces.append(
                            _SemanticBlock(
                                text="\n\n".join(buffer_texts),
                                section_title=buffer_section,
                            )
                        )
                    # Carry semantic overlap tail from previous piece when switching blocks
                    overlap_tail = self._build_overlap_tail(
                        page_pieces[-1].text if page_pieces else ""
                    )
                    if overlap_tail and self.count_tokens(f"{overlap_tail}\n\n{block.text}") <= self.chunk_size_tokens:
                        buffer_texts = [overlap_tail, block.text]
                    else:
                        buffer_texts = [block.text]
                    buffer_section = block.section_title

            if buffer_texts:
                page_pieces.append(
                    _SemanticBlock(
                        text="\n\n".join(buffer_texts),
                        section_title=buffer_section,
                    )
                )

            for piece in page_pieces:
                content = piece.text.strip()
                if len(content) < self.min_chunk_chars and len(page_pieces) > 1:
                    continue
                if not content:
                    continue

                chunk_id = f"{document_id}_p{page.page_number}_c{chunk_index:04d}"
                chunks.append(
                    ChunkMetadata(
                        document_id=document_id,
                        document_name=extracted.filename,
                        page_number=page.page_number,
                        chunk_id=chunk_id,
                        chunk_index=chunk_index,
                        source=source,
                        content=content,
                        upload_timestamp=upload_timestamp,
                        section_title=piece.section_title,
                        token_count=self.count_tokens(content),
                    )
                )
                chunk_index += 1

        return chunks

    def _build_overlap_tail(self, previous_text: str) -> str:
        """Extract up to chunk_overlap_tokens from the end of previous_text along word boundaries."""
        return self._tokenizer.tail_text(previous_text, self.chunk_overlap_tokens)
