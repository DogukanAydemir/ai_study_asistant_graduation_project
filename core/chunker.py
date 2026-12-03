"""Token-aware academic text chunking module with page metadata preservation."""

from dataclasses import dataclass, field
import os
from typing import Any, Sequence

import tiktoken

from core.pdf_processor import PageContent, PDFDocumentData
from utils.exceptions import ChunkingError


@dataclass(frozen=True)
class TextChunk:
    """Single token-bounded text chunk carrying PDF provenance metadata."""

    chunk_id: str
    text: str
    page_number: int
    token_count: int
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """Splits cleaned academic text into token-bounded chunks preserving page metadata."""

    DEFAULT_CHUNK_SIZE: int = 600
    DEFAULT_CHUNK_OVERLAP: int = 60
    DEFAULT_ENCODING: str = "cl100k_base"
    ACADEMIC_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        encoding_name: str = DEFAULT_ENCODING,
    ) -> None:
        """Initialize the chunker with token limits and a tiktoken encoding."""
        resolved_size = (
            chunk_size
            if chunk_size is not None
            else int(os.getenv("CHUNK_SIZE_TOKENS", str(self.DEFAULT_CHUNK_SIZE)))
        )
        resolved_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else int(os.getenv("CHUNK_OVERLAP_TOKENS", str(self.DEFAULT_CHUNK_OVERLAP)))
        )

        if resolved_size <= 0:
            raise ChunkingError("chunk_size must be a positive integer.")
        if resolved_overlap < 0 or resolved_overlap >= resolved_size:
            raise ChunkingError(
                "chunk_overlap must be non-negative and strictly less than chunk_size."
            )

        self.chunk_size = resolved_size
        self.chunk_overlap = resolved_overlap
        self.encoding_name = encoding_name

        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:
            raise ChunkingError(
                f"Failed to initialize text chunker with encoding '{encoding_name}': {exc}"
            ) from exc

    def _split_by_tokens(self, text: str) -> list[str]:
        """Split an indivisible span by exact tiktoken token windows."""
        token_ids = self._encoding.encode(text)
        step = max(1, self.chunk_size - self.chunk_overlap)
        return [
            self._encoding.decode(token_ids[start : start + self.chunk_size]).strip()
            for start in range(0, len(token_ids), step)
            if token_ids[start : start + self.chunk_size]
        ]

    def _split_recursive(self, text: str, separators: Sequence[str]) -> list[str]:
        """Recursively split text along academic boundaries within token limits."""
        stripped = text.strip()
        if not stripped:
            return []
        if self.count_tokens(stripped) <= self.chunk_size:
            return [stripped]

        sep_idx = next((i for i, s in enumerate(separators) if not s or s in stripped), len(separators) - 1)
        sep = separators[sep_idx]
        if not sep:
            return self._split_by_tokens(stripped)

        raw_parts = stripped.split(sep)
        pieces = [
            f"{part}{sep}" if idx < len(raw_parts) - 1 else part
            for idx, part in enumerate(raw_parts)
            if part or idx < len(raw_parts) - 1
        ]
        remaining_seps = separators[sep_idx + 1 :]

        chunks: list[str] = []
        current: list[str] = []
        for piece in pieces:
            if self.count_tokens(piece) > self.chunk_size:
                if current:
                    chunks.append("".join(current).strip())
                    current = []
                chunks.extend(self._split_recursive(piece, remaining_seps))
                continue

            candidate = "".join([*current, piece])
            if current and self.count_tokens(candidate) > self.chunk_size:
                chunks.append("".join(current).strip())
                overlap_parts: list[str] = []
                if self.chunk_overlap > 0:
                    for prev in reversed(current):
                        trial = "".join([prev, *overlap_parts])
                        if (
                            self.count_tokens(trial) <= self.chunk_overlap
                            and self.count_tokens(trial + piece) <= self.chunk_size
                        ):
                            overlap_parts.insert(0, prev)
                        else:
                            break
                current = [*overlap_parts, piece]
            else:
                current.append(piece)

        if current:
            tail = "".join(current).strip()
            if tail:
                chunks.append(tail)
        return [c for c in chunks if c]

    def count_tokens(self, text: str) -> int:
        """Count the exact number of tokens in a text string."""
        if not text:
            return 0
        return len(self._encoding.encode(text))

    def split_text(self, text: str) -> list[str]:
        """Split lecture text into token-bounded, context-preserving string chunks."""
        if not text or not text.strip():
            raise ChunkingError("Cannot chunk empty or whitespace-only text.")

        try:
            chunks = self._split_recursive(text.strip(), self.ACADEMIC_SEPARATORS)
        except Exception as exc:
            raise ChunkingError(f"Error while splitting text into chunks: {exc}") from exc

        if not chunks:
            raise ChunkingError("Text chunking produced zero non-empty chunks.")

        return chunks

    def split_pages(self, pages: Sequence[PageContent]) -> list[TextChunk]:
        """Split per-page PageContent records into metadata-enriched TextChunk items."""
        if not pages:
            raise ChunkingError("Cannot chunk an empty page sequence.")

        result: list[TextChunk] = []
        counter = 1
        for page in pages:
            if not page.text or not page.text.strip():
                continue
            page_chunks = self.split_text(page.text)
            for idx_on_page, chunk_text in enumerate(page_chunks, start=1):
                token_count = self.count_tokens(chunk_text)
                chunk_id = f"chunk_{counter:04d}"
                result.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        page_number=page.page_number,
                        token_count=token_count,
                        char_count=len(chunk_text),
                        metadata={
                            "chunk_id": chunk_id,
                            "page_number": page.page_number,
                            "page_chunk_index": idx_on_page,
                            "token_count": token_count,
                        },
                    )
                )
                counter += 1

        if not result:
            raise ChunkingError("All PDF pages were empty after sanitization.")

        return result

    def chunk_document(self, document: PDFDocumentData) -> list[TextChunk]:
        """Create metadata-rich TextChunk records from a PDFDocumentData object."""
        if document.pages:
            return self.split_pages(document.pages)

        raw_chunks = self.split_text(document.cleaned_text)
        return [
            TextChunk(
                chunk_id=f"chunk_{idx:04d}",
                text=chunk_text,
                page_number=1,
                token_count=self.count_tokens(chunk_text),
                char_count=len(chunk_text),
                metadata={
                    "chunk_id": f"chunk_{idx:04d}",
                    "page_number": 1,
                    "page_chunk_index": idx,
                    "token_count": self.count_tokens(chunk_text),
                },
            )
            for idx, chunk_text in enumerate(raw_chunks, start=1)
        ]
