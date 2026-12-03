"""Pipeline latency metrics and PDF BM25 indexing orchestration."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import time

from core.bm25_search import BM25SearchIndex
from core.chunker import TextChunk, TextChunker
from core.pdf_processor import PDFDocumentData, PDFProcessor


@dataclass(frozen=True)
class PDFProcessingMetrics:
    """Measured latencies and volume counts for full PDF ingestion through BM25 indexing."""

    validation_and_extraction_s: float
    chunking_s: float
    indexing_s: float
    total_pdf_processing_s: float
    page_count: int
    word_count: int
    char_count: int
    chunk_count: int


@dataclass(frozen=True)
class IndexedDocumentBundle:
    """Complete artifact bundle produced once a PDF is validated, chunked, and indexed."""

    file_hash: str
    pdf_data: PDFDocumentData
    chunks: tuple[TextChunk, ...]
    search_index: BM25SearchIndex
    metrics: PDFProcessingMetrics


class PDFIndexPipeline:
    """Executes the full PDF-to-BM25 ingestion pipeline and measures stage latencies."""

    def __init__(
        self,
        processor: PDFProcessor | None = None,
        chunker: TextChunker | None = None,
        search_index: BM25SearchIndex | None = None,
    ) -> None:
        """Initialize the indexing pipeline with injectable core components."""
        self._processor = processor or PDFProcessor()
        self._chunker = chunker or TextChunker()
        self._search_index = search_index or BM25SearchIndex()

    def process_and_index(
        self,
        file_bytes: bytes,
        file_hash: str | None = None,
        on_step: Callable[[int], None] | None = None,
    ) -> IndexedDocumentBundle:
        """Validate, extract, clean, chunk, and index a PDF into BM25SearchIndex."""
        total_start = time.perf_counter()
        resolved_hash = file_hash or hashlib.sha256(file_bytes).hexdigest()

        if on_step is not None:
            on_step(0)
        t_extract = time.perf_counter()
        pdf_data = self._processor.extract(file_bytes)
        extraction_s = time.perf_counter() - t_extract

        if on_step is not None:
            on_step(1)
        t_chunk = time.perf_counter()
        chunks = self._chunker.chunk_document(pdf_data)
        chunking_s = time.perf_counter() - t_chunk

        if on_step is not None:
            on_step(2)
        indexing_s = self._search_index.build_index(
            chunks=chunks,
            document_hash=resolved_hash,
        )

        total_s = time.perf_counter() - total_start
        metrics = PDFProcessingMetrics(
            validation_and_extraction_s=round(extraction_s, 4),
            chunking_s=round(chunking_s, 4),
            indexing_s=round(indexing_s, 4),
            total_pdf_processing_s=round(total_s, 4),
            page_count=pdf_data.page_count,
            word_count=pdf_data.word_count,
            char_count=pdf_data.char_count,
            chunk_count=len(chunks),
        )

        return IndexedDocumentBundle(
            file_hash=resolved_hash,
            pdf_data=pdf_data,
            chunks=tuple(chunks),
            search_index=self._search_index,
            metrics=metrics,
        )
