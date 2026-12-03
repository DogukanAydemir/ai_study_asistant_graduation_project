"""Unit and pipeline tests for pure-Python Okapi BM25 search and PDF indexing."""

import pymupdf
import pytest

from core.bm25_search import BM25SearchIndex, RetrievalResult
from core.chunker import TextChunk, TextChunker
from core.metrics import IndexedDocumentBundle, PDFIndexPipeline, PDFProcessingMetrics
from core.pdf_processor import PDFProcessor
from utils.exceptions import RetrievalError


def _build_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def test_bm25_index_empty_and_validation_errors() -> None:
    with pytest.raises(RetrievalError):
        BM25SearchIndex(default_top_k=0)

    index = BM25SearchIndex()
    assert index.is_empty is True

    with pytest.raises(RetrievalError, match="empty"):
        index.search("gradyan inisi")

    with pytest.raises(RetrievalError, match="empty"):
        index.build_index([])


def test_bm25_search_ranking_turkish_apostrophes_and_pdf_isolation() -> None:
    index = BM25SearchIndex(default_top_k=4)
    chunks = [
        TextChunk("c1", "Gradyan inişi optimizasyon ve kayıp azaltma yöntemidir.", 1, 14, 57, {"page_number": 1}),
        TextChunk("c2", "Bayes teoremi koşullu olasılık hesaplar.", 3, 12, 40, {"page_number": 3}),
        TextChunk("c3", "İkili arama ağaçları sıralı veri yapılarıdır.", 5, 13, 45, {"page_number": 5}),
        TextChunk("c4", "Optimizasyon adımları öğrenme oranına bağlıdır.", 2, 13, 47, {"page_number": 2}),
        TextChunk("c5", "Koşullu olasılık bağımsızlık varsayımıyla sadeleşir.", 4, 15, 52, {"page_number": 4}),
    ]
    build_time = index.build_index(chunks, document_hash="hash_pdf_1")
    assert build_time >= 0.0
    assert index.size == 5
    assert index.document_hash == "hash_pdf_1"

    result = index.search(
        query="Bayes'in koşullu olasılık formülü nedir?",
        top_k=2,
        expected_document_hash="hash_pdf_1",
    )
    assert isinstance(result, RetrievalResult)
    assert len(result.matches) == 2
    assert result.retrieval_time_s >= 0.0
    assert {m.chunk.page_number for m in result.matches} == {3, 4}
    assert result.matches[0].rank == 1
    assert result.matches[0].score >= result.matches[1].score > 0.0

    with pytest.raises(RetrievalError, match="different PDF"):
        index.search("Bayes teoremi", expected_document_hash="hash_pdf_2")

    new_chunks = [TextChunk("n1", "Yeni doküman ağaç yapısı.", 1, 8, 25)]
    index.build_index(new_chunks, document_hash="hash_pdf_2")
    assert index.size == 1
    new_res = index.search("Ağaç nedir?", top_k=4, expected_document_hash="hash_pdf_2")
    assert len(new_res.matches) == 1
    assert new_res.matches[0].chunk.chunk_id == "n1"

    index.clear()
    assert index.is_empty is True


def test_pdf_index_pipeline_end_to_end_with_bm25_and_latency_metrics() -> None:
    pages = [
        (
            "Makine Öğrenmesi Ders Notu\n"
            "Gradyan inişi optimizasyon yöntemidir ve kayıp değerini azaltır. " * 4
        ),
        (
            "Olasılık Kuramı Ders Notu\n"
            "Bayes teoremi koşullu olasılık hesabı için kullanılır. " * 4
        ),
    ]
    pdf_bytes = _build_pdf(pages)
    pipeline = PDFIndexPipeline(
        processor=PDFProcessor(),
        chunker=TextChunker(chunk_size=120, chunk_overlap=20),
        search_index=BM25SearchIndex(default_top_k=4),
    )

    bundle = pipeline.process_and_index(pdf_bytes)
    assert isinstance(bundle, IndexedDocumentBundle)
    assert isinstance(bundle.metrics, PDFProcessingMetrics)
    assert bundle.metrics.page_count == 2
    assert bundle.metrics.chunk_count >= 2
    assert bundle.metrics.total_pdf_processing_s >= 0.0

    retrieval = bundle.search_index.search(
        "Bayes teoremi nedir?",
        expected_document_hash=bundle.file_hash,
    )
    assert len(retrieval.matches) >= 1
    assert retrieval.matches[0].chunk.page_number == 2
