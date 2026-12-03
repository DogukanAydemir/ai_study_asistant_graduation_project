"""Core business logic package for PDF processing, chunking, BM25 search, and Gemini AI services."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "PageContent": ("core.pdf_processor", "PageContent"),
    "PDFDocumentData": ("core.pdf_processor", "PDFDocumentData"),
    "PDFProcessor": ("core.pdf_processor", "PDFProcessor"),
    "TextChunk": ("core.chunker", "TextChunk"),
    "TextChunker": ("core.chunker", "TextChunker"),
    "BM25SearchIndex": ("core.bm25_search", "BM25SearchIndex"),
    "RetrievedChunk": ("core.bm25_search", "RetrievedChunk"),
    "RetrievalResult": ("core.bm25_search", "RetrievalResult"),
    "PDFProcessingMetrics": ("core.metrics", "PDFProcessingMetrics"),
    "IndexedDocumentBundle": ("core.metrics", "IndexedDocumentBundle"),
    "PDFIndexPipeline": ("core.metrics", "PDFIndexPipeline"),
    "LectureSummarizer": ("core.summarizer", "LectureSummarizer"),
    "SummaryResult": ("core.summarizer", "SummaryResult"),
    "ShortSummaryResult": ("core.summarizer", "ShortSummaryResult"),
    "DetailedSummaryResult": ("core.summarizer", "DetailedSummaryResult"),
    "TokenUsage": ("core.summarizer", "TokenUsage"),
    "OutputValidator": ("core.output_validator", "OutputValidator"),
    "SourceCitation": ("core.output_validator", "SourceCitation"),
    "RAGQuestionAnswerer": ("core.question_answering", "RAGQuestionAnswerer"),
    "QAAnswer": ("core.question_answering", "QAAnswer"),
    "QuizGenerator": ("core.quiz_generator", "QuizGenerator"),
    "QuizQuestion": ("core.quiz_generator", "QuizQuestion"),
    "QuizResult": ("core.quiz_generator", "QuizResult"),
    "QuizEvaluationResult": ("core.quiz_generator", "QuizEvaluationResult"),
    "SummaryPDFExporter": ("core.pdf_exporter", "SummaryPDFExporter"),
    "DocumentSessionState": ("core.session_manager", "DocumentSessionState"),
    "SessionManager": ("core.session_manager", "SessionManager"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    module_path, attr_name = _EXPORTS[name]
    module = import_module(module_path)
    return getattr(module, attr_name)
