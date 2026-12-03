"""Comprehensive unit tests for PDF processing, validation, chunking, summarization, and evaluation."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fitz
import pytest

from core.chunker import TextChunker
from core.pdf_processor import PDFDocumentData, PDFProcessor
from core.summarizer import (
    LectureSummarizer,
    SummaryResult,
    _ChunkNotesSchema,
    _DefinitionEntry,
    _SummaryWireSchema,
)
from eval.benchmark import BenchmarkRecord, JudgeScores, SummaryEvaluator
from utils.exceptions import (
    ChunkingError,
    InvalidPDFError,
    ScannedPDFError,
    SummarizationAPIError,
)
from utils.validators import PDFValidator


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory PDF from a list of per-page text strings using PyMuPDF."""
    doc = fitz.open()
    try:
        for page_text in pages:
            page = doc.new_page()
            if page_text:
                page.insert_text((72, 72), page_text)
        return doc.tobytes()
    finally:
        doc.close()


class _FakeGeminiModels:
    """Mock replacement for ``client.models`` supporting scripted ``generate_content`` calls."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def _make_mock_client(responses: list[Any]) -> tuple[Any, _FakeGeminiModels]:
    """Build a minimal mock Gemini client recording ``models.generate_content`` calls."""
    models = _FakeGeminiModels(responses)
    client = SimpleNamespace(models=models)
    return client, models


def _make_parsed_response(
    parsed_obj: Any,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
) -> Any:
    """Create a mock Gemini GenerateContentResponse object."""
    return SimpleNamespace(
        parsed=parsed_obj,
        text=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            total_token_count=prompt_tokens + completion_tokens,
        ),
    )


def test_sanitize_text_merges_hyphens_strips_page_numbers_and_preserves_paragraphs() -> None:
    """Verify sanitize_text merges hyphenated line breaks, strips page numbers, and keeps paragraph breaks."""
    raw = (
        "CS101 Lecture Notes\n\n"
        "Page 1 of 10\n\n"
        "1. Introduction\n"
        "Artificial intel-\nligence enables auto-\nmated sum-\nmarization.\n\n\n\n"
        "   Multiple    spaces   here.\n"
        "- 1 -\n"
        "Slide 2\n"
        "42\n"
        "3 / 10\n"
        "Second paragraph stays separated."
    )

    cleaned = PDFProcessor.sanitize_text(raw)

    assert "intelligence" in cleaned
    assert "automated" in cleaned
    assert "summarization" in cleaned
    assert "1. Introduction" in cleaned
    assert "Page 1 of 10" not in cleaned
    assert "- 1 -" not in cleaned
    assert "Slide 2" not in cleaned
    assert "3 / 10" not in cleaned
    assert "\n42\n" not in cleaned
    assert "Multiple spaces here." in cleaned
    assert "\n\n\n" not in cleaned
    assert "1. Introduction\n" in cleaned
    assert "\n\nSecond paragraph stays separated." in cleaned


def test_validator_rejects_empty_and_corrupted_pdfs() -> None:
    """Verify PDFValidator raises InvalidPDFError for empty, non-PDF, and corrupted inputs."""
    validator = PDFValidator()

    with pytest.raises(InvalidPDFError):
        validator.validate_bytes(b"")

    with pytest.raises(InvalidPDFError):
        validator.validate_bytes(b"This is definitely not a PDF file.")

    with pytest.raises(InvalidPDFError):
        validator.validate_bytes(b"%PDF-1.7\nbroken-xref")


def test_scanned_pdf_raises_scanned_pdf_error() -> None:
    """Verify scanned or image-only PDFs raise ScannedPDFError during extraction."""
    # Fewer than 100 characters on a 1-page PDF mimics a scanned/image-only document.
    scanned_bytes = _build_pdf_bytes(["   1   "])
    processor = PDFProcessor()

    with pytest.raises(ScannedPDFError, match="text-based PDFs only"):
        processor.extract(scanned_bytes)


def test_pdf_processor_extracts_valid_multipage_document_and_strips_repeated_headers() -> None:
    """Verify multipage PDF extraction computes document stats and strips repeated headers/footers."""
    pages = [
        (
            "UNIVERSITY COURSE HEADER\n"
            "Lecture 1 discusses gradient descent optimization.\n"
            "Parameters update opposite to the gradient direction to minimize loss.\n"
            "CONFIDENTIAL FOOTER\n"
            "1"
        ),
        (
            "UNIVERSITY COURSE HEADER\n"
            "Lecture 2 covers stochastic mini-batch updates.\n"
            "Smaller batches introduce helpful regularization noise during training.\n"
            "CONFIDENTIAL FOOTER\n"
            "2"
        ),
        (
            "UNIVERSITY COURSE HEADER\n"
            "Lecture 3 introduces Adam adaptive moment estimation.\n"
            "Exponentially decaying averages stabilize learning rates per parameter.\n"
            "CONFIDENTIAL FOOTER\n"
            "3"
        ),
    ]
    pdf_bytes = _build_pdf_bytes(pages)

    processor = PDFProcessor()
    result = processor.extract(pdf_bytes)

    assert isinstance(result, PDFDocumentData)
    assert result.page_count == 3
    assert result.word_count > 30
    assert result.char_count == len(result.cleaned_text)
    assert result.avg_chars_per_page >= 100.0
    assert "UNIVERSITY COURSE HEADER" not in result.cleaned_text
    assert "CONFIDENTIAL FOOTER" not in result.cleaned_text
    assert "gradient descent optimization" in result.cleaned_text


def test_text_chunker_validation_errors() -> None:
    """Verify TextChunker rejects invalid chunk sizes, overlaps, and blank text."""
    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=100, chunk_overlap=100)

    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    with pytest.raises(ChunkingError):
        chunker.split_text("   \n\n  ")


def test_text_chunker_respects_token_bounds_and_overlap() -> None:
    """Verify TextChunker enforces max token bounds and maintains overlap between adjacent chunks."""
    chunker = TextChunker(chunk_size=60, chunk_overlap=15)
    paragraphs = [
        (
            f"Paragraph {i}: Backpropagation computes partial derivatives efficiently using "
            "the chain rule across layered computational graphs."
        )
        for i in range(1, 10)
    ]
    text = "\n\n".join(paragraphs)

    chunks = chunker.split_text(text)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunker.count_tokens(chunk) <= 60
        assert len(chunk) > 0

    # Verify adjacent chunks share overlapping context when split across paragraphs.
    assert any(
        word in chunks[1]
        for word in chunks[0].split()[-10:]
    )


def test_summarizer_single_pass_pipeline() -> None:
    """Verify single-pass summarization maps definitions and records token usage."""
    wire_summary = _SummaryWireSchema(
        short_summary="Overview of gradient descent optimization.",
        detailed_summary="Detailed discussion of loss minimization and learning rates.",
        key_points=["Updates follow negative gradient", "Learning rate controls step size"],
        key_definitions=[
            _DefinitionEntry(
                term="Gradient Descent",
                definition="First-order iterative optimization algorithm.",
            )
        ],
    )
    client, completions = _make_mock_client(
        [_make_parsed_response(wire_summary, prompt_tokens=200, completion_tokens=80)]
    )

    summarizer = LectureSummarizer(api_key="test-key", base_delay=0.0, client=client)
    result = summarizer.summarize(["Single chunk lecture text on gradient descent."])

    assert isinstance(result, SummaryResult)
    assert result.short_summary == "Overview of gradient descent optimization."
    assert result.key_definitions == {
        "Gradient Descent": "First-order iterative optimization algorithm."
    }
    assert len(completions.calls) == 1
    assert summarizer.last_usage.prompt_tokens == 200
    assert summarizer.last_usage.completion_tokens == 80
    assert summarizer.last_usage.total_tokens == 280


def test_summarizer_map_reduce_pipeline() -> None:
    """Verify multi-chunk summarization runs Map then Reduce and aggregates token usage."""
    map_1 = _ChunkNotesSchema(
        dense_notes="Chunk 1 covers tokenization and BPE.",
        preserved_formulas_and_facts=["Vocabulary size V"],
        extracted_definitions=[
            _DefinitionEntry(term="Token", definition="Subword text unit.")
        ],
    )
    map_2 = _ChunkNotesSchema(
        dense_notes="Chunk 2 covers attention mechanisms.",
        preserved_formulas_and_facts=["Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V"],
        extracted_definitions=[
            _DefinitionEntry(term="Self-Attention", definition="Sequence-to-sequence weighting.")
        ],
    )
    reduced = _SummaryWireSchema(
        short_summary="Lecture covers tokenization and self-attention.",
        detailed_summary="First, BPE tokenization splits text; second, scaled dot-product attention computes context.",
        key_points=["BPE limits vocabulary size", "Scaled dot-product attention uses sqrt(d_k)"],
        key_definitions=[
            _DefinitionEntry(term="Token", definition="Subword text unit."),
            _DefinitionEntry(term="Self-Attention", definition="Sequence-to-sequence weighting."),
        ],
    )

    client, completions = _make_mock_client(
        [
            _make_parsed_response(map_1, prompt_tokens=150, completion_tokens=40),
            _make_parsed_response(map_2, prompt_tokens=160, completion_tokens=45),
            _make_parsed_response(reduced, prompt_tokens=220, completion_tokens=90),
        ]
    )

    summarizer = LectureSummarizer(api_key="test-key", base_delay=0.0, client=client)
    result = summarizer.summarize(["Chunk 1 content", "Chunk 2 content"])

    assert len(completions.calls) == 3
    reduce_user_prompt = completions.calls[2]["contents"]
    assert "Attention(Q,K,V)" in reduce_user_prompt
    assert "Chunk 1 covers tokenization and BPE." in reduce_user_prompt
    assert result.key_definitions["Token"] == "Subword text unit."
    assert result.key_definitions["Self-Attention"] == "Sequence-to-sequence weighting."
    assert summarizer.last_usage.total_tokens == 150 + 40 + 160 + 45 + 220 + 90


def test_summarizer_retries_and_raises_summarization_api_error() -> None:
    """Verify transient API errors are retried up to max_retries before raising SummarizationAPIError."""
    wire_summary = _SummaryWireSchema(
        short_summary="Recovered summary.",
        detailed_summary="Recovered detailed summary.",
        key_points=["Point 1"],
        key_definitions=[],
    )
    # Two transient errors followed by success on the 3rd attempt (within max_retries=3).
    client_recover, completions_recover = _make_mock_client(
        [
            RuntimeError("Rate limit"),
            RuntimeError("Timeout"),
            _make_parsed_response(wire_summary),
        ]
    )
    summarizer = LectureSummarizer(
        api_key="test-key",
        max_retries=3,
        base_delay=0.0,
        client=client_recover,
    )
    recovered = summarizer.summarize(["Valid lecture chunk"])
    assert recovered.short_summary == "Recovered summary."
    assert len(completions_recover.calls) == 3

    # Four consecutive failures exceed max_retries=3 and must raise SummarizationAPIError.
    client_fail, _ = _make_mock_client(
        [
            RuntimeError("Fail 1"),
            RuntimeError("Fail 2"),
            RuntimeError("Fail 3"),
            RuntimeError("Fail 4"),
        ]
    )
    failing_summarizer = LectureSummarizer(
        api_key="test-key",
        max_retries=3,
        base_delay=0.0,
        client=client_fail,
    )
    with pytest.raises(SummarizationAPIError, match="failed after 4 attempts"):
        failing_summarizer.summarize(["Valid lecture chunk"])


def test_summarizer_requires_api_key_when_no_client() -> None:
    """Verify SummarizationAPIError is raised when both API key and client are missing."""
    summarizer = LectureSummarizer(api_key="", client=None)
    with pytest.raises(SummarizationAPIError):
        summarizer.summarize(["Some lecture notes."])


def test_summary_evaluator_rouge_judge_and_exports(tmp_path: Path) -> None:
    """Verify SummaryEvaluator computes ROUGE scores, runs LLM-as-a-Judge, and exports CSV/Markdown."""
    lecture_text = (
        "Linear regression models the linear relationship between input features X and "
        "continuous target values y using ordinary least squares minimization. "
    ) * 4
    pdf_path = tmp_path / "lecture_01.pdf"
    pdf_path.write_bytes(_build_pdf_bytes([lecture_text]))

    wire_summary = _SummaryWireSchema(
        short_summary="Linear regression models X to y via least squares.",
        detailed_summary="Linear regression models the linear relationship between input features X and target values y using ordinary least squares.",
        key_points=["Minimizes squared residuals"],
        key_definitions=[
            _DefinitionEntry(
                term="Linear Regression",
                definition="Linear mapping from input features to continuous targets.",
            )
        ],
    )
    sum_client, _ = _make_mock_client(
        [_make_parsed_response(wire_summary, prompt_tokens=300, completion_tokens=100)]
    )
    judge_client, _ = _make_mock_client(
        [
            _make_parsed_response(
                JudgeScores(
                    faithfulness_score=5,
                    coverage_score=4,
                    clarity_score=5,
                    rationale="Well grounded and clear.",
                )
            )
        ]
    )

    summarizer = LectureSummarizer(api_key="test-key", base_delay=0.0, client=sum_client)
    evaluator = SummaryEvaluator(
        summarizer=summarizer,
        judge_client=judge_client,
    )

    reference = (
        "Linear regression models the linear relationship between features X and "
        "continuous targets y using ordinary least squares."
    )
    results_dir = tmp_path / "results"
    records = evaluator.evaluate_dataset(
        samples=[(pdf_path, reference)],
        output_dir=results_dir,
        run_judge=True,
    )

    assert len(records) == 1
    rec: BenchmarkRecord = records[0]
    assert rec.rouge_1 is not None and rec.rouge_1 > 0.7
    assert rec.rouge_2 is not None and rec.rouge_2 > 0.5
    assert rec.rouge_l is not None and rec.rouge_l > 0.7
    assert rec.faithfulness_score == 5
    assert rec.coverage_score == 4
    assert rec.clarity_score == 5
    assert rec.total_tokens == 400

    csv_file = results_dir / "benchmark_results.csv"
    md_file = results_dir / "thesis_table.md"
    assert csv_file.exists()
    assert md_file.exists()
    md_content = md_file.read_text(encoding="utf-8")
    assert "lecture_01.pdf" in md_content
    assert "Mean (n=1)" in md_content
