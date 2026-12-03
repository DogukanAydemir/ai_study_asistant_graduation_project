"""Tests for Phase 10 Turkish test PDF corpus and PipelineEvaluator (Gemini + BM25)."""

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.llm.gemini_provider import GeminiProvider
from core.pdf_processor import PDFProcessor
from core.quiz_generator import QuizGenerator
from eval.benchmark import EvaluationQuestion, PipelineEvaluator
from utils.exceptions import ChunkingError, InvalidPDFError, ScannedPDFError


def _build_scripted_json_payload(schema_name: str) -> dict[str, Any]:
    if schema_name == "_ShortSummaryWireSchema":
        return {
            "summary": "Bu ders notu denetimli öğrenme ve optimizasyon temellerini özetler.",
            "key_points": ["Doğrusal regresyon sürekli hedefleri tahmin eder."],
        }
    if schema_name == "_DetailedSummaryWireSchema":
        return {
            "summary": "## Bölüm 1\nDenetimli öğrenme, lojistik regresyon ve çapraz doğrulama.",
            "key_points": ["L2 düzenlileştirme aşırı öğrenmeyi azaltır."],
            "key_definitions": [
                {"term": "Sigmoid", "definition": "Olasılık değeri üreten aktivasyon fonksiyonu."}
            ],
        }
    if schema_name == "_ChunkNotesSchema":
        return {
            "dense_notes": "Yoğun teknik notlar.",
            "preserved_formulas_and_facts": ["L(w) kayıp fonksiyonu"],
            "extracted_definitions": [],
        }
    if schema_name == "_QAStructuredResponse":
        return {
            "answer": "Doğrusal regresyon sürekli hedefleri tahmin eder.",
            "has_sufficient_context": True,
        }
    if schema_name == "_QuizWireSchema":
        return {
            "questions": [
                {
                    "question": f"Soru {i}: İlgili kavram hangisidir?",
                    "option_a": f"Doğru cevap {i}",
                    "option_b": f"Yanlış B-{i}",
                    "option_c": f"Yanlış C-{i}",
                    "option_d": f"Yanlış D-{i}",
                    "correct_option": "A",
                    "explanation": "Metne dayalı açıklama.",
                    "source_quote": "Kaynak alıntısı.",
                    "page_number": 1,
                }
                for i in range(1, 6)
            ]
        }
    raise ValueError(f"Unexpected schema: {schema_name}")


def _make_mock_gemini() -> GeminiProvider:
    def generate_content(**kwargs: Any) -> Any:
        schema = kwargs["config"].response_schema
        payload = _build_scripted_json_payload(schema.__name__)
        return SimpleNamespace(
            parsed=schema.model_validate(payload),
            text=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=40,
                total_token_count=140,
            ),
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return GeminiProvider(api_key="test-gemini", model="gemini-3.8-flash", client=client)


def test_turkish_corpus_files_exist_and_trigger_expected_behaviors() -> None:
    base_dir = Path("test_documents")
    expected_files = [
        "01_short_lecture_notes.pdf",
        "02_long_multipage_notes.pdf",
        "03_headed_and_defined_notes.pdf",
        "04_formula_lecture_notes.pdf",
        "05_header_footer_cleanup.pdf",
        "06_insufficient_text.pdf",
        "07_scanned_empty_text.pdf",
        "08_corrupted_pdf.pdf",
    ]
    processor = PDFProcessor()
    lang_checks = {
        "tr": ("XYZ ÜNİVERSİTESİ", "CAP teoremi"),
        "en": ("XYZ UNIVERSITY", "CAP theorem"),
    }

    for lang, (stripped_header, expected_body) in lang_checks.items():
        corpus_dir = base_dir / lang
        for name in expected_files:
            assert (corpus_dir / name).exists(), f"Missing {lang} corpus file: {name}"

        hf_doc = processor.extract((corpus_dir / "05_header_footer_cleanup.pdf").read_bytes())
        assert hf_doc.page_count == 3
        assert stripped_header not in hf_doc.cleaned_text
        assert expected_body in hf_doc.cleaned_text

        short_doc = processor.extract((corpus_dir / "06_insufficient_text.pdf").read_bytes())
        with pytest.raises(ChunkingError):
            QuizGenerator(provider=_make_mock_gemini()).generate_quiz(short_doc)

        with pytest.raises(ScannedPDFError):
            processor.extract((corpus_dir / "07_scanned_empty_text.pdf").read_bytes())

        with pytest.raises(InvalidPDFError):
            processor.extract((corpus_dir / "08_corrupted_pdf.pdf").read_bytes())


def test_pipeline_evaluator_runs_gemini_bm25_and_exports_reports(tmp_path: Path) -> None:
    base_dir = Path("test_documents")
    evaluator = PipelineEvaluator()
    gemini = _make_mock_gemini()

    documents = [
        (
            base_dir / "tr" / "01_short_lecture_notes.pdf",
            [
                EvaluationQuestion(
                    question="Doğrusal regresyon neyi tahmin eder?",
                    expected_page=1,
                    expected_keyword="sürekli",
                )
            ],
        ),
        (
            base_dir / "en" / "04_formula_lecture_notes.pdf",
            [
                EvaluationQuestion(
                    question="What is the Mean Squared Error loss function?",
                    expected_page=1,
                    expected_keyword="regression",
                )
            ],
        ),
    ]

    records = evaluator.evaluate_documents(
        provider=gemini,
        documents=documents,
        output_dir=tmp_path,
    )

    assert len(records) == 2
    assert {r.provider_name for r in records} == {"gemini"}

    for rec in records:
        assert rec.pdf_processing_s > 0.0
        assert rec.short_summary_s >= 0.0
        assert rec.detailed_summary_s >= 0.0
        assert rec.qa_retrieval_s >= 0.0
        assert rec.qa_answer_s >= 0.0
        assert rec.qa_retrieval_hit_rate == 1.0
        assert rec.quiz_valid is True
        assert rec.total_tokens > 0

    csv_path = tmp_path / "benchmark_pipeline_results.csv"
    md_path = tmp_path / "benchmark_pipeline_thesis_table.md"
    assert csv_path.exists()
    assert md_path.exists()

    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        assert len(rows) == 2

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Provider Averages" in md_text
    assert "**gemini**" in md_text
