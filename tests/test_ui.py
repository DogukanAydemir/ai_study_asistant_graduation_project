"""Headless Streamlit UI tests (AppTest) for app.py, ui_config.py, and ui_styles.py."""

import re
from pathlib import Path
from typing import Any, TypeVar

import pymupdf
import pytest
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

import ui_config
import ui_styles
from core.bm25_search import BM25SearchIndex, RetrievalResult
from core.chunker import TextChunk
from core.llm.gemini_provider import (
    GeminiProvider,
    LLMStructuredResponse,
    LLMTextResponse,
    ModelInfo,
    ProviderHealth,
    ProviderTokenUsage,
)
from core.metrics import IndexedDocumentBundle, PDFIndexPipeline
from core.output_validator import SourceCitation
from core.pdf_exporter import SummaryPDFExporter
from core.pdf_processor import PDFDocumentData, PageContent
from core.question_answering import QAAnswer, RAGQuestionAnswerer
from core.quiz_generator import QuizGenerator, QuizQuestion, QuizResult
from core.session_manager import DocumentSessionState, SessionManager
from core.summarizer import DetailedSummaryResult, LectureSummarizer, ShortSummaryResult
from utils.exceptions import LectureSummarizerError, ScannedPDFError, SummarizationAPIError

_TModel = TypeVar("_TModel", bound=BaseModel)

_ROOT = Path(__file__).resolve().parent.parent


class _MockProvider:
    """Mock LLM provider supplying health_check and model_info responses."""

    def __init__(self, available: bool = True, provider_name: str = "gemini") -> None:
        self._available = available
        self._provider_name = provider_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            provider_name=self._provider_name,
            model_name="mock-model",
            is_available=self._available,
            message="OK" if self._available else "Missing key",
        )

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            provider_name=self._provider_name,
            model_name="mock-model",
            supports_structured_output=True,
            is_configured=self._available,
        )


def _seed_ready_document(session_store: Any, file_hash: str = "hash_ui_01") -> DocumentSessionState:
    """Populate SessionManager with a ready-to-use document state for UI tests."""
    pages = (
        PageContent(page_number=1, text="Gradyan inişi optimizasyon temelidir.", char_count=37, word_count=5),
        PageContent(page_number=2, text="Bayes teoremi koşullu olasılığı hesaplar.", char_count=41, word_count=5),
    )
    pdf_data = PDFDocumentData(
        page_count=2,
        word_count=10,
        char_count=78,
        avg_chars_per_page=39.0,
        cleaned_text="Gradyan inişi optimizasyon temelidir.\n\nBayes teoremi koşullu olasılığı hesaplar.",
        pages=pages,
    )
    chunks = [
        TextChunk("c1", pages[0].text, page_number=1, token_count=8, char_count=pages[0].char_count),
        TextChunk("c2", pages[1].text, page_number=2, token_count=9, char_count=pages[1].char_count),
    ]
    manager = SessionManager(backing_store=session_store)
    doc_state = manager.switch_document(file_hash=file_hash, filename="ders_ui_test.pdf")
    doc_state.pdf_data = pdf_data
    doc_state.chunks = chunks
    doc_state.search_index = object()
    doc_state.metrics = {
        "extraction_time_s": 0.12,
        "chunking_time_s": 0.05,
        "index_build_time_s": 0.02,
        "total_processing_time_s": 0.4,
    }
    return doc_state


def _sample_quiz() -> QuizResult:
    questions = [
        QuizQuestion(
            question_number=i,
            question=f"Soru {i}: Makine öğrenmesi kavramı hangisidir?",
            options={
                "A": f"Doğru seçenek {i}",
                "B": f"Çeldirici B {i}",
                "C": f"Çeldirici C {i}",
                "D": f"Çeldirici D {i}",
            },
            correct_option="A",
            explanation=f"Açıklama {i}: Kaynak metne göre A şıkkı doğrudur.",
            source_quote="Gradyan inişi optimizasyon temelidir.",
            page_number=1,
        )
        for i in range(1, 6)
    ]
    return QuizResult(questions=questions, latency_s=0.35, provider_name="gemini", model_name="mock-model")


def _all_markdown(at: AppTest) -> str:
    return "\n".join(el.value for el in at.markdown)


def _body_markdown(at: AppTest) -> str:
    """Return rendered markdown elements excluding the injected <style> block."""
    return "\n".join(el.value for el in at.markdown if "<style>" not in el.value)


def test_ui_config_and_styles_token_symmetry_and_completeness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify theme token symmetry, TR/EN key parity, CSS class coverage, and custom CSS injection."""
    dark = ui_config.THEMES["dark"]
    light = ui_config.THEMES["light"]

    assert set(dark.keys()) == set(light.keys())
    assert dark["hover_text"] == "#181818"
    assert light["hover_text"] == "#181818"

    assert set(ui_config.TEXTS.keys()) == {"tr", "en"}
    assert set(ui_config.TEXTS["tr"].keys()) == set(ui_config.TEXTS["en"].keys())
    assert ui_config.SETTINGS["default_language"] == "tr"
    assert ui_config.get_text("hero_title") == ui_config.TEXTS["tr"]["hero_title"]
    assert ui_config.get_text("hero_title", "en") == ui_config.TEXTS["en"]["hero_title"]
    assert ui_config.get_text("hero_title", "de") == ui_config.TEXTS["tr"]["hero_title"]
    assert ui_config.get_text("non_existent_key_xyz", "en") == "non_existent_key_xyz"

    app_src = (_ROOT / "app.py").read_text(encoding="utf-8")
    styles_src = (_ROOT / "ui_styles.py").read_text(encoding="utf-8")
    combined_ui = app_src + "\n" + styles_src

    assert not re.findall(r"#[0-9A-Fa-f]{6}\b", app_src)

    assert [k for k in ui_config.SETTINGS if k not in combined_ui] == []
    assert [k for k in ui_config.TEXTS["tr"] if k not in combined_ui] == []

    defined_classes = set(re.findall(r"\.(asa-[a-z0-9-]+)", styles_src))
    used_classes = set(re.findall(r"asa-[a-z0-9-]+", app_src))
    missing = used_classes - defined_classes
    assert not missing, f"Missing CSS definitions for: {missing}"

    captured: list[str] = []
    monkeypatch.setattr(ui_styles.st, "markdown", lambda body, unsafe_allow_html=False: captured.append(body))

    ui_styles.inject_custom_css("dark")
    ui_styles.inject_custom_css("light")
    ui_styles.inject_custom_css("nonexistent_theme")
    monkeypatch.setitem(ui_styles.SETTINGS, "enable_animations", False)
    ui_styles.inject_custom_css("dark")

    assert "--bg: #181818;" in captured[0]
    assert "--bg: #F3F4F6;" in captured[1]
    assert "linear-gradient(135deg, var(--accent-2) 0%, var(--accent-1) 100%)" in captured[1]
    assert "--bg: #181818;" in captured[2]
    assert "transition: none;" in captured[3]


def test_ui_empty_state_theme_toggle_and_provider_offline_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify empty-state lockouts, dark/light theme toggling, and missing-key lockouts."""
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True, provider_name="gemini").health_check(),
    )

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    at.run()

    assert len(at.exception) == 0
    assert [sb.key for sb in at.selectbox] == ["select_model", "select_language"]
    md_empty = _body_markdown(at)
    assert "asa-dot asa-dot-ok" in md_empty
    assert "Gemini · Hazır" in md_empty
    assert "asa-hero-compact" not in md_empty
    assert ui_config.get_text("hero_subtitle", "tr") in md_empty
    assert f"En fazla {ui_config.SETTINGS['max_pdf_pages']} sayfa" in md_empty
    assert "asa-metric-grid" not in md_empty

    for btn_key in ("btn_short_sum", "btn_detailed_sum", "btn_gen_quiz"):
        assert at.button(key=btn_key).disabled is True
    assert at.button(key="btn_theme").disabled is False
    assert at.button(key="btn_reset_session").disabled is True

    at.button(key="btn_theme").click().run()
    assert at.session_state["theme_mode"] == "light"
    assert at.button(key="btn_theme").label == ui_config.get_text("theme_to_dark", "tr")
    assert "--bg: #F3F4F6;" in _all_markdown(at)

    at.button(key="btn_theme").click().run()
    assert at.session_state["theme_mode"] == "dark"
    assert "--bg: #181818;" in _all_markdown(at)

    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=False, provider_name="gemini").health_check(),
    )
    at_offline = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    _seed_ready_document(at_offline.session_state)
    at_offline.run()

    md_offline = _all_markdown(at_offline)
    assert "asa-dot asa-dot-err" in md_offline
    assert "Gemini · Anahtar Eksik" in md_offline
    assert at_offline.button(key="btn_short_sum").disabled is True
    assert at_offline.button(key="btn_detailed_sum").disabled is True
    assert at_offline.button(key="btn_gen_quiz").disabled is True
    assert any(ui_config.get_text("lock_reason_provider", "tr") in c.value for c in at_offline.caption)


def test_ui_ready_state_overview_summaries_and_cached_pdf_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ready-state overview metrics, summary generation, and cached PDF export reuse."""
    monkeypatch.setitem(ui_config.SETTINGS, "stream_delay_s", 0.0)
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True).health_check(),
    )
    monkeypatch.setattr(
        LectureSummarizer,
        "generate_short_summary",
        lambda self, doc, language="tr": ShortSummaryResult(
            summary="Kısa özet: Gradyan inişi kaybı azaltır.",
            key_points=["Öğrenme oranı yakınsamayı belirler."],
            latency_s=0.2,
        ),
    )
    monkeypatch.setattr(
        LectureSummarizer,
        "generate_detailed_summary",
        lambda self, doc, language="tr": DetailedSummaryResult(
            summary="## Optimizasyon\nDetaylı ders açıklaması.",
            key_points=["Bayes teoremi olasılığı günceller."],
            key_definitions={"Gradyan": "Fonksiyonun en hızlı artış yönünü gösteren vektördür."},
            latency_s=0.4,
        ),
    )

    export_calls = {"short": 0}
    orig_export_short = SummaryPDFExporter.export_short_summary

    def _spied_export_short(
        self: SummaryPDFExporter,
        summary: ShortSummaryResult,
        source_filename: str,
        page_count: int | None = None,
        language: str = "tr",
    ) -> bytes:
        export_calls["short"] += 1
        return orig_export_short(self, summary, source_filename, page_count, language=language)

    monkeypatch.setattr(SummaryPDFExporter, "export_short_summary", _spied_export_short)

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    _seed_ready_document(at.session_state)
    at.run()

    md_ready = _body_markdown(at)
    assert "asa-hero-compact" in md_ready
    assert "ders_ui_test.pdf" in md_ready
    assert ui_config.get_text("ready_badge", "tr") in md_ready
    assert "asa-metric-grid" in md_ready
    assert at.button(key="btn_replace").disabled is False
    assert at.button(key="btn_short_sum").disabled is False
    assert at.button(key="btn_detailed_sum").disabled is False

    at.button(key="btn_short_sum").click().run()
    assert at.session_state["is_busy"] is False
    assert export_calls["short"] == 1
    assert "Öğrenme oranı yakınsamayı belirler." in _all_markdown(at)

    at.button(key="btn_theme").click().run()
    assert export_calls["short"] == 1
    assert "Kısa özet: Gradyan inişi kaybı azaltır." in _all_markdown(at)

    at.button(key="btn_detailed_sum").click().run()
    assert at.session_state["is_busy"] is False
    assert "asa-def-box" in _all_markdown(at)
    assert "Gradyan:" in _all_markdown(at)


def test_ui_action_error_and_upload_error_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify action error persistence across reruns and PDF upload error recovery."""
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True).health_check(),
    )

    def _fail_summary(self: LectureSummarizer, doc: Any, language: str = "tr") -> ShortSummaryResult:
        raise SummarizationAPIError("Rate limit 429 exceeded")

    monkeypatch.setattr(LectureSummarizer, "generate_short_summary", _fail_summary)

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    _seed_ready_document(at.session_state)
    at.run()

    at.button(key="btn_short_sum").click().run()
    assert len(at.exception) == 0
    assert at.session_state["is_busy"] is False
    assert any(ui_config.get_text("err_api_quota", "tr") in err.value for err in at.error)

    def _fail_ingest(self: PDFIndexPipeline, file_bytes: bytes, file_hash: str | None = None, on_step: Any = None) -> IndexedDocumentBundle:
        raise ScannedPDFError("Taranmış PDF tespit edildi; yalnızca metin tabanlı PDF yükleyin.")

    monkeypatch.setattr(PDFIndexPipeline, "process_and_index", _fail_ingest)

    at_err = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    at_err.session_state["is_busy"] = True
    at_err.session_state["pending_action"] = ("ingest_pdf", (b"%PDF-1.7", "bad_hash", "scanned.pdf"))
    at_err.run()

    assert at_err.session_state["is_busy"] is False
    md_err = _all_markdown(at_err)
    assert "asa-error-card" in md_err
    assert "Taranmış PDF tespit edildi" in md_err

    at_err.button(key="btn_retry_pdf").click().run()
    assert at_err.session_state["upload_error"] == ""
    assert "asa-upload-zone" in _all_markdown(at_err)


def test_ui_rag_qa_chat_and_quiz_interactive_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify end-to-end RAG QA chat submission and 5-question interactive quiz grading."""
    monkeypatch.setitem(ui_config.SETTINGS, "stream_delay_s", 0.0)
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True).health_check(),
    )
    monkeypatch.setattr(
        RAGQuestionAnswerer,
        "answer_question",
        lambda self, question, document_hash, language="tr": QAAnswer(
            question=question,
            answer="Bayes teoremi koşullu olasılığı ters çevirerek hesaplar.",
            has_sufficient_context=True,
            page_numbers=(2,),
            citations=(
                SourceCitation(
                    page_number=2,
                    chunk_id="c2",
                    score=0.92,
                    excerpt="Bayes teoremi koşullu olasılığı hesaplar.",
                ),
            ),
        ),
    )
    monkeypatch.setattr(QuizGenerator, "generate_quiz", lambda self, doc, language="tr": _sample_quiz())

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    _seed_ready_document(at.session_state)
    at.run()

    at.text_input[0].set_value("   ").run()
    qa_submit = next(b for b in at.button if "qa_form" in b.key)
    qa_submit.click().run()
    assert any(ui_config.get_text("chat_empty_warn", "tr") in w.value for w in at.warning)

    at.text_input[0].set_value("Bayes teoremi nedir?").run()
    qa_submit = next(b for b in at.button if "qa_form" in b.key)
    qa_submit.click().run()
    assert at.session_state["is_busy"] is False
    md_qa = _all_markdown(at)
    assert "Bayes teoremi nedir?" in md_qa
    assert "Sayfa 2" in md_qa
    assert any("Sayfa 2" in ex.label for ex in at.expander)

    at.button(key="btn_gen_quiz").click().run()
    assert len(at.radio) == 5
    assert all(r.value is None for r in at.radio)

    quiz_submit = next(b for b in at.button if "quiz_form" in b.key)
    quiz_submit.click().run()
    assert any(ui_config.get_text("quiz_incomplete_warn", "tr") in w.value for w in at.warning)

    for r in at.radio:
        r.set_value("A")
    quiz_submit = next(b for b in at.button if "quiz_form" in b.key)
    quiz_submit.click().run()

    md_quiz = _all_markdown(at)
    assert "asa-quiz-result-card" in md_quiz
    assert "5 / 5 (%100)" in md_quiz
    assert any(ex.label == ui_config.get_text("quiz_answer_key_title", "tr") for ex in at.expander)
    assert at.button(key="btn_regen_quiz").disabled is False


def test_ui_replace_pdf_and_reset_session_clear_all_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Replace PDF and Reset Session clear all document state and caches."""
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True).health_check(),
    )

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    _seed_ready_document(at.session_state, file_hash="hash_clear_1")
    at.session_state["active_quiz_evaluation"] = "dummy-eval"
    at.session_state["summary_export_cache"] = {("hash_clear_1", "dl_short", 1, "tr"): b"%PDF"}
    at.session_state["action_error"] = "Stale error"
    at.run()

    at.button(key="btn_replace").click().run()
    assert "active_quiz_evaluation" in at.session_state
    at.button(key="btn_cancel_replace").click().run()
    assert "active_quiz_evaluation" in at.session_state

    at.button(key="btn_replace").click().run()
    at.button(key="btn_confirm_replace").click().run()
    assert "active_quiz_evaluation" not in at.session_state
    assert "summary_export_cache" not in at.session_state
    assert at.session_state["action_error"] == ""
    assert "asa-upload-zone" in _all_markdown(at)
    assert any(ui_config.get_text("toast_pdf_replaced", "tr") in t.value for t in at.toast)

    _seed_ready_document(at.session_state, file_hash="hash_clear_2")
    at.session_state["active_quiz_evaluation"] = "dummy-eval-2"
    at.run()
    assert "asa-ready-card" in _all_markdown(at)

    at.button(key="btn_reset_session").click().run()
    assert "active_quiz_evaluation" in at.session_state
    at.button(key="btn_confirm_reset").click().run()
    assert "active_quiz_evaluation" not in at.session_state
    assert "asa-upload-zone" in _all_markdown(at)
    assert any(ui_config.get_text("toast_session_reset", "tr") in t.value for t in at.toast)


def test_ui_language_switcher_preserves_session_pdf_and_works_with_themes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TR/EN language switching preserves the active PDF session and theme mode."""
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True).health_check(),
    )

    ingest_calls = {"count": 0}

    def _spied_ingest(self: PDFIndexPipeline, *args: Any, **kwargs: Any) -> IndexedDocumentBundle:
        ingest_calls["count"] += 1
        raise AssertionError("Dil değişimi PDF işleme hattını tekrar tetiklememelidir.")

    monkeypatch.setattr(PDFIndexPipeline, "process_and_index", _spied_ingest)

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    doc = _seed_ready_document(at.session_state, file_hash="hash_lang_keep")
    doc.short_summary = ShortSummaryResult(summary="Hazır özet metni.", key_points=["Madde 1"], latency_s=0.1)
    at.run()

    assert at.session_state["ui_language"] == "tr"
    assert ui_config.get_text("brand_title", "tr") in _body_markdown(at)
    assert ui_config.get_text("summary_section_title", "tr") in _body_markdown(at)

    at.selectbox(key="select_language").select("en").run()
    assert at.session_state["ui_language"] == "en"
    md_en = _body_markdown(at)
    assert ui_config.get_text("brand_title", "en") in md_en
    assert ui_config.get_text("summary_section_title", "en") in md_en
    assert ui_config.get_text("chat_section_title", "en") in md_en
    assert "ders_ui_test.pdf" in md_en
    assert "Hazır özet metni." in md_en
    assert 'id="section-summary"' in md_en
    assert 'id="card-quick-summary"' in md_en
    assert 'id="section-chat"' in md_en
    assert 'id="section-quiz"' in md_en
    assert "oezet-calisma-alani" not in md_en
    assert ingest_calls["count"] == 0

    at.button(key="btn_theme").click().run()
    assert at.session_state["theme_mode"] == "light"
    assert at.session_state["ui_language"] == "en"
    assert "--bg: #F3F4F6;" in _all_markdown(at)

    at.selectbox(key="select_language").select("tr").run()
    assert at.session_state["ui_language"] == "tr"
    assert ui_config.get_text("summary_section_title", "tr") in _body_markdown(at)
    assert "Hazır özet metni." in _body_markdown(at)
    assert ingest_calls["count"] == 0


def test_ai_prompt_language_instructions_and_pdf_export_localization() -> None:
    """Verify prompt language instructions and PDF export localization across TR and EN."""
    class _LangSpyProvider:
        def __init__(self) -> None:
            self.calls: list[dict[str, str]] = []

        @property
        def provider_name(self) -> str:
            return "lang-spy"

        def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMTextResponse:
            raise NotImplementedError

        def generate_structured(
            self,
            system_prompt: str,
            user_prompt: str,
            response_schema: type[_TModel],
            temperature: float = 0.1,
        ) -> LLMStructuredResponse[_TModel]:
            self.calls.append(
                {
                    "schema": response_schema.__name__,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                }
            )
            if response_schema.__name__ == "_ShortSummaryWireSchema":
                payload: dict[str, Any] = {"summary": "Grounded summary output.", "key_points": ["Key 1"]}
            elif response_schema.__name__ == "_DetailedSummaryWireSchema":
                payload = {
                    "summary": "## Section 1\nDetailed grounded notes.",
                    "key_points": ["Key 1"],
                    "key_definitions": [{"term": "Term", "definition": "Grounded definition."}],
                }
            elif response_schema.__name__ == "_QAStructuredResponse":
                payload = {"answer": "Grounded answer from source.", "has_sufficient_context": True}
            else:
                payload = {
                    "questions": [
                        {
                            "question": f"Question {i}?",
                            "option_a": f"Option A{i}",
                            "option_b": f"Option B{i}",
                            "option_c": f"Option C{i}",
                            "option_d": f"Option D{i}",
                            "correct_option": "A",
                            "explanation": "Based on source page 1.",
                            "source_quote": "Vektör uzayları",
                            "page_number": 1,
                        }
                        for i in range(1, 6)
                    ]
                }
            return LLMStructuredResponse(
                parsed=response_schema.model_validate(payload),
                model_name="spy-model",
                provider_name=self.provider_name,
                latency_s=0.01,
                usage=ProviderTokenUsage(10, 10, 20),
            )

        def health_check(self) -> ProviderHealth:
            return ProviderHealth(self.provider_name, "spy-model", True, "OK")

        def model_info(self) -> ModelInfo:
            return ModelInfo(self.provider_name, "spy-model", True, True)

        def normalize_error(self, exc: Exception) -> LectureSummarizerError:
            return SummarizationAPIError(str(exc))

    spy = _LangSpyProvider()
    text_block = (
        "Vektör uzayları (vector space) lineer cebir temelidir ve baz vektörleri (basis vector) uzayı gerer. "
        "İç çarpım norm ve diklik tanımlarını verir; matris temsili dönüşümleri açıklar. " * 3
    )

    tr_rule = (
        "Generate the entire response in Turkish. "
        "All headings, explanations, questions, answer options and feedback must be in Turkish. "
        "Do not switch to another language."
    )
    en_rule = (
        "Generate the entire response in English. "
        "All headings, explanations, questions, answer options and feedback must be in English. "
        "Do not switch to another language."
    )

    summarizer = LectureSummarizer(provider=spy)
    short_tr = summarizer.generate_short_summary([text_block], language="tr")
    short_en = summarizer.generate_short_summary([text_block], language="en")
    det_en = summarizer.generate_detailed_summary([text_block], language="en")
    assert tr_rule in spy.calls[0]["user_prompt"]
    assert en_rule in spy.calls[1]["user_prompt"]
    assert en_rule in spy.calls[2]["user_prompt"]
    assert short_tr.language == "tr" and short_en.language == "en" and det_en.language == "en"
    assert spy.calls[1]["user_prompt"].count("</source_document>") == 1

    chunk = TextChunk("c1", text_block, page_number=1, token_count=45, char_count=len(text_block))
    index = BM25SearchIndex(default_top_k=1)
    index.build_index([chunk], document_hash="qa-lang-hash")
    qa = RAGQuestionAnswerer(search_index=index, provider=spy)

    ans_tr = qa.answer_question("Baz vektörü nedir?", document_hash="qa-lang-hash", language="tr")
    ans_en = qa.answer_question("What is a basis vector?", document_hash="qa-lang-hash", language="en")
    assert tr_rule in spy.calls[3]["system_prompt"]
    assert en_rule in spy.calls[4]["system_prompt"]
    assert ans_tr.language == "tr" and ans_en.language == "en"
    assert spy.calls[4]["user_prompt"].count("</source_document>") == 1

    class _LowScoreStore:
        def search(self, *args: Any, **kwargs: Any) -> Any:
            return RetrievalResult(query="q", matches=(), retrieval_time_s=0.0)

    qa_low = RAGQuestionAnswerer(search_index=_LowScoreStore(), provider=spy)  # type: ignore[arg-type]
    low_tr = qa_low.answer_question("Bilinmeyen?", document_hash="qa-lang-hash", language="tr")
    low_en = qa_low.answer_question("Unknown?", document_hash="qa-lang-hash", language="en")
    assert "yeterli bilgi bulamadım" in low_tr.answer and low_tr.language == "tr"
    assert "could not find enough information" in low_en.answer.lower() and low_en.language == "en"

    quiz_gen = QuizGenerator(provider=spy)
    quiz_tr = quiz_gen.generate_quiz([text_block], language="tr")
    quiz_en = quiz_gen.generate_quiz([text_block], language="en")
    assert tr_rule in spy.calls[5]["system_prompt"]
    assert en_rule in spy.calls[6]["system_prompt"]
    assert en_rule in spy.calls[6]["user_prompt"]
    assert quiz_tr.language == "tr" and quiz_en.language == "en"
    assert spy.calls[6]["user_prompt"].count("</source_document>") == 1

    exporter = SummaryPDFExporter()
    short_sample = ShortSummaryResult(summary="Türkçe ve English özet metni.", key_points=["Madde 1"], latency_s=0.3)
    tr_pdf = exporter.export_short_summary(short_sample, "ders.pdf", page_count=3, language="tr")
    en_pdf = exporter.export_short_summary(short_sample, "ders.pdf", page_count=3, language="en")
    with pymupdf.open(stream=tr_pdf, filetype="pdf") as d_tr:
        tr_text = "\n".join(p.get_text("text") for p in d_tr).replace("\xa0", " ")
    with pymupdf.open(stream=en_pdf, filetype="pdf") as d_en:
        en_text = "\n".join(p.get_text("text") for p in d_en).replace("\xa0", " ")
    assert "Kısa Ders Özeti" in tr_text and "Kaynak Belge" in tr_text
    assert "Quick Lecture Summary" in en_text and "Source Document" in en_text


def test_ui_language_snapshot_preserves_existing_ai_outputs_across_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify existing AI outputs keep their generation language when the UI language changes."""
    monkeypatch.setitem(ui_config.SETTINGS, "stream_delay_s", 0.0)
    monkeypatch.setattr(
        GeminiProvider,
        "health_check",
        lambda self: _MockProvider(available=True).health_check(),
    )

    ingest_calls = {"count": 0}
    monkeypatch.setattr(
        PDFIndexPipeline,
        "process_and_index",
        lambda self, *args, **kwargs: ingest_calls.__setitem__("count", ingest_calls["count"] + 1),
    )

    monkeypatch.setattr(
        LectureSummarizer,
        "generate_short_summary",
        lambda self, doc, language="tr": ShortSummaryResult(
            summary="Türkçe kısa özet içeriği." if language == "tr" else "English quick summary content.",
            key_points=["Türkçe madde" if language == "tr" else "English point"],
            latency_s=0.1,
            language=language,
        ),
    )
    monkeypatch.setattr(
        LectureSummarizer,
        "generate_detailed_summary",
        lambda self, doc, language="tr": DetailedSummaryResult(
            summary="## Türkçe Detaylı Özet" if language == "tr" else "## English Detailed Summary",
            key_points=["Türkçe çıkarım" if language == "tr" else "English takeaway"],
            key_definitions={"Kavram": "Türkçe tanım"} if language == "tr" else {"Concept": "English definition"},
            latency_s=0.2,
            language=language,
        ),
    )
    monkeypatch.setattr(
        RAGQuestionAnswerer,
        "answer_question",
        lambda self, question, document_hash, language="tr": QAAnswer(
            question=question,
            answer="Türkçe RAG cevabı." if language == "tr" else "English RAG answer.",
            has_sufficient_context=True,
            page_numbers=(1,),
            citations=(SourceCitation(page_number=1, chunk_id="c1", score=0.95, excerpt="Kaynak pasaj"),),
            language=language,
        ),
    )
    monkeypatch.setattr(
        QuizGenerator,
        "generate_quiz",
        lambda self, doc, language="tr": QuizResult(
            questions=[
                QuizQuestion(
                    question_number=i,
                    question=f"Türkçe Soru {i}?" if language == "tr" else f"English Question {i}?",
                    options={
                        "A": f"TR Doğru {i}" if language == "tr" else f"EN Correct {i}",
                        "B": f"TR B {i}" if language == "tr" else f"EN B {i}",
                        "C": f"TR C {i}" if language == "tr" else f"EN C {i}",
                        "D": f"TR D {i}" if language == "tr" else f"EN D {i}",
                    },
                    correct_option="A",
                    explanation="Türkçe açıklama." if language == "tr" else "English explanation.",
                    source_quote="Kaynak",
                    page_number=1,
                )
                for i in range(1, 6)
            ],
            latency_s=0.2,
            language=language,
        ),
    )

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    _seed_ready_document(at.session_state, file_hash="hash_snap_1")
    at.run()

    at.button(key="btn_short_sum").click().run()
    at.button(key="btn_detailed_sum").click().run()
    at.text_input[0].set_value("İlk soru?").run()
    next(b for b in at.button if "qa_form" in b.key).click().run()
    at.button(key="btn_gen_quiz").click().run()

    manager = SessionManager(backing_store=at.session_state)
    doc = manager.get_active_document()
    assert doc is not None
    assert doc.short_summary is not None and doc.short_summary.language == "tr"
    assert doc.detailed_summary is not None and doc.detailed_summary.language == "tr"
    assert doc.qa_history[0]["answer"] == "Türkçe RAG cevabı."
    assert doc.qa_history[0]["language"] == "tr"
    assert doc.quiz is not None and doc.quiz.language == "tr"

    at.selectbox(key="select_language").select("en").run()
    assert at.session_state["ui_language"] == "en"
    md_after_en = _all_markdown(at)
    assert "Türkçe kısa özet içeriği." in md_after_en
    assert "## Türkçe Detaylı Özet" in md_after_en
    assert "Türkçe RAG cevabı." in md_after_en
    assert "Türkçe Soru 1?" in md_after_en
    assert ingest_calls["count"] == 0

    exported_en_pdf = SummaryPDFExporter().export_short_summary(
        doc.short_summary, doc.filename, doc.pdf_data.page_count, language="en"  # type: ignore[union-attr]
    )
    with pymupdf.open(stream=exported_en_pdf, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(p.get_text("text") for p in pdf_doc).replace("\xa0", " ")
    assert "Quick Lecture Summary" in pdf_text
    assert "Türkçe kısa özet içeriği." in pdf_text

    at.text_input[0].set_value("Second question?").run()
    next(b for b in at.button if "qa_form" in b.key).click().run()
    doc = SessionManager(backing_store=at.session_state).get_active_document()
    assert doc is not None and len(doc.qa_history) == 2
    assert doc.qa_history[0]["answer"] == "Türkçe RAG cevabı."
    assert doc.qa_history[1]["answer"] == "English RAG answer."
    assert doc.qa_history[1]["language"] == "en"

    at.selectbox(key="select_language").select("tr").run()
    assert at.session_state["ui_language"] == "tr"
    md_back_tr = _all_markdown(at)
    assert "Türkçe RAG cevabı." in md_back_tr
    assert "English RAG answer." in md_back_tr
    assert ingest_calls["count"] == 0


def test_ui_gemini_model_selector_flow_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify header Gemini model selector, invalid-model fallback, and session isolation."""
    monkeypatch.setitem(ui_config.SETTINGS, "stream_delay_s", 0.0)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    created_models: list[str | None] = []

    class _TrackingGeminiProvider:
        def __init__(self, api_key: str | None = None, model: str | None = None, **kwargs: Any) -> None:
            del api_key, kwargs
            self.model = model or ui_config.SETTINGS["gemini_models"][0]
            created_models.append(model)

        @property
        def provider_name(self) -> str:
            return "gemini"

        def health_check(self) -> ProviderHealth:
            return ProviderHealth("gemini", self.model, True, "OK")

        def model_info(self) -> ModelInfo:
            return ModelInfo("gemini", self.model, True, True)

        def generate_structured(
            self,
            system_prompt: str,
            user_prompt: str,
            response_schema: type[_TModel],
            temperature: float = 0.1,
        ) -> LLMStructuredResponse[_TModel]:
            del system_prompt, user_prompt, temperature
            payload = {"summary": f"Özet ({self.model})", "key_points": ["Madde 1"]}
            return LLMStructuredResponse(
                parsed=response_schema.model_validate(payload),
                model_name=self.model,
                provider_name="gemini",
                latency_s=0.01,
                usage=ProviderTokenUsage(5, 5, 10),
            )

    monkeypatch.setattr("core.llm.GeminiProvider", _TrackingGeminiProvider)

    ingest_calls = {"count": 0}
    monkeypatch.setattr(
        PDFIndexPipeline,
        "process_and_index",
        lambda self, *args, **kwargs: ingest_calls.__setitem__("count", ingest_calls["count"] + 1),
    )

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=20)
    doc = _seed_ready_document(at.session_state, file_hash="hash_model_iso")
    sentinel_index = doc.search_index
    at.run()

    assert [sb.key for sb in at.selectbox] == ["select_model", "select_language"]
    assert list(at.selectbox(key="select_model").options) == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    assert at.session_state["selected_model"] == "gemini-3.5-flash-lite"
    assert "Gemini · Hazır" in _body_markdown(at)

    at.session_state["selected_model"] = "invalid-model"
    at.run()
    assert at.session_state["selected_model"] == "gemini-3.5-flash-lite"

    at.selectbox(key="select_model").select("gemini-3.8-flash").run()
    assert at.session_state["selected_model"] == "gemini-3.8-flash"

    created_models.clear()
    at.button(key="btn_short_sum").click().run()
    assert "gemini-3.8-flash" in created_models
    assert "Özet (gemini-3.8-flash)" in _all_markdown(at)

    assert ingest_calls["count"] == 0
    active_after = SessionManager(backing_store=at.session_state).get_active_document()
    assert active_after is not None and active_after.file_hash == "hash_model_iso"
    assert active_after.search_index is sentinel_index

    at.button(key="btn_theme").click().run()
    assert at.session_state["theme_mode"] == "light"
    assert at.session_state["selected_model"] == "gemini-3.8-flash"

    at.button(key="btn_reset_session").click().run()
    assert at.session_state["selected_model"] == "gemini-3.8-flash"
