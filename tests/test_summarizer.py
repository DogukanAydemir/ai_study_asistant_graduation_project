"""Unit tests for short/detailed summarization and Turkish UTF-8 PDF export."""

from typing import Any, TypeVar

import pymupdf
from pydantic import BaseModel
import pytest

from core.chunker import TextChunk
from core.llm.gemini_provider import (
    LLMStructuredResponse,
    LLMTextResponse,
    ModelInfo,
    ProviderHealth,
    ProviderTokenUsage,
)
from core.pdf_exporter import SummaryPDFExporter
from core.pdf_processor import PDFDocumentData, PageContent
from core.summarizer import (
    DetailedSummaryResult,
    LectureSummarizer,
    ShortSummaryResult,
)
from utils.exceptions import ChunkingError, LectureSummarizerError, SummarizationAPIError

TModel = TypeVar("TModel", bound=BaseModel)


class _ScriptedSummaryProvider:
    """Mock provider returning scripted structured outputs for summary tests."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return "mock-summary"

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMTextResponse:
        raise NotImplementedError

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        temperature: float = 0.1,
    ) -> LLMStructuredResponse[TModel]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": response_schema.__name__,
            }
        )
        payload = self._responses.pop(0)
        parsed = response_schema.model_validate(payload)
        return LLMStructuredResponse(
            parsed=parsed,
            model_name="mock-model",
            provider_name=self.provider_name,
            latency_s=0.05,
            usage=ProviderTokenUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140),
        )

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(self.provider_name, "mock-model", True, "Ready")

    def model_info(self) -> ModelInfo:
        return ModelInfo(self.provider_name, "mock-model", True, True)

    def normalize_error(self, exc: Exception) -> LectureSummarizerError:
        return SummarizationAPIError(str(exc))


def test_short_and_detailed_summaries_run_independently_on_pdf_document() -> None:
    """Verify short and detailed summaries execute independently, trim whitespace, and deduplicate key points."""
    doc = PDFDocumentData(
        cleaned_text="Yapay sinir ağları ve geri yayılım algoritması.",
        page_count=1,
        word_count=7,
        char_count=47,
        avg_chars_per_page=47.0,
        pages=(
            PageContent(
                page_number=1,
                text="Yapay sinir ağları ve geri yayılım algoritması.",
                char_count=47,
                word_count=7,
            ),
        ),
    )

    provider = _ScriptedSummaryProvider(
        [
            {
                "summary": "  Kısa özet: Yapay sinir ağları anlatılır.  ",
                "key_points": ["Geri yayılım", "Geri yayılım", "  Zincir kuralı  "],
            },
            {
                "summary": "  Detaylı özet: Katmanlı mimari ve ağırlık güncellemesi.  ",
                "key_points": ["Zincir kuralı", "Kayıp gradyanı"],
                "key_definitions": [
                    {"term": "Geri Yayılım", "definition": "Hata gradyanını geriye taşır."}
                ],
            },
        ]
    )
    summarizer = LectureSummarizer(provider=provider)

    short_res = summarizer.generate_short_summary(doc)
    assert isinstance(short_res, ShortSummaryResult)
    assert short_res.summary == "Kısa özet: Yapay sinir ağları anlatılır."
    assert short_res.key_points == ["Geri yayılım", "Zincir kuralı"]
    assert short_res.chunk_count == 1
    assert short_res.group_count == 1
    assert short_res.latency_s >= 0.0
    assert short_res.usage.total_tokens == 140
    # Calling generate_short_summary only invoked 1 LLM call (did NOT auto-generate detailed summary).
    assert len(provider.calls) == 1
    assert provider.calls[0]["schema_name"] == "_ShortSummaryWireSchema"

    detailed_res = summarizer.generate_detailed_summary(doc)
    assert isinstance(detailed_res, DetailedSummaryResult)
    assert detailed_res.summary == "Detaylı özet: Katmanlı mimari ve ağırlık güncellemesi."
    assert detailed_res.key_definitions == {
        "Geri Yayılım": "Hata gradyanını geriye taşır."
    }
    assert detailed_res.usage.total_tokens == 140
    assert len(provider.calls) == 2
    assert provider.calls[1]["schema_name"] == "_DetailedSummaryWireSchema"


def test_full_document_map_reduce_groups_all_chunks_without_topk_limit() -> None:
    """Verify full-document Map-Reduce groups all chunks by max_group_tokens without top-k truncation."""
    chunks = [
        TextChunk(
            chunk_id=f"c-{i}",
            text=f"Bölüm {i}: " + ("Akademik ders içeriği ve formül E=mc^2. " * 6),
            page_number=i,
            token_count=60,
            char_count=220,
        )
        for i in range(1, 5)
    ]

    # With max_group_tokens=80, each 60-token chunk forms its own group -> 4 Map + 1 Reduce = 5 calls.
    map_payloads = [
        {
            "dense_notes": f"Grup {i} yoğun notları.",
            "preserved_formulas_and_facts": [f"Formül {i}"],
            "extracted_definitions": [{"term": f"Terim {i}", "definition": f"Tanım {i}"}],
        }
        for i in range(1, 5)
    ]
    reduce_payload = {
        "summary": "Tüm 4 bölümün birleştirilmiş kapsamlı özeti.",
        "key_points": ["Formül 1", "Formül 4"],
        "key_definitions": [{"term": "Terim 1", "definition": "Tanım 1"}],
    }

    provider = _ScriptedSummaryProvider([*map_payloads, reduce_payload])
    summarizer = LectureSummarizer(provider=provider)

    result = summarizer.generate_detailed_summary(chunks, max_group_tokens=80)
    assert result.chunk_count == 4
    assert result.group_count == 4
    assert len(provider.calls) == 5
    assert result.usage.total_tokens == 5 * 140
    for i in range(1, 5):
        assert f"Grup {i} yoğun notları." in provider.calls[4]["user_prompt"]


def test_summary_validation_rejects_empty_inputs_and_blank_llm_outputs() -> None:
    """Verify empty chunk lists raise ChunkingError and blank LLM summaries raise SummarizationAPIError."""
    provider = _ScriptedSummaryProvider([{"summary": "   ", "key_points": []}])
    summarizer = LectureSummarizer(provider=provider)

    with pytest.raises(ChunkingError):
        summarizer.generate_short_summary([])

    with pytest.raises(SummarizationAPIError, match="kısa özet boş"):
        summarizer.generate_short_summary(["Geçerli ders metni."])


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract combined plain text from in-memory PDF bytes using PyMuPDF."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return "\n".join(page.get_text("text") for page in doc).replace("\xa0", " ")
    finally:
        doc.close()


def test_export_short_summary_preserves_turkish_characters_and_headings() -> None:
    """Verify short summary PDF export preserves headings, source filename, and Turkish UTF-8 characters."""
    short_summary = ShortSummaryResult(
        summary=(
            "Yapay zekâ ve makine öğrenmesi dersinde gradyan inişi, "
            "ağaç tabanlı yöntemler ve çapraz doğrulama işlenmiştir.\n\n"
            "Öğrenciler için temel çıkarımlar özetlenmiştir."
        ),
        key_points=[
            "Şişkinliği azaltmak için L2 düzenlileştirme kullanılır.",
            "Çok sınıflı problemlerde çapraz entropi kaybı seçilir.",
        ],
        latency_s=1.23,
    )

    exporter = SummaryPDFExporter()
    pdf_bytes = exporter.export_short_summary(
        summary=short_summary,
        source_filename="ders_notları_örnek.pdf",
        page_count=12,
    )

    assert pdf_bytes.startswith(b"%PDF-")
    extracted = _extract_pdf_text(pdf_bytes)
    assert "Kısa Ders Özeti" in extracted
    assert "Öne Çıkan Noktalar" in extracted
    assert "ğ" in extracted and "ş" in extracted and "ç" in extracted
    assert "Öğrenciler" in extracted
    assert "ders_notları_örnek.pdf" in extracted


def test_export_detailed_summary_supports_multipage_and_definitions() -> None:
    """Verify detailed summary PDF export supports multipage overflow and key definitions."""
    long_section = "\n\n".join(
        f"## Bölüm {i}: İleri Optimizasyon Yöntemleri\n"
        + ("Gradyan inişi ve öğrenme oranı planlaması detaylı şekilde incelenir. " * 12)
        for i in range(1, 8)
    )
    detailed = DetailedSummaryResult(
        summary=long_section,
        key_points=["Öğrenme oranı yakınsamayı belirler."],
        key_definitions={
            "Öğrenme Oranı": "Her adımda ağırlık güncelleme büyüklüğünü kontrol eder.",
            "Şişme (Overfitting)": "Modelin eğitim verisini ezberleyip genelleme kaybetmesidir.",
        },
        latency_s=3.45,
    )

    exporter = SummaryPDFExporter()
    pdf_bytes = exporter.export_detailed_summary(
        summary=detailed,
        source_filename="ileri_ml.pdf",
        page_count=24,
    )

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        assert doc.page_count >= 2
        extracted = "\n".join(page.get_text("text") for page in doc).replace("\xa0", " ")
    finally:
        doc.close()

    assert "Detaylı Ders Özeti" in extracted
    assert "Bölüm 1: İleri Optimizasyon Yöntemleri" in extracted
    assert "Temel Kavramlar ve Tanımlar" in extracted
    assert "Öğrenme Oranı:" in extracted


def test_short_summary_prompt_enforces_2_to_3_paragraphs_and_grounding() -> None:
    """Verify short summary prompts enforce 2-3 paragraphs, grounding tags, and language rules."""
    provider = _ScriptedSummaryProvider(
        [
            {
                "summary": (
                    "Birinci paragraf konunun temel amacını ve kapsamını açıklar.\n\n"
                    "İkinci paragraf ana kavramlar arasındaki bağlantıları özetler."
                ),
                "key_points": ["Ana kavramlar arasındaki ilişki özetlenir."],
            },
            {
                "summary": (
                    "First paragraph introduces the core objective and scope.\n\n"
                    "Second paragraph connects the main concepts concisely."
                ),
                "key_points": ["Main concepts are linked coherently."],
            },
        ]
    )
    summarizer = LectureSummarizer(provider=provider)

    tr_res = summarizer.generate_short_summary(["Ders notu temel kavramlar ve amaç."], language="tr")
    en_res = summarizer.generate_short_summary(["Lecture note core concepts and purpose."], language="en")

    assert tr_res.language == "tr"
    assert en_res.language == "en"
    assert "2-3 well-connected paragraphs" in provider.calls[0]["user_prompt"]
    assert "## Akademik Kısa Özet" in provider.calls[0]["user_prompt"]
    assert "## Kaynak Hakkında Genel Bilgi" in provider.calls[0]["user_prompt"]
    assert "<source_document>" in provider.calls[0]["user_prompt"]
    assert "Turkish" in provider.calls[0]["user_prompt"]
    assert "## Academic Short Summary" in provider.calls[1]["user_prompt"]
    assert "## General Information About the Source" in provider.calls[1]["user_prompt"]
    assert "English" in provider.calls[1]["user_prompt"]


def test_detailed_summary_prompt_adaptive_richness_and_map_reduce_detail_preservation() -> None:
    """Verify detailed Map-Reduce preserves page tags, formulas, calculations, and localized headings."""
    t1 = "Giris ve Gradyan Inisi: w = w - eta * grad(L). " * 6
    t2 = "Sayisal Ornek: eta = 0.1 iken adim 2 hesaplanir. " * 6
    chunks = [
        TextChunk(
            chunk_id="c1",
            text=t1,
            page_number=1,
            token_count=60,
            char_count=len(t1),
        ),
        TextChunk(
            chunk_id="c2",
            text=t2,
            page_number=2,
            token_count=60,
            char_count=len(t2),
        ),
    ]
    provider = _ScriptedSummaryProvider(
        [
            {
                "dense_notes": "[Page 1] Gradyan inisi maliyet fonksiyonunu azaltir.",
                "preserved_formulas_and_facts": ["w = w - eta * grad(L)"],
                "extracted_definitions": [{"term": "Gradyan", "definition": "Artis yonunu gosteren vektor."}],
                "calculations_and_examples": ["Ornek 1: tek adim guncellemesi"],
                "methods_and_comparisons": ["Sabit ogrenme orani vs uyarlanabilir adim"],
            },
            {
                "dense_notes": "[Page 2] Sayisal ornekte yakinsama gosterilir.",
                "preserved_formulas_and_facts": ["eta = 0.1"],
                "extracted_definitions": [],
                "calculations_and_examples": ["w_1 = 1.0 - 0.1 * 2.0 = 0.8"],
                "methods_and_comparisons": [],
            },
            {
                "summary": "## Gradyan İnişi\nDetaylı anlatım ve örnekler.",
                "key_points": ["Formül w = w - eta * grad(L) korunur."],
                "key_definitions": [{"term": "Gradyan", "definition": "Artış yönünü gösteren vektör."}],
            },
        ]
    )
    summarizer = LectureSummarizer(provider=provider)
    result = summarizer.generate_detailed_summary(chunks, max_group_tokens=80, language="tr")

    assert len(provider.calls) == 3
    assert "[Page 1]" in provider.calls[0]["user_prompt"]
    assert "[Page 2]" in provider.calls[1]["user_prompt"]
    reduce_prompt = provider.calls[2]["user_prompt"]
    assert "Calculations & Numerical Examples:" in reduce_prompt
    assert "Methods, Algorithms & Comparisons:" in reduce_prompt
    assert "w_1 = 1.0 - 0.1 * 2.0 = 0.8" in reduce_prompt
    assert "Adapt depth and length naturally" in reduce_prompt
    for heading in (
        "## Akademik Özet",
        "## Temel Çıkarımlar",
        "## Temel Kavramlar ve Tanımlar",
        "## Dikkat Edilmesi Gerekenler",
        "## Öneriler",
    ):
        assert heading in reduce_prompt
    assert result.group_count == 2

    en_provider = _ScriptedSummaryProvider(
        [
            {
                "summary": (
                    "## Academic Summary\nDetailed notes.\n\n"
                    "## Key Takeaways\n- Core point.\n\n"
                    "## Key Concepts and Definitions\n- Gradient: direction.\n\n"
                    "## Things to Watch Out For\n- Step size.\n\n"
                    "## Recommendations\n- Practice step updates."
                ),
                "key_points": ["w = w - eta * grad(L)"],
                "key_definitions": [],
            }
        ]
    )
    en_res = LectureSummarizer(provider=en_provider).generate_detailed_summary(["Gradient descent notes."], language="en")
    assert en_res.language == "en"
    for en_heading in (
        "## Academic Summary",
        "## Key Takeaways",
        "## Key Concepts and Definitions",
        "## Things to Watch Out For",
        "## Recommendations",
    ):
        assert en_heading in en_provider.calls[0]["user_prompt"]


def test_hierarchical_multi_stage_reduce_handles_very_long_documents() -> None:
    """Verify hierarchical intermediate reduce stages compress very long documents before final reduce."""
    chunks = [f"Bölüm {i} detaylı teknik içerik. " * 18 for i in range(1, 5)]
    long_note = "Formül F(x) ve sayısal örnek adımları detaylı olarak anlatılmıştır. " * 12
    provider = _ScriptedSummaryProvider(
        [
            {"dense_notes": long_note, "preserved_formulas_and_facts": ["F(x)=x^2"], "extracted_definitions": []},
            {"dense_notes": long_note, "preserved_formulas_and_facts": ["G(x)=2x"], "extracted_definitions": []},
            {"dense_notes": long_note, "preserved_formulas_and_facts": ["H(x)=x+1"], "extracted_definitions": []},
            {"dense_notes": long_note, "preserved_formulas_and_facts": ["K(x)=x/2"], "extracted_definitions": []},
            {"dense_notes": "Birleşik not 1-2", "preserved_formulas_and_facts": ["F(x)=x^2", "G(x)=2x"], "extracted_definitions": []},
            {"dense_notes": "Birleşik not 3-4", "preserved_formulas_and_facts": ["H(x)=x+1", "K(x)=x/2"], "extracted_definitions": []},
            {
                "summary": "## Birleştirilmiş Çalışma Rehberi\nTüm formüller korundu.",
                "key_points": ["F(x)=x^2", "K(x)=x/2"],
                "key_definitions": [],
            },
        ]
    )
    summarizer = LectureSummarizer(provider=provider)
    from core.summarizer import _DetailedSummaryWireSchema

    parsed, chunk_count, group_count, _, _ = summarizer._run_summary_pipeline(
        chunks,
        max_group_tokens=80,
        response_schema=_DetailedSummaryWireSchema,
        single_pass_instruction="Single pass",
        reduce_instruction="Final reduce",
        language="tr",
        max_reduce_tokens=160,
    )

    assert chunk_count == 4
    assert group_count == 4
    # 4 Map + 2 intermediate hierarchical Reduce + 1 final Reduce = 7 calls.
    assert len(provider.calls) == 7
    assert provider.calls[4]["schema_name"] == "_ChunkNotesSchema"
    assert provider.calls[5]["schema_name"] == "_ChunkNotesSchema"
    assert provider.calls[6]["schema_name"] == "_DetailedSummaryWireSchema"
    assert "Birleştirilmiş Çalışma Rehberi" in parsed.summary


def test_pdf_export_preserves_long_detailed_formatting_and_numbered_steps() -> None:
    """Verify PDF export preserves inline code/formulas and numbered steps."""
    markdown_body = (
        "## Sayısal Yöntemler\n"
        "Temel denklem `f(x) = x^2 + 2x` ve **kritik nokta** hesabı:\n\n"
        "1. İlk türevi `f'(x) = 2x + 2` olarak al.\n"
        "2. Denklemi sıfıra eşitle.\n\n"
        "- Ek not: Yakınsama koşulunu kontrol et."
    )
    body_html = SummaryPDFExporter._body_text_to_html(markdown_body)
    assert "<code>f(x) = x^2 + 2x</code>" in body_html
    assert "<strong>kritik nokta</strong>" in body_html
    assert "<ol>" in body_html and "</ol>" in body_html
    assert "<ul>" in body_html and "</ul>" in body_html

    detailed = DetailedSummaryResult(
        summary=markdown_body,
        key_points=["`f'(x) = 2x + 2`"],
        key_definitions={"Kritik Nokta": "Türevin sıfır olduğu değer."},
        latency_s=1.2,
    )
    pdf_bytes = SummaryPDFExporter().export_detailed_summary(
        summary=detailed,
        source_filename="sayisal_analiz.pdf",
        page_count=10,
        language="tr",
    )
    assert len(pdf_bytes) < 200_000
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        extracted = "\n".join(page.get_text("text") for page in doc).replace("\xa0", " ")
    finally:
        doc.close()

    assert "f(x) = x^2 + 2x" in extracted
    assert "İlk türevi" in extracted
    assert "Denklemi sıfıra eşitle" in extracted


def test_output_validator_strips_empty_markdown_headings() -> None:
    from core.output_validator import OutputValidator

    raw = DetailedSummaryResult(
        summary=(
            "## Academic Summary\n"
            "Linear regression predicts continuous values.\n\n"
            "## Key Concepts and Definitions\n\n"
            "## Things to Watch Out For\n"
            "Avoid data leakage between train and test splits.\n\n"
            "## Recommendations\n"
        ),
        key_points=["Use k-fold cross-validation."],
    )
    cleaned = OutputValidator().validate_detailed_summary(raw)
    assert "## Academic Summary" in cleaned.summary
    assert "## Things to Watch Out For" in cleaned.summary
    assert "## Key Concepts and Definitions" not in cleaned.summary
    assert "## Recommendations" not in cleaned.summary
