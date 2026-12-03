"""Unit tests for 5-question multiple-choice quiz generation and grading."""

from typing import Any, TypeVar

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
from core.quiz_generator import QuizEvaluationResult, QuizGenerator, QuizResult
from utils.exceptions import ChunkingError, LectureSummarizerError, SummarizationAPIError

TModel = TypeVar("TModel", bound=BaseModel)


class _ScriptedQuizProvider:
    """Mock provider returning scripted quiz payloads."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return "mock-quiz"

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
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        parsed = response_schema.model_validate(self._payloads.pop(0))
        return LLMStructuredResponse(
            parsed=parsed,
            model_name="mock-model",
            provider_name=self.provider_name,
            latency_s=0.05,
            usage=ProviderTokenUsage(prompt_tokens=120, completion_tokens=180, total_tokens=300),
        )

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(self.provider_name, "mock-model", True, "Ready")

    def model_info(self) -> ModelInfo:
        return ModelInfo(self.provider_name, "mock-model", True, True)

    def normalize_error(self, exc: Exception) -> LectureSummarizerError:
        return SummarizationAPIError(str(exc))


def _sample_chunks() -> list[TextChunk]:
    """Return two sample chunks from pages 1 and 3 with enough words for quiz generation."""
    return [
        TextChunk(
            chunk_id="c-1",
            text=(
                "Denetimli öğrenmede etiketli veri kümesi kullanılarak girdi-çıktı "
                "eşlemesi öğrenilir. Doğrusal regresyon sürekli hedef değişkenleri tahmin eder "
                "ve en küçük kareler yöntemi ile katsayıları optimize eder. "
                "Lojistik regresyon ise ikili sınıflandırma problemlerinde sigmoid fonksiyonu "
                "aracılığıyla olasılık değeri üretir ve karar sınırı belirler."
            ),
            page_number=1,
            token_count=65,
            char_count=318,
        ),
        TextChunk(
            chunk_id="c-2",
            text=(
                "Aşırı öğrenmeyi (overfitting) azaltmak için L2 düzenlileştirme (Ridge) ve "
                "k-katlı çapraz doğrulama (k-fold cross validation) teknikleri uygulanır. "
                "Ayrıca erken durdurma stratejisi doğrulama hatası artmaya başladığında "
                "eğitimi sonlandırarak genelleme başarımını korur."
            ),
            page_number=3,
            token_count=55,
            char_count=264,
        ),
    ]


def _valid_five_questions() -> list[dict[str, Any]]:
    """Build a valid 5-question payload grounded in pages 1 and 3."""
    return [
        {
            "question": f"Soru {i}: İlgili yöntem nedir?",
            "option_a": f"Doğru seçenek {i}",
            "option_b": f"Yanlış seçenek B-{i}",
            "option_c": f"Yanlış seçenek C-{i}",
            "option_d": f"Yanlış seçenek D-{i}",
            "correct_option": "A",
            "explanation": f"Açıklama {i}: Metinde açıkça belirtilmiştir.",
            "source_quote": f"Kaynak alıntısı {i}.",
            "page_number": 1 if i <= 3 else 3,
        }
        for i in range(1, 6)
    ]


def test_quiz_generation_and_strict_grading() -> None:
    """Verify 5-question quiz generation, option uniqueness, and strict grading."""
    provider = _ScriptedQuizProvider([{"questions": _valid_five_questions()}])
    generator = QuizGenerator(provider=provider)

    quiz = generator.generate_quiz(_sample_chunks())
    assert isinstance(quiz, QuizResult)
    assert len(quiz.questions) == 5
    assert quiz.usage.total_tokens == 300
    for q in quiz.questions:
        assert set(q.options.keys()) == {"A", "B", "C", "D"}
        assert len(set(q.options.values())) == 4
        assert q.page_number in {1, 3}

    # Grading must fail if fewer than 5 questions are answered.
    with pytest.raises(ValueError, match="tüm 5 sorunun cevaplanması"):
        QuizGenerator.grade_quiz(quiz, {1: "A", 2: "A", 3: "A", 4: "A"})

    # All 5 answered: 4 correct ("A"), 1 wrong ("B").
    evaluation = QuizGenerator.grade_quiz(
        quiz,
        {1: "A", 2: "A", 3: "B", 4: "A", 5: "A"},
    )
    assert isinstance(evaluation, QuizEvaluationResult)
    assert evaluation.score == 4
    assert evaluation.total_questions == 5
    assert evaluation.correct_count == 4
    assert evaluation.incorrect_count == 1
    assert evaluation.percentage == 80.0
    assert len(evaluation.breakdown) == 5
    assert evaluation.breakdown[2].is_correct is False
    assert len(evaluation.answer_key) == 5
    assert evaluation.answer_key[0]["correct_option"] == "A"


def test_quiz_insufficient_content_raises_chunking_error_without_llm_call() -> None:
    """Verify insufficient content raises ChunkingError without calling the LLM provider."""
    provider = _ScriptedQuizProvider([])
    generator = QuizGenerator(provider=provider)

    with pytest.raises(ChunkingError, match="yetersiz"):
        generator.generate_quiz(["Çok kısa metin."])
    assert len(provider.calls) == 0


@pytest.mark.parametrize(
    ("mutator", "expected_msg"),
    [
        (lambda qs: qs[:4], "tam olarak 5 soru"),
        (
            lambda qs: [qs[0], {**qs[1], "question": qs[0]["question"]}, qs[2], qs[3], qs[4]],
            "tekrar ediyor",
        ),
        (
            lambda qs: [{**qs[0], "option_b": qs[0]["option_a"]}, *qs[1:]],
            "tekrarlayan şık",
        ),
        (
            lambda qs: [{**qs[0], "correct_option": "E"}, *qs[1:]],
            "geçersiz doğru cevap",
        ),
        (
            lambda qs: [{**qs[0], "page_number": 99}, *qs[1:]],
            "geçersiz sayfa numarası",
        ),
    ],
)
def test_quiz_validator_rejects_malformed_outputs(mutator: Any, expected_msg: str) -> None:
    """Verify malformed quiz outputs (wrong count, duplicates, invalid option/page) raise SummarizationAPIError."""
    mutated = mutator(_valid_five_questions())
    provider = _ScriptedQuizProvider([{"questions": mutated}])
    generator = QuizGenerator(provider=provider)

    with pytest.raises(SummarizationAPIError, match=expected_msg):
        generator.generate_quiz(_sample_chunks())
