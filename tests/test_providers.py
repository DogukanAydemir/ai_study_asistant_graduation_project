"""Unit tests for the standalone GeminiProvider and architectural isolation boundaries."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel
import pytest

from core.llm import (
    GeminiProvider,
    LLMStructuredResponse,
    LLMTextResponse,
)
from core.summarizer import LectureSummarizer, SummaryResult
from eval.benchmark import JudgeScores, SummaryEvaluator
from utils.exceptions import SummarizationAPIError


class _SampleSchema(BaseModel):
    topic: str
    score: int


def _make_fake_gemini_client(responses: list[Any]) -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    queue = list(responses)

    def generate_content(**kwargs: Any) -> Any:
        calls.append(kwargs)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), calls


def test_gemini_provider_health_model_info_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    unconfigured = GeminiProvider(api_key="your_api_key_here")
    assert unconfigured.provider_name == "gemini"
    assert unconfigured.health_check().is_available is False
    assert unconfigured.model_info().is_configured is False

    secret = "AIzaSySecretTestKey123456"
    fake_client, _ = _make_fake_gemini_client([])
    configured = GeminiProvider(api_key=secret, model="gemini-3.8-flash", client=fake_client)
    health = configured.health_check()
    info = configured.model_info()

    assert health.is_available is True
    assert secret not in health.message
    assert info.supports_structured_output is True
    assert info.is_configured is True

    masked_err = configured.normalize_error(RuntimeError(f"Failed with key {secret}"))
    assert isinstance(masked_err, SummarizationAPIError)
    assert secret not in str(masked_err)


def test_gemini_provider_text_structured_retry_and_error_normalization() -> None:
    fake_response_text = SimpleNamespace(
        text="  Gradient descent minimizes loss.  ",
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=8,
            total_token_count=20,
        ),
    )
    fake_response_struct = SimpleNamespace(
        parsed=_SampleSchema(topic="Optimization", score=5),
        text=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=30,
            candidates_token_count=15,
            total_token_count=45,
        ),
    )
    client, calls = _make_fake_gemini_client(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            fake_response_text,
            fake_response_struct,
        ]
    )

    provider = GeminiProvider(api_key="test-key", max_retries=2, base_delay=0.0, client=client)

    text_res = provider.generate_text("sys", "user", temperature=0.2)
    assert isinstance(text_res, LLMTextResponse)
    assert text_res.text == "Gradient descent minimizes loss."
    assert text_res.provider_name == "gemini"
    assert text_res.usage.total_tokens == 20
    assert len(calls) == 2

    struct_res = provider.generate_structured("sys", "user", _SampleSchema, temperature=0.0)
    assert isinstance(struct_res, LLMStructuredResponse)
    assert struct_res.parsed.topic == "Optimization"
    assert struct_res.parsed.score == 5
    assert struct_res.usage.total_tokens == 45

    auth_err = provider.normalize_error(RuntimeError("401 API key not valid"))
    assert "authentication failed" in str(auth_err).lower()
    timeout_err = provider.normalize_error(RuntimeError("Request timed out"))
    assert "timeout" in str(timeout_err).lower()
    unavail_err = provider.normalize_error(
        RuntimeError("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'high demand'}}")
    )
    assert "503" in str(unavail_err)
    assert "{'error'" not in str(unavail_err)

    # 404 model not found should fail immediately without retrying.
    not_found_client, nf_calls = _make_fake_gemini_client([RuntimeError("404 model not_found")])
    nf_provider = GeminiProvider(api_key="test-key", max_retries=3, base_delay=0.0, client=not_found_client)
    with pytest.raises(SummarizationAPIError):
        nf_provider.generate_text("sys", "user")
    assert len(nf_calls) == 1

    # TimeoutError normalization and total_timeout_s deadline enforcement.
    norm_timeout = nf_provider.normalize_error(TimeoutError("deadline_exceeded"))
    assert "timed out" in str(norm_timeout).lower()

    slow_client, slow_calls = _make_fake_gemini_client(
        [TimeoutError("request timed out"), TimeoutError("request timed out")]
    )
    deadline_provider = GeminiProvider(
        api_key="test-key",
        max_retries=3,
        base_delay=0.5,
        request_timeout_s=1.0,
        total_timeout_s=1.0,
        client=slow_client,
    )
    deadline_provider.total_timeout_s = 0.0
    with pytest.raises(SummarizationAPIError, match="failed after 1 attempts"):
        deadline_provider.generate_text("sys", "user")
    assert len(slow_calls) == 1


def test_gemini_only_and_embedding_free_architectural_boundaries() -> None:
    fake_judge_resp = SimpleNamespace(
        parsed=JudgeScores(
            faithfulness_score=5,
            coverage_score=4,
            clarity_score=5,
            rationale="Grounded in source.",
        ),
        text=None,
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, total_tokens=140),
    )
    fake_sum_resp = SimpleNamespace(
        parsed=None,
        text='{"short_summary":"Kısa özet.","detailed_summary":"Detaylı özet.","key_points":["Madde"],"key_definitions":[{"term":"Gradyan","definition":"Yön"}]}',
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, total_token_count=140),
    )
    sum_client, _ = _make_fake_gemini_client([fake_sum_resp])
    judge_client, _ = _make_fake_gemini_client([fake_judge_resp])

    summarizer = LectureSummarizer(provider=GeminiProvider(api_key="test-key", client=sum_client))
    summary = summarizer.summarize(["Ders notu: Gradyan inişi kayıp fonksiyonunu azaltır."])
    assert isinstance(summary, SummaryResult)
    assert summary.key_definitions["Gradyan"] == "Yön"

    evaluator = SummaryEvaluator(
        summarizer=summarizer,
        judge_provider=GeminiProvider(api_key="test-key", client=judge_client),
    )
    judge = evaluator.score_with_llm_judge("Ders notu metni", summary)
    assert judge.faithfulness_score == 5

    # AST verification: only core/llm/gemini_provider.py may import google;
    # zero production modules may import removed libraries (groq, httpx, faiss, fastembed).
    prod_files = [
        Path("app.py"),
        Path("ui_config.py"),
        Path("ui_styles.py"),
        *sorted(Path("core").rglob("*.py")),
        *sorted(Path("utils").rglob("*.py")),
        *sorted(Path("eval").rglob("*.py")),
    ]
    forbidden = {"groq", "httpx", "faiss", "fastembed", "numpy"}
    for path in prod_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported_modules = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            node.module.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        }
        assert imported_modules.isdisjoint(forbidden), f"{path}: {imported_modules & forbidden}"
        if path.as_posix() != "core/llm/gemini_provider.py":
            assert "google" not in imported_modules, f"Direct google import outside gemini_provider.py: {path}"
