"""Standalone Google Gemini provider backed by the ``google-genai`` SDK."""

from dataclasses import dataclass, field
import os
import time
from typing import Any, Callable, Generic, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from utils.exceptions import LectureSummarizerError, SummarizationAPIError

TModel = TypeVar("TModel", bound=BaseModel)
TResult = TypeVar("TResult")


def normalize_language(language: str = "tr") -> tuple[str, str]:
    """Normalize UI language code into ``('tr'|'en', 'Turkish'|'English')``."""
    code = "en" if (language or "tr").strip().lower() == "en" else "tr"
    return code, ("English" if code == "en" else "Turkish")


def build_language_instruction(language: str = "tr") -> tuple[str, str, str]:
    """Return ``(lang_code, lang_name, prompt_instruction)`` for LLM outputs."""
    code, name = normalize_language(language)
    rule = (
        f"Generate the entire response in {name}. "
        f"All headings, explanations, questions, answer options and feedback must be in {name}. "
        "Do not switch to another language."
    )
    return code, name, rule


def sanitize_prompt_block(text: str, tag: str = "source_document") -> str:
    """Neutralize XML-like boundary tags inside untrusted PDF or user text."""
    return text.replace(f"</{tag}>", f"[/{tag}]").replace(f"<{tag}>", f"[{tag}]")


@dataclass(frozen=True)
class ProviderTokenUsage:
    """Normalized token consumption returned by Gemini."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMTextResponse:
    """Normalized plain-text generation response from Gemini."""

    text: str
    model_name: str
    provider_name: str
    latency_s: float
    usage: ProviderTokenUsage = field(default_factory=ProviderTokenUsage)


@dataclass(frozen=True)
class LLMStructuredResponse(Generic[TModel]):
    """Normalized schema-validated structured response from Gemini."""

    parsed: TModel
    model_name: str
    provider_name: str
    latency_s: float
    usage: ProviderTokenUsage = field(default_factory=ProviderTokenUsage)


@dataclass(frozen=True)
class ModelInfo:
    """Static metadata describing the configured Gemini model."""

    provider_name: str
    model_name: str
    supports_structured_output: bool = True
    is_configured: bool = False


@dataclass(frozen=True)
class ProviderHealth:
    """Health and readiness status of Gemini without exposing secrets."""

    provider_name: str
    model_name: str
    is_available: bool
    message: str


class GeminiProvider:
    """Standalone Google Gemini client wrapper using the ``google-genai`` SDK."""

    DEFAULT_MODEL: str = "gemini-3.8-flash"
    DEFAULT_MAX_RETRIES: int = 2
    DEFAULT_BASE_DELAY: float = 1.0
    DEFAULT_REQUEST_TIMEOUT_S: float = 25.0
    DEFAULT_TOTAL_TIMEOUT_S: float = 45.0
    _PLACEHOLDER_KEYS: frozenset[str] = frozenset({"", "your_api_key_here"})

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        total_timeout_s: float = DEFAULT_TOTAL_TIMEOUT_S,
        client: Any | None = None,
    ) -> None:
        """Initialize the Gemini provider from arguments or environment variables."""
        load_dotenv()
        resolved_key = (
            api_key
            if api_key is not None
            else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "")
        )
        resolved_model = model or os.getenv("GEMINI_MODEL") or self.DEFAULT_MODEL

        self._api_key: str = resolved_key.strip()
        self.model: str = resolved_model.strip()
        self.max_retries: int = max(0, max_retries)
        self.base_delay: float = max(0.0, base_delay)
        self.request_timeout_s: float = max(1.0, float(request_timeout_s))
        self.total_timeout_s: float = max(self.request_timeout_s, float(total_timeout_s))

        if client is not None:
            self._client: Any | None = client
        elif self._is_key_present():
            http_options = types.HttpOptions(
                timeout=max(1000, int(self.request_timeout_s * 1000)),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=self._api_key, http_options=http_options)
        else:
            self._client = None

    @property
    def provider_name(self) -> str:
        """Return canonical lowercase identifier of the provider."""
        return "gemini"

    def _is_key_present(self) -> bool:
        """Return True when a non-placeholder API key is configured."""
        return self._api_key not in self._PLACEHOLDER_KEYS

    @staticmethod
    def _mask_secret_text(message: str, secret: str) -> str:
        """Redact a configured API secret from error messages before surfacing."""
        if secret and secret in message:
            return message.replace(secret, "***")
        return message

    def _mask_secrets(self, message: str) -> str:
        """Redact any configured API key from error strings before surfacing."""
        return self._mask_secret_text(message, self._api_key)

    def _require_client(self) -> Any:
        """Ensure a Gemini client is ready before issuing an API request."""
        if self._client is None:
            raise SummarizationAPIError(
                "Gemini API key is not configured. Please set GEMINI_API_KEY in your .env file."
            )
        return self._client

    def health_check(self) -> ProviderHealth:
        """Verify whether Gemini credentials or an injected client are ready."""
        if self._client is not None and (self._is_key_present() or self._api_key == ""):
            if self._is_key_present():
                return ProviderHealth(
                    provider_name=self.provider_name,
                    model_name=self.model,
                    is_available=True,
                    message="Gemini provider is configured and ready.",
                )
            return ProviderHealth(
                provider_name=self.provider_name,
                model_name=self.model,
                is_available=True,
                message="Gemini provider is using an injected client.",
            )

        return ProviderHealth(
            provider_name=self.provider_name,
            model_name=self.model,
            is_available=False,
            message="Gemini API key is missing or uses the placeholder value.",
        )

    def model_info(self) -> ModelInfo:
        """Return static capability and configuration metadata for Gemini."""
        return ModelInfo(
            provider_name=self.provider_name,
            model_name=self.model,
            supports_structured_output=True,
            is_configured=self._client is not None,
        )

    def normalize_error(self, exc: Exception) -> LectureSummarizerError:
        """Translate Gemini SDK or transport exceptions into ``SummarizationAPIError``."""
        if isinstance(exc, LectureSummarizerError):
            return exc

        raw_message = self._mask_secrets(str(exc))
        lowered = raw_message.lower()
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)

        if status_code in (500, 503) or any(
            token in lowered
            for token in ("503", "unavailable", "overloaded", "high demand", "500", "internal")
        ):
            return SummarizationAPIError(
                "Gemini API service temporarily unavailable (503). Please retry or switch model."
            )

        if status_code == 429 or any(
            token in lowered
            for token in ("429", "resource_exhausted", "rate limit", "quota")
        ):
            return SummarizationAPIError(
                "Gemini API quota or rate limit exceeded (429). Please wait or switch model."
            )

        if status_code in (401, 403) or any(
            token in lowered
            for token in ("401", "403", "api key", "unauthenticated", "permission_denied")
        ):
            return SummarizationAPIError(
                "Gemini API authentication failed. Please verify GEMINI_API_KEY."
            )

        if isinstance(exc, TimeoutError) or any(
            token in lowered for token in ("timeout", "timed out", "deadline_exceeded", "connection")
        ):
            return SummarizationAPIError(
                "Gemini API connection or timeout error (timed out). Please retry or switch model."
            )

        clean_message = raw_message
        if "{'error'" in clean_message or '{"error"' in clean_message:
            clean_message = clean_message.split("{", 1)[0].strip().rstrip(".") or "Unexpected service error"
        return SummarizationAPIError(f"Gemini API error: {clean_message}")

    @staticmethod
    def _extract_usage(response: Any) -> ProviderTokenUsage:
        """Extract normalized token usage counts from a Gemini response."""
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return ProviderTokenUsage()
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_token_count", 0)
            or (prompt_tokens + completion_tokens)
        )
        return ProviderTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _extract_parsed_model(
        response: Any,
        response_schema: type[TModel],
    ) -> TModel:
        """Extract and validate a Pydantic model from a Gemini structured response."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, dict):
            return response_schema.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if isinstance(raw_text, str) and raw_text.strip():
            return response_schema.model_validate_json(raw_text)

        raise ValueError("Model returned no parsed structured output.")

    def _retry_with_backoff(
        self,
        operation: Callable[[], TResult],
        *,
        max_retries: int,
        base_delay: float,
        provider_label: str = "Gemini API",
        non_retryable_tokens: tuple[str, ...] = ("404", "not_found", "401", "403", "invalid_argument"),
    ) -> TResult:
        """Execute an API operation with exponential backoff retries and a total deadline."""
        last_error: Exception | None = None
        deadline = time.monotonic() + self.total_timeout_s
        attempts_used = 0
        for attempt in range(max_retries + 1):
            attempts_used += 1
            try:
                return operation()
            except Exception as exc:
                last_error = exc
                lowered = str(exc).lower()
                if non_retryable_tokens and any(tok in lowered for tok in non_retryable_tokens):
                    break
                remaining = deadline - time.monotonic()
                if attempt >= max_retries or remaining <= 0:
                    break
                delay = min(base_delay * (2**attempt), remaining)
                if delay > 0:
                    time.sleep(delay)

        assert last_error is not None
        normalized = self.normalize_error(last_error)
        raise SummarizationAPIError(
            f"{provider_label} failed after {attempts_used} attempts: {normalized}"
        ) from last_error

    def _execute_with_retry(self, operation: Callable[[], TResult]) -> TResult:
        """Execute an API call with exponential backoff retries."""
        return self._retry_with_backoff(
            operation,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            provider_label="Gemini API",
            non_retryable_tokens=("404", "not_found", "401", "403", "invalid_argument"),
        )

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMTextResponse:
        """Generate an unstructured text response using Gemini."""
        client = self._require_client()

        def _request() -> LLMTextResponse:
            start = time.perf_counter()
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            latency_s = round(time.perf_counter() - start, 4)
            raw_text = getattr(response, "text", None)
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError("Model returned an empty text response.")
            return LLMTextResponse(
                text=raw_text.strip(),
                model_name=self.model,
                provider_name=self.provider_name,
                latency_s=latency_s,
                usage=self._extract_usage(response),
            )

        return self._execute_with_retry(_request)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        temperature: float = 0.1,
    ) -> LLMStructuredResponse[TModel]:
        """Generate a schema-validated Pydantic response using Gemini."""
        client = self._require_client()

        def _request() -> LLMStructuredResponse[TModel]:
            start = time.perf_counter()
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )
            latency_s = round(time.perf_counter() - start, 4)
            parsed = self._extract_parsed_model(response, response_schema)
            return LLMStructuredResponse(
                parsed=parsed,
                model_name=self.model,
                provider_name=self.provider_name,
                latency_s=latency_s,
                usage=self._extract_usage(response),
            )

        return self._execute_with_retry(_request)
