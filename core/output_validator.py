"""Validation and grounding guardrails for RAG QA, summarization, and quiz outputs."""

from __future__ import annotations

from dataclasses import dataclass

from typing import TYPE_CHECKING, Any, Sequence

from utils.exceptions import SummarizationAPIError

if TYPE_CHECKING:
    from core.bm25_search import RetrievalResult, RetrievedChunk


@dataclass(frozen=True)
class SourceCitation:
    """Grounded source excerpt and page reference derived from BM25 retrieval metadata."""

    page_number: int
    chunk_id: str
    score: float
    excerpt: str


class OutputValidator:
    """Validates retrieval sufficiency and enforces metadata-grounded citations."""

    INSUFFICIENT_CONTEXT_MESSAGE: str = (
        "Bu PDF içerisinde sorunu yanıtlamak için yeterli bilgi bulamadım."
    )
    INSUFFICIENT_CONTEXT_MESSAGE_EN: str = (
        "I could not find enough information in this PDF to answer your question."
    )
    DEFAULT_MIN_SIMILARITY_SCORE: float = 0.1
    DEFAULT_MIN_SOURCE_CHARS: int = 30

    _INSUFFICIENT_MARKERS: tuple[str, ...] = (
        "yeterli bilgi bulamadım",
        "yeterli bilgi bulunmamaktadır",
        "bu pdf içerisinde",
        "verilen kaynakta bu bilgi yer almamaktadır",
        "insufficient information",
        "could not find enough information",
        "not enough information in this pdf",
    )

    @classmethod
    def insufficient_message(cls, language: str = "tr") -> str:
        """Return controlled insufficient-context message in the requested UI language."""
        if (language or "tr").strip().lower() == "en":
            return cls.INSUFFICIENT_CONTEXT_MESSAGE_EN
        return cls.INSUFFICIENT_CONTEXT_MESSAGE

    def __init__(
        self,
        min_similarity_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
        min_source_chars: int = DEFAULT_MIN_SOURCE_CHARS,
    ) -> None:
        """Initialize relevance and minimum character thresholds for retrieval validation."""
        self.min_similarity_score: float = min_similarity_score
        self.min_source_chars: int = max(1, min_source_chars)

    def validate_retrieval_context(
        self,
        retrieval: RetrievalResult,
    ) -> tuple[bool, list[RetrievedChunk]]:
        """Check whether retrieved chunks meet the relevance score and content length thresholds."""
        relevant = [
            match
            for match in retrieval.matches
            if match.chunk.text.strip()
            and match.score > 0.0
            and match.score >= self.min_similarity_score
        ]
        if not relevant:
            return False, []

        total_chars = sum(len(match.chunk.text.strip()) for match in relevant)
        if total_chars < self.min_source_chars:
            return False, []

        return True, relevant

    @staticmethod
    def extract_page_numbers(matches: Sequence[RetrievedChunk]) -> tuple[int, ...]:
        """Extract sorted, unique, positive page numbers strictly from retriever metadata."""
        pages = sorted(
            {
                int(match.chunk.page_number)
                for match in matches
                if int(match.chunk.page_number) > 0
            }
        )
        return tuple(pages)

    @staticmethod
    def build_citations(
        matches: Sequence[RetrievedChunk],
        max_excerpt_chars: int = 240,
    ) -> tuple[SourceCitation, ...]:
        """Build user-facing source citations strictly from retrieved chunks."""
        citations: list[SourceCitation] = []
        for match in matches:
            cleaned = " ".join(match.chunk.text.split())
            if len(cleaned) > max_excerpt_chars:
                excerpt = cleaned[: max_excerpt_chars - 3].rstrip() + "..."
            else:
                excerpt = cleaned
            citations.append(
                SourceCitation(
                    page_number=int(match.chunk.page_number),
                    chunk_id=match.chunk.chunk_id,
                    score=round(float(match.score), 4),
                    excerpt=excerpt,
                )
            )
        return tuple(citations)

    def validate_qa_output(
        self,
        raw_answer: str,
        model_sufficient_flag: bool,
        matches: Sequence[RetrievedChunk],
        language: str = "tr",
    ) -> tuple[str, bool, tuple[int, ...], tuple[SourceCitation, ...]]:
        """Validate a QA model response and bind page references from retriever metadata."""
        cleaned = raw_answer.strip()
        fallback_msg = self.insufficient_message(language)
        if not cleaned or not model_sufficient_flag:
            return fallback_msg, False, (), ()

        lowered = cleaned.lower()
        if any(marker in lowered for marker in self._INSUFFICIENT_MARKERS):
            return fallback_msg, False, (), ()

        pages = self.extract_page_numbers(matches)
        citations = self.build_citations(matches)
        return cleaned, True, pages, citations

    @staticmethod
    def _deduplicate_non_empty(items: Sequence[str]) -> list[str]:
        """Strip whitespace and remove empty or duplicate items preserving order."""
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in items:
            normalized = item.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                cleaned.append(normalized)
        return cleaned

    @staticmethod
    def _heading_level(line: str) -> int | None:
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            return None
        hashes = len(stripped) - len(stripped.lstrip("#"))
        if 1 <= hashes <= 6 and len(stripped) > hashes and stripped[hashes] == " ":
            return hashes
        return None

    @classmethod
    def _strip_empty_markdown_headings(cls, text: str) -> str:
        """Remove Markdown headings that have no body content before the next heading or EOF."""
        lines = text.splitlines()
        changed = True
        while changed:
            changed = False
            kept: list[str] = []
            for idx, line in enumerate(lines):
                level = cls._heading_level(line)
                if level is None:
                    kept.append(line)
                    continue
                has_content = False
                for nxt in lines[idx + 1 :]:
                    nxt_stripped = nxt.strip()
                    if not nxt_stripped:
                        continue
                    nxt_level = cls._heading_level(nxt)
                    if nxt_level is not None and nxt_level <= level:
                        break
                    has_content = True
                    break
                if has_content:
                    kept.append(line)
                else:
                    changed = True
            lines = kept
        cleaned = "\n".join(lines).strip()
        while "\n\n\n" in cleaned:
            cleaned = cleaned.replace("\n\n\n", "\n\n")
        return cleaned

    def validate_short_summary(self, result: Any) -> Any:
        """Validate and clean a generated ``ShortSummaryResult``, raising if blank."""
        summary_text = self._strip_empty_markdown_headings(getattr(result, "summary", "").strip())
        if not summary_text:
            raise SummarizationAPIError("Üretilen kısa özet boş döndü.")
        key_points = self._deduplicate_non_empty(getattr(result, "key_points", []))
        return result.model_copy(
            update={"summary": summary_text, "key_points": key_points}
        )

    def validate_detailed_summary(self, result: Any) -> Any:
        """Validate and clean a generated ``DetailedSummaryResult``, raising if blank."""
        summary_text = self._strip_empty_markdown_headings(getattr(result, "summary", "").strip())
        if not summary_text:
            raise SummarizationAPIError("Üretilen detaylı özet boş döndü.")
        key_points = self._deduplicate_non_empty(getattr(result, "key_points", []))
        raw_defs = getattr(result, "key_definitions", {}) or {}
        cleaned_defs = {
            str(k).strip(): str(v).strip()
            for k, v in raw_defs.items()
            if str(k).strip() and str(v).strip()
        }
        return result.model_copy(
            update={
                "summary": summary_text,
                "key_points": key_points,
                "key_definitions": cleaned_defs,
            }
        )

    def validate_quiz(
        self,
        questions: Sequence[Any],
        valid_pages: set[int] | frozenset[int],
    ) -> list[Any]:
        """Validate a 5-question multiple-choice quiz against uniqueness, option, and page rules."""
        if len(questions) != 5:
            raise SummarizationAPIError(
                f"Quiz tam olarak 5 soru içermelidir (üretilen: {len(questions)})."
            )

        seen_questions: set[str] = set()
        expected_keys = {"A", "B", "C", "D"}
        validated: list[Any] = []

        for idx, q in enumerate(questions, start=1):
            q_text = str(getattr(q, "question", "")).strip()
            if not q_text:
                raise SummarizationAPIError(f"Soru {idx} metni boş olamaz.")

            norm_q = " ".join(q_text.lower().split())
            if norm_q in seen_questions:
                raise SummarizationAPIError(f"Soru {idx} başka bir soru ile tekrar ediyor.")
            seen_questions.add(norm_q)

            options = getattr(q, "options", {})
            if not isinstance(options, dict) or set(options.keys()) != expected_keys:
                raise SummarizationAPIError(
                    f"Soru {idx} tam olarak A, B, C, D şıklarına sahip olmalıdır."
                )

            cleaned_options: dict[str, str] = {}
            seen_opts: set[str] = set()
            for key in ("A", "B", "C", "D"):
                opt_val = str(options[key]).strip()
                if not opt_val:
                    raise SummarizationAPIError(f"Soru {idx} şık {key} boş olamaz.")
                norm_opt = " ".join(opt_val.lower().split())
                if norm_opt in seen_opts:
                    raise SummarizationAPIError(
                        f"Soru {idx} içinde tekrarlayan şık tespit edildi."
                    )
                seen_opts.add(norm_opt)
                cleaned_options[key] = opt_val

            correct = str(getattr(q, "correct_option", "")).strip().upper()
            if correct not in expected_keys:
                raise SummarizationAPIError(
                    f"Soru {idx} için geçersiz doğru cevap anahtarı: '{correct}'."
                )

            explanation = str(getattr(q, "explanation", "")).strip()
            source_quote = str(getattr(q, "source_quote", "")).strip()
            if not explanation or not source_quote:
                raise SummarizationAPIError(
                    f"Soru {idx} açıklama ve kaynak alıntısı içermelidir."
                )

            page_number = int(getattr(q, "page_number", 0))
            if valid_pages and page_number not in valid_pages:
                raise SummarizationAPIError(
                    f"Soru {idx} geçersiz sayfa numarası içeriyor: {page_number} "
                    f"(geçerli sayfalar: {sorted(valid_pages)})."
                )

            validated.append(
                q.model_copy(
                    update={
                        "question_number": idx,
                        "question": q_text,
                        "options": cleaned_options,
                        "correct_option": correct,
                        "explanation": explanation,
                        "source_quote": source_quote,
                        "page_number": page_number,
                    }
                )
            )

        return validated
