"""PDF text extraction, sanitization, and per-page metadata calculation module."""

from collections import Counter
from dataclasses import dataclass
import re

import pymupdf

from utils.exceptions import InvalidPDFError
from utils.validators import PDFValidator


@dataclass(frozen=True)
class PageContent:
    """Sanitized text and quantitative metrics for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    word_count: int


@dataclass(frozen=True)
class PDFDocumentData:
    """Structured container holding extracted PDF metadata, pages, and sanitized text."""

    page_count: int
    word_count: int
    char_count: int
    avg_chars_per_page: float
    cleaned_text: str
    pages: tuple[PageContent, ...] = ()


class PDFProcessor:
    """Extracts and sanitizes text from text-based PDF lecture notes while preserving page metadata."""

    _HYPHEN_LINEBREAK_PATTERN = re.compile(
        r"([A-Za-zÀ-ÖØ-öø-ÿÇçĞğİıÖöŞşÜü])-[ \t]*\r?\n[ \t]*([A-Za-zÀ-ÖØ-öø-ÿÇçĞğİıÖöŞşÜü])"
    )
    _PAGE_LABEL_LINE_PATTERN = re.compile(
        r"(?im)^[ \t]*(?:page|slide|sayfa|slayt|p\.|s\.)[ \t]*\d+(?:[ \t]*(?:of|/)[ \t]*\d+)?[ \t]*$"
    )
    _STANDALONE_NUMBER_LINE_PATTERN = re.compile(
        r"(?m)^[ \t]*(?:[-–—\[\(][ \t]*\d{1,4}[ \t]*[-–—\]\)]|\d{1,4})[ \t]*$"
    )
    _FRACTION_PAGE_LINE_PATTERN = re.compile(
        r"(?m)^[ \t]*\d{1,4}[ \t]*/[ \t]*\d{1,4}[ \t]*$"
    )
    _HORIZONTAL_SPACE_PATTERN = re.compile(r"[ \t\u00a0]+")
    _LINE_BOUNDARY_SPACE_PATTERN = re.compile(r"[ \t]*\n[ \t]*")
    _EXCESS_NEWLINES_PATTERN = re.compile(r"\n{3,}")

    def __init__(self, validator: PDFValidator | None = None) -> None:
        """Initialize the PDFProcessor with a PDFValidator instance."""
        self._validator = validator or PDFValidator()

    @classmethod
    def sanitize_text(cls, raw_text: str) -> str:
        """Clean extracted PDF text by fixing line-wrap hyphens, page numbers, and whitespace."""
        if not raw_text:
            return ""

        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

        text = cls._HYPHEN_LINEBREAK_PATTERN.sub(r"\1\2", text)

        text = cls._PAGE_LABEL_LINE_PATTERN.sub("", text)
        text = cls._STANDALONE_NUMBER_LINE_PATTERN.sub("", text)
        text = cls._FRACTION_PAGE_LINE_PATTERN.sub("", text)

        text = cls._HORIZONTAL_SPACE_PATTERN.sub(" ", text)
        text = cls._LINE_BOUNDARY_SPACE_PATTERN.sub("\n", text)
        text = cls._EXCESS_NEWLINES_PATTERN.sub("\n\n", text)

        return text.strip()

    @classmethod
    def _strip_repetitive_headers_footers(cls, pages_text: list[str]) -> list[str]:
        """Remove short lines repeated at the top or bottom of most pages."""
        page_count = len(pages_text)
        if page_count < 3:
            return pages_text

        first_lines: Counter[str] = Counter()
        last_lines: Counter[str] = Counter()
        split_pages: list[list[str]] = []

        for page_text in pages_text:
            lines = [line.strip() for line in page_text.splitlines()]
            non_empty = [line for line in lines if line]
            split_pages.append(lines)
            if len(non_empty) >= 3:
                header_candidate = non_empty[0]
                if len(header_candidate) <= 120:
                    first_lines[header_candidate] += 1

                footer_candidate = non_empty[-1]
                is_page_indicator = bool(
                    cls._PAGE_LABEL_LINE_PATTERN.match(footer_candidate)
                    or cls._STANDALONE_NUMBER_LINE_PATTERN.match(footer_candidate)
                )
                if len(non_empty) >= 4 and is_page_indicator:
                    footer_candidate = non_empty[-2]
                if len(footer_candidate) <= 120:
                    last_lines[footer_candidate] += 1

        threshold = max(3, int(page_count * 0.5 + 0.5))
        repeated_headers = {
            line for line, count in first_lines.items() if count >= threshold
        }
        repeated_footers = {
            line for line, count in last_lines.items() if count >= threshold
        }

        if not repeated_headers and not repeated_footers:
            return pages_text

        cleaned_pages: list[str] = []
        for lines in split_pages:
            filtered = [
                line
                for line in lines
                if line not in repeated_headers and line not in repeated_footers
            ]
            cleaned_pages.append("\n".join(filtered))

        return cleaned_pages

    def extract(self, file_bytes: bytes) -> PDFDocumentData:
        """Validate, extract, and sanitize per-page text from raw PDF bytes."""
        self._validator.validate_bytes(file_bytes)

        try:
            with pymupdf.open(stream=bytes(file_bytes), filetype="pdf") as document:
                page_count = document.page_count
                raw_pages = [page.get_text("text") for page in document]
        except InvalidPDFError:
            raise
        except Exception as exc:
            raise InvalidPDFError(
                f"Failed to extract text from PDF document: {exc}"
            ) from exc

        filtered_pages = self._strip_repetitive_headers_footers(raw_pages)

        page_records: list[PageContent] = []
        non_empty_texts: list[str] = []
        for page_num, page_raw in enumerate(filtered_pages, start=1):
            sanitized_page = self.sanitize_text(page_raw)
            page_records.append(
                PageContent(
                    page_number=page_num,
                    text=sanitized_page,
                    char_count=len(sanitized_page),
                    word_count=len(sanitized_page.split()),
                )
            )
            if sanitized_page:
                non_empty_texts.append(sanitized_page)

        cleaned_text = "\n\n".join(non_empty_texts)
        char_count = len(cleaned_text)
        word_count = len(cleaned_text.split())
        avg_chars_per_page = self._validator.validate_text_density(
            total_chars=char_count,
            page_count=page_count,
        )

        return PDFDocumentData(
            page_count=page_count,
            word_count=word_count,
            char_count=char_count,
            avg_chars_per_page=avg_chars_per_page,
            cleaned_text=cleaned_text,
            pages=tuple(page_records),
        )
