"""Validation utilities for PDF integrity, size/page limits, and text density."""

import os

import pymupdf

from utils.exceptions import InvalidPDFError, ScannedPDFError


class PDFValidator:
    """Validates uploaded PDF bytes for structural integrity, limits, and extractable text."""

    DEFAULT_MIN_AVG_CHARS_PER_PAGE: float = 100.0
    DEFAULT_MAX_PAGES: int = 50
    DEFAULT_MAX_FILE_SIZE_BYTES: int = 25 * 1024 * 1024

    def __init__(
        self,
        min_avg_chars_per_page: float = DEFAULT_MIN_AVG_CHARS_PER_PAGE,
        max_pages: int | None = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        """Initialize the validator with text-density, page, and size thresholds."""
        resolved_max_pages = (
            max_pages
            if max_pages is not None
            else int(os.getenv("MAX_PDF_PAGES", str(self.DEFAULT_MAX_PAGES)))
        )
        if resolved_max_pages < 1:
            raise ValueError("max_pages must be at least 1.")
        if max_file_size_bytes < 1:
            raise ValueError("max_file_size_bytes must be positive.")

        self.min_avg_chars_per_page = min_avg_chars_per_page
        self.max_pages = resolved_max_pages
        self.max_file_size_bytes = max_file_size_bytes

    def validate_bytes(self, file_bytes: bytes) -> None:
        """Verify that raw bytes are non-empty, within limits, and form a valid readable PDF."""
        if not isinstance(file_bytes, (bytes, bytearray)) or len(file_bytes) == 0:
            raise InvalidPDFError("Uploaded file is empty. Please upload a valid PDF.")

        raw_bytes = bytes(file_bytes)
        if len(raw_bytes) > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            raise InvalidPDFError(
                f"Uploaded PDF exceeds the maximum allowed size of {max_mb:.1f} MB."
            )

        if b"%PDF-" not in raw_bytes[:1024]:
            raise InvalidPDFError(
                "Invalid file format: missing PDF header signature (%PDF-)."
            )

        try:
            with pymupdf.open(stream=raw_bytes, filetype="pdf") as document:
                if document.is_encrypted and not document.authenticate(""):
                    raise InvalidPDFError(
                        "The uploaded PDF is password-protected and cannot be read."
                    )
                if document.page_count < 1:
                    raise InvalidPDFError("The uploaded PDF contains no pages.")
                if document.page_count > self.max_pages:
                    raise InvalidPDFError(
                        f"The uploaded PDF has {document.page_count} pages, exceeding "
                        f"the maximum limit of {self.max_pages} pages."
                    )
        except InvalidPDFError:
            raise
        except Exception as exc:
            raise InvalidPDFError(
                f"Corrupted or unreadable PDF structure: {exc}"
            ) from exc

    def validate_text_density(self, total_chars: int, page_count: int) -> float:
        """Compute average characters per page and reject scanned or image-only PDFs."""
        avg_chars_per_page = total_chars / max(page_count, 1)
        if avg_chars_per_page < self.min_avg_chars_per_page:
            raise ScannedPDFError(
                f"Detected low text density ({avg_chars_per_page:.1f} chars/page). "
                "This appears to be a scanned or image-only PDF. "
                "Version 1 supports text-based PDFs only."
            )
        return avg_chars_per_page
