"""Custom exception hierarchy for the Lecture Notes Summarizer."""


class LectureSummarizerError(Exception):
    """Base exception for all errors raised by the Lecture Summarizer application."""


class InvalidPDFError(LectureSummarizerError):
    """Raised when uploaded bytes are empty, malformed, or not a valid PDF document."""


class ScannedPDFError(LectureSummarizerError):
    """Raised when a PDF contains insufficient extractable text (scanned or image-only)."""


class ChunkingError(LectureSummarizerError):
    """Raised when text cannot be split into valid token-bounded chunks."""


class RetrievalError(LectureSummarizerError):
    """Raised when BM25 index creation, isolation check, or retrieval fails."""


class SummarizationAPIError(LectureSummarizerError):
    """Raised when the Gemini API or output validation fails after retries."""
