"""Session state and temporary disk lifecycle management."""

from dataclasses import dataclass, field
from pathlib import Path
import shutil
from typing import Any, MutableMapping
import uuid


@dataclass
class DocumentSessionState:
    """In-memory artifacts associated with a single active PDF document."""

    file_hash: str
    filename: str
    pdf_data: Any | None = None
    chunks: list[Any] = field(default_factory=list)
    search_index: Any | None = None
    short_summary: Any | None = None
    detailed_summary: Any | None = None
    qa_history: list[dict[str, Any]] = field(default_factory=list)
    quiz: Any | None = None
    quiz_answers: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    temp_files: list[Path] = field(default_factory=list)


class SessionManager:
    """Manages active session state, PDF change isolation, and temporary directory cleanup."""

    STATE_KEY: str = "study_session"

    def __init__(
        self,
        backing_store: MutableMapping[str, Any] | None = None,
        temp_root: Path | str = Path("temp"),
        session_id: str | None = None,
    ) -> None:
        """Initialize the SessionManager with a state mapping and temporary workspace."""
        self._store: MutableMapping[str, Any] = (
            backing_store if backing_store is not None else {}
        )
        self._temp_root: Path = Path(temp_root)

        if self.STATE_KEY not in self._store:
            resolved_id = session_id or uuid.uuid4().hex[:12]
            self._store[self.STATE_KEY] = {
                "session_id": resolved_id,
                "active_document": None,
                "cache": {},
            }

    @property
    def session_id(self) -> str:
        """Return the unique identifier for the current session."""
        return str(self._store[self.STATE_KEY]["session_id"])

    @property
    def session_temp_dir(self) -> Path:
        """Return the session-scoped temporary directory path."""
        return self._temp_root / self.session_id

    def get_active_document(self) -> DocumentSessionState | None:
        """Return the currently active DocumentSessionState, if any."""
        return self._store[self.STATE_KEY].get("active_document")

    def get_cached_entry(self, file_hash: str) -> dict[str, Any] | None:
        """Retrieve a cached document payload by SHA-256 hash, if present."""
        cache: dict[str, dict[str, Any]] = self._store[self.STATE_KEY]["cache"]
        return cache.get(file_hash)

    def set_cached_entry(self, file_hash: str, entry: dict[str, Any]) -> None:
        """Store a document payload in the session cache keyed by SHA-256 hash."""
        cache: dict[str, dict[str, Any]] = self._store[self.STATE_KEY]["cache"]
        cache[file_hash] = entry

    def ensure_temp_dir(self) -> Path:
        """Create and return the session-scoped temporary directory on disk."""
        self.session_temp_dir.mkdir(parents=True, exist_ok=True)
        return self.session_temp_dir

    def create_temp_file(self, filename: str, content: bytes) -> Path:
        """Write temporary bytes inside the session directory and track them for cleanup."""
        safe_name = Path(filename).name or "temp_artifact.bin"
        target_dir = self.ensure_temp_dir()
        target_path = target_dir / safe_name
        target_path.write_bytes(content)

        active = self.get_active_document()
        if active is not None and target_path not in active.temp_files:
            active.temp_files.append(target_path)
        return target_path

    def switch_document(self, file_hash: str, filename: str) -> DocumentSessionState:
        """Switch active document, isolating and clearing prior document state and files."""
        active = self.get_active_document()
        if active is not None and active.file_hash == file_hash:
            return active

        if active is not None:
            self._dispose_document(active)

        new_state = DocumentSessionState(file_hash=file_hash, filename=filename)
        self._store[self.STATE_KEY]["active_document"] = new_state
        return new_state

    def _dispose_document(self, doc_state: DocumentSessionState) -> None:
        """Release in-memory search indices and delete tracked temporary files."""
        for temp_path in list(doc_state.temp_files):
            try:
                if temp_path.exists() and temp_path.is_file():
                    temp_path.unlink()
            except OSError:
                pass
        doc_state.temp_files.clear()
        if doc_state.search_index is not None and hasattr(doc_state.search_index, "clear"):
            doc_state.search_index.clear()
        doc_state.search_index = None
        doc_state.qa_history.clear()
        doc_state.quiz = None
        doc_state.quiz_answers.clear()
        doc_state.short_summary = None
        doc_state.detailed_summary = None

    def __enter__(self) -> "SessionManager":
        """Enter a managed session scope."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Guarantee session and temporary directory cleanup on scope exit or error."""
        self.cleanup()

    def cleanup(self) -> None:
        """Clear all active session data, caches, and temporary files on disk."""
        session_bucket = self._store.get(self.STATE_KEY)
        if session_bucket is not None:
            active = session_bucket.get("active_document")
            if active is not None:
                self._dispose_document(active)
                session_bucket["active_document"] = None
            cache = session_bucket.get("cache")
            if isinstance(cache, dict):
                cache.clear()

        if self.session_temp_dir.exists():
            shutil.rmtree(self.session_temp_dir, ignore_errors=True)
