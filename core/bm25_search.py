"""Lightweight pure-Python Okapi BM25 text search index with PDF isolation."""

from collections import Counter
from dataclasses import dataclass
import math
import os
import re
import time
from typing import Sequence

from core.chunker import TextChunk
from utils.exceptions import RetrievalError


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved text chunk paired with BM25 relevance score and rank."""

    chunk: TextChunk
    score: float
    rank: int


@dataclass(frozen=True)
class RetrievalResult:
    """Container holding top-k retrieved chunks and measured retrieval latency."""

    query: str
    matches: tuple[RetrievedChunk, ...]
    retrieval_time_s: float


class BM25SearchIndex:
    """Session-scoped Okapi BM25 search index preserving PDF page metadata and isolation."""

    DEFAULT_TOP_K: int = 4
    DEFAULT_K1: float = 1.5
    DEFAULT_B: float = 0.75

    _TOKEN_PATTERN = re.compile(r"[a-z0-9çğıöşü]+")
    _APOSTROPHE_SUFFIX_PATTERN = re.compile(r"['’][a-zA-ZçğıöşüÇĞİÖŞÜ]+")
    _STOPWORDS: frozenset[str] = frozenset(
        {
            "ve", "ile", "bir", "bu", "şu", "için", "nedir", "nasıl", "ne",
            "mi", "mı", "mu", "mü", "de", "da", "ki", "en",
            "the", "is", "are", "was", "were", "of", "to", "in", "and", "or",
            "a", "an", "what", "how", "why", "who", "where", "when", "does", "do",
        }
    )

    def __init__(
        self,
        default_top_k: int | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        """Initialize an empty BM25SearchIndex."""
        resolved_k = (
            default_top_k
            if default_top_k is not None
            else int(os.getenv("TOP_K_RETRIEVAL", str(self.DEFAULT_TOP_K)))
        )
        if resolved_k < 1:
            raise RetrievalError("default_top_k must be at least 1.")

        self.default_top_k: int = resolved_k
        self.k1: float = k1
        self.b: float = b
        self._chunks: list[TextChunk] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0
        self._document_hash: str = ""
        self._build_time_s: float = 0.0

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        """Tokenize Turkish and English text for BM25 lexical matching."""
        normalized = text.replace("İ", "i").replace("I", "ı").lower()
        normalized = cls._APOSTROPHE_SUFFIX_PATTERN.sub("", normalized)
        raw_tokens = cls._TOKEN_PATTERN.findall(normalized)
        long_tokens = [tok for tok in raw_tokens if len(tok) >= 2]
        tokens = long_tokens if long_tokens else raw_tokens
        filtered = [tok for tok in tokens if tok not in cls._STOPWORDS]
        return filtered if filtered else tokens

    @property
    def is_empty(self) -> bool:
        """Return True if no chunks have been indexed yet."""
        return len(self._chunks) == 0

    @property
    def size(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks)

    @property
    def document_hash(self) -> str:
        """Return the SHA-256 identifier of the currently indexed PDF."""
        return self._document_hash

    @property
    def build_time_s(self) -> float:
        """Return measured time in seconds taken to build the BM25 index."""
        return self._build_time_s

    def clear(self) -> None:
        """Dispose the active BM25 index and stored chunk references."""
        self._chunks.clear()
        self._doc_term_freqs.clear()
        self._doc_lengths.clear()
        self._idf.clear()
        self._avgdl = 0.0
        self._document_hash = ""
        self._build_time_s = 0.0

    def build_index(
        self,
        chunks: Sequence[TextChunk],
        document_hash: str = "",
    ) -> float:
        """Build a fresh BM25 index from chunk records, replacing any previous index."""
        if not chunks:
            raise RetrievalError("Cannot build BM25 index from empty chunk list.")

        start = time.perf_counter()
        chunk_list = list(chunks)
        doc_term_freqs: list[Counter[str]] = []
        doc_lengths: list[int] = []
        df: Counter[str] = Counter()

        for chunk in chunk_list:
            tokens = self._tokenize(chunk.text)
            tf = Counter(tokens)
            doc_term_freqs.append(tf)
            doc_lengths.append(len(tokens))
            df.update(tf.keys())

        num_docs = len(chunk_list)
        avgdl = sum(doc_lengths) / num_docs if num_docs else 0.0
        idf = {
            term: math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        elapsed = time.perf_counter() - start

        self._chunks = chunk_list
        self._doc_term_freqs = doc_term_freqs
        self._doc_lengths = doc_lengths
        self._idf = idf
        self._avgdl = avgdl
        self._document_hash = document_hash
        self._build_time_s = elapsed
        return elapsed

    def search(
        self,
        query: str,
        top_k: int | None = None,
        expected_document_hash: str | None = None,
    ) -> RetrievalResult:
        """Retrieve the top-k chunks matching ``query`` using Okapi BM25."""
        if self.is_empty:
            raise RetrievalError("BM25 index is empty. Index a PDF before searching.")

        if (
            expected_document_hash is not None
            and self._document_hash != expected_document_hash
        ):
            raise RetrievalError(
                "Active BM25 index belongs to a different PDF document."
            )

        effective_k = top_k if top_k is not None else self.default_top_k
        if effective_k < 1:
            raise RetrievalError("top_k must be at least 1.")

        start = time.perf_counter()
        query_tokens = self._tokenize(query)
        scored: list[tuple[float, int]] = []

        if query_tokens and self._avgdl > 0.0:
            for idx, (tf_map, dl) in enumerate(zip(self._doc_term_freqs, self._doc_lengths)):
                if dl == 0:
                    scored.append((0.0, idx))
                    continue
                score = 0.0
                norm_factor = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                for term in query_tokens:
                    idf = self._idf.get(term)
                    if idf is None:
                        continue
                    tf = tf_map.get(term, 0)
                    if tf > 0:
                        score += idf * (tf * (self.k1 + 1.0)) / (tf + norm_factor)
                scored.append((score, idx))
        else:
            scored = [(0.0, idx) for idx in range(len(self._chunks))]

        scored.sort(key=lambda item: (-item[0], item[1]))
        bounded_k = min(effective_k, len(self._chunks))
        matches = tuple(
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=round(float(score), 6),
                rank=rank_idx,
            )
            for rank_idx, (score, idx) in enumerate(scored[:bounded_k], start=1)
        )
        elapsed = time.perf_counter() - start
        return RetrievalResult(
            query=query,
            matches=matches,
            retrieval_time_s=elapsed,
        )
