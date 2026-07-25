"""A from-scratch BM25 index over clause-level chunks.

Why BM25 and not embeddings: queries against specifications are dominated by
exact terminology — information element names, message names, timer names,
procedure names. Lexical scoring is strong on exactly that, needs no service to
call, no model to download and no API key, and — the property this project cares
about most — every score can be decomposed term by term with :meth:`BM25Index.explain`.
A retrieval layer you can audit is a retrieval layer you can trust to ground an
answer.

Implementation notes:

* Okapi BM25 with ``k1 = 1.5`` and ``b = 0.75``.
* ``idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))``, which stays positive for
  terms that occur in nearly every document.
* Scores for one query are accumulated in a single numpy vector over documents.
* The index persists as JSON: readable, diffable, and inspectable by hand.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .models import Chunk, RetrievedChunk

INDEX_FORMAT_VERSION = 1
K1 = 1.5
B = 0.75

#: Token characters kept verbatim: letters, digits, hyphen, slash, dot and
#: underscore. This keeps "CSI-RS", "38.331", "drx-InactivityTimer" and
#: "SS/PBCH" intact instead of shredding them into noise.
_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/.]*")
_ALPHA_DIGIT_BOUNDARY_RE = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

#: Function words and interrogatives. Removing these matters more than usual
#: here: "how" or "when" is rare in spec prose, so without a stop list a single
#: incidental occurrence would earn a high IDF and hijack the ranking.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then than that this these those there here
    is are was were be been being am
    do does did doing done
    have has had having
    of in on at by for with from to into onto over under about as
    it its it's they them their we our you your i me my
    what which who whom whose when where why how
    can could may might must should would will shall
    not no nor only just also very much many more most some any each
    please tell explain describe give show list
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Tokenize spec text while preserving 3GPP identifiers.

    Each raw token is emitted in lowercase, plus useful variants:

    * hyphen, slash and dot separated parts (``csi-rs`` -> ``csi``, ``rs``)
    * the separator-free join (``csi-rs`` -> ``csirs``)
    * alphabetic/numeric splits (``sib1`` -> ``sib``, ``1``)
    * camelCase splits (``drx-InactivityTimer`` -> ``inactivity``, ``timer``)

    Emitting variants alongside the original means a query for "SIB 1" and a
    clause writing "SIB1" match, without losing the precision of the exact form.

    Args:
        text: Text to tokenize.

    Returns:
        The token list, including duplicates (BM25 needs term frequencies).
    """
    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text):
        raw = raw.strip(".-/_")
        if not raw:
            continue
        lowered = raw.lower()
        if lowered not in STOPWORDS:
            tokens.append(lowered)

        variants: list[str] = []
        if any(separator in raw for separator in "-/._"):
            parts = [part for part in re.split(r"[-/._]", raw) if part]
            variants.extend(parts)
            if len(parts) > 1:
                variants.append("".join(parts))
        variants.extend(_ALPHA_DIGIT_BOUNDARY_RE.split(raw))
        variants.extend(_CAMEL_BOUNDARY_RE.split(raw))

        for variant in variants:
            candidate = variant.lower().strip(".-/_")
            if not candidate or candidate == lowered or candidate in STOPWORDS:
                continue
            tokens.append(candidate)
    return tokens


class BM25Index:
    """An in-memory BM25 index with JSON persistence and score explanations."""

    def __init__(self, k1: float = K1, b: float = B) -> None:
        """Create an empty index.

        Args:
            k1: Term-frequency saturation parameter.
            b: Length-normalisation parameter.
        """
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self.doc_lengths: list[int] = []
        self.postings: dict[str, dict[int, int]] = {}
        self._position_by_id: dict[str, int] = {}

    # ------------------------------------------------------------------ build

    @property
    def document_count(self) -> int:
        """Number of indexed chunks."""
        return len(self.chunks)

    @property
    def average_document_length(self) -> float:
        """Mean chunk length in tokens, used for length normalisation."""
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths) / len(self.doc_lengths)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add chunks that are not already indexed.

        This is what makes rebuilds incremental: ingesting a new specification
        only tokenizes the new clauses, and existing postings are untouched.

        Args:
            chunks: Candidate chunks.

        Returns:
            How many chunks were actually added.
        """
        added = 0
        for chunk in chunks:
            if chunk.chunk_id in self._position_by_id:
                continue
            position = len(self.chunks)
            self._position_by_id[chunk.chunk_id] = position
            self.chunks.append(chunk)

            tokens = tokenize(chunk.text)
            self.doc_lengths.append(len(tokens))
            frequencies: dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            for term, frequency in frequencies.items():
                self.postings.setdefault(term, {})[position] = frequency
            added += 1
        return added

    @classmethod
    def build(cls, chunks: list[Chunk], k1: float = K1, b: float = B) -> "BM25Index":
        """Build a fresh index over ``chunks``."""
        index = cls(k1=k1, b=b)
        index.add_chunks(chunks)
        return index

    # ----------------------------------------------------------------- search

    def idf(self, term: str) -> float:
        """Inverse document frequency of ``term`` (0.0 when unseen)."""
        document_frequency = len(self.postings.get(term, {}))
        if document_frequency == 0:
            return 0.0
        return math.log(
            1.0
            + (self.document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    def _score_vector(self, query_tokens: list[str]) -> np.ndarray:
        """Accumulate BM25 scores over all documents for ``query_tokens``."""
        scores = np.zeros(self.document_count, dtype=np.float64)
        if self.document_count == 0:
            return scores

        lengths = np.asarray(self.doc_lengths, dtype=np.float64)
        average_length = self.average_document_length or 1.0
        denominator_base = self.k1 * (1.0 - self.b + self.b * lengths / average_length)

        # A term repeated in the query (often an artefact of expansion) counts
        # once; repetition should not silently reweight the ranking.
        for term in dict.fromkeys(query_tokens):
            postings = self.postings.get(term)
            if not postings:
                continue
            positions = np.fromiter(postings.keys(), dtype=np.int64, count=len(postings))
            frequencies = np.fromiter(
                postings.values(), dtype=np.float64, count=len(postings)
            )
            contribution = (
                self.idf(term)
                * frequencies
                * (self.k1 + 1.0)
                / (frequencies + denominator_base[positions])
            )
            np.add.at(scores, positions, contribution)
        return scores

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        """Return the ``top_k`` best-scoring chunks for ``query``.

        Args:
            query: Query text (already expanded, if expansion is wanted).
            top_k: Maximum number of results.

        Returns:
            Results ordered by descending score, with 1-based ranks. Chunks
            scoring zero are omitted, so an off-topic query returns nothing and
            the answering layer can refuse instead of inventing an answer.
        """
        if self.document_count == 0:
            return []
        scores = self._score_vector(tokenize(query))
        if not scores.any():
            return []

        count = min(top_k, self.document_count)
        candidates = np.argpartition(-scores, count - 1)[:count]
        ordered = candidates[np.argsort(-scores[candidates], kind="stable")]

        results: list[RetrievedChunk] = []
        for rank, position in enumerate(ordered, start=1):
            score = float(scores[position])
            if score <= 0.0:
                break
            results.append(
                RetrievedChunk(chunk=self.chunks[int(position)], score=score, rank=rank)
            )
        return results

    def explain(self, query: str, chunk_id: str) -> list[dict[str, float | str | int]]:
        """Decompose the score of one chunk into per-term contributions.

        Args:
            query: Query text.
            chunk_id: The chunk to explain.

        Returns:
            One record per matching term with its document frequency, term
            frequency, IDF and score contribution, sorted by contribution.

        Raises:
            KeyError: If ``chunk_id`` is not in the index.
        """
        if chunk_id not in self._position_by_id:
            raise KeyError(f"unknown chunk_id: {chunk_id}")
        position = self._position_by_id[chunk_id]
        length = self.doc_lengths[position]
        average_length = self.average_document_length or 1.0
        denominator_base = self.k1 * (1.0 - self.b + self.b * length / average_length)

        records: list[dict[str, float | str | int]] = []
        for term in dict.fromkeys(tokenize(query)):
            postings = self.postings.get(term)
            if not postings or position not in postings:
                continue
            frequency = float(postings[position])
            idf = self.idf(term)
            contribution = (
                idf * frequency * (self.k1 + 1.0) / (frequency + denominator_base)
            )
            records.append(
                {
                    "term": term,
                    "term_frequency": int(frequency),
                    "document_frequency": len(postings),
                    "idf": round(idf, 4),
                    "contribution": round(contribution, 4),
                }
            )
        return sorted(
            records, key=lambda record: float(record["contribution"]), reverse=True
        )

    def get(self, chunk_id: str) -> Chunk:
        """Return one indexed chunk by id.

        Raises:
            KeyError: If ``chunk_id`` is not in the index.
        """
        if chunk_id not in self._position_by_id:
            raise KeyError(f"unknown chunk_id: {chunk_id}")
        return self.chunks[self._position_by_id[chunk_id]]

    # ------------------------------------------------------------ persistence

    def save(self, path: Path) -> None:
        """Write the index to ``path`` as JSON."""
        payload = {
            "version": INDEX_FORMAT_VERSION,
            "k1": self.k1,
            "b": self.b,
            "chunks": [chunk.model_dump() for chunk in self.chunks],
            "doc_lengths": self.doc_lengths,
            "postings": {
                term: {str(position): frequency for position, frequency in postings.items()}
                for term, postings in sorted(self.postings.items())
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Read an index previously written by :meth:`save`.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the file was written by an incompatible version.
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_FORMAT_VERSION:
            raise ValueError(
                f"{path} has index format version {payload.get('version')}, "
                f"expected {INDEX_FORMAT_VERSION}. Rebuild with: specassist build"
            )
        index = cls(k1=payload["k1"], b=payload["b"])
        index.chunks = [Chunk(**record) for record in payload["chunks"]]
        index.doc_lengths = list(payload["doc_lengths"])
        index.postings = {
            term: {int(position): frequency for position, frequency in postings.items()}
            for term, postings in payload["postings"].items()
        }
        index._position_by_id = {
            chunk.chunk_id: position for position, chunk in enumerate(index.chunks)
        }
        return index
