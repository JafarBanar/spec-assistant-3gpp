"""Pydantic data models shared across the retrieval, answering and CLI layers."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Clause(BaseModel):
    """A single specification clause as loaded from disk.

    A clause is the natural retrieval unit for 3GPP specifications: it is what
    engineers cite, and it is small enough to be a useful evidence span.
    """

    doc_id: str = Field(description="Stable identifier, e.g. '38.331:5.3.5.3'.")
    spec: str = Field(description="Specification number, e.g. '38.331'.")
    spec_title: str = Field(description="Human readable specification title.")
    release: str = Field(description="3GPP release the clause was written for.")
    clause: str = Field(description="Clause number, e.g. '5.3.5.3'.")
    clause_title: str = Field(description="Clause heading.")
    text: str = Field(description="Clause body text.")
    source_path: str = Field(description="Absolute path of the file it came from.")

    @property
    def ref(self) -> str:
        """Return the canonical citation string, e.g. 'TS 38.331 §5.3.5.3'."""
        return f"TS {self.spec} §{self.clause}"


class Chunk(BaseModel):
    """An indexable unit of text that never spans a clause boundary."""

    chunk_id: str = Field(description="Stable identifier, e.g. '38.331:5.3.5.3#0'.")
    doc_id: str
    spec: str
    spec_title: str
    release: str
    clause: str
    clause_title: str
    text: str
    token_estimate: int = Field(description="Rough token count used for budgeting.")
    source_path: str

    @property
    def ref(self) -> str:
        """Return the canonical citation string for the parent clause."""
        return f"TS {self.spec} §{self.clause}"


class RetrievedChunk(BaseModel):
    """A chunk together with its retrieval score and 1-based rank."""

    chunk: Chunk
    score: float
    rank: int


class Citation(BaseModel):
    """A pointer from a sentence in the answer to a clause in the context."""

    spec: str = Field(description="Specification number, e.g. '38.331'.")
    clause: str = Field(description="Clause number, e.g. '5.3.5.3'.")
    clause_title: str = Field(description="Clause heading as shown in the context.")
    quote_span: str = Field(
        description=(
            "A short supporting phrase (at most ~15 words) copied from the clause "
            "that justifies the citation. Not a long quotation."
        )
    )

    @property
    def ref(self) -> str:
        """Return the canonical citation string, e.g. 'TS 38.331 §5.3.5.3'."""
        return f"TS {self.spec} §{self.clause}"


class AnswerConfidence(str, Enum):
    """How well the retrieved context supports the answer."""

    grounded = "grounded"
    partial = "partial"
    insufficient_evidence = "insufficient_evidence"


class SpecAnswer(BaseModel):
    """The structured answer returned by the model.

    ``uncited_claims`` must be empty whenever ``confidence`` is ``grounded``;
    the post-hoc validator re-checks this in plain Python.
    """

    question: str = Field(description="The engineer's question, restated verbatim.")
    confidence: AnswerConfidence
    answer_markdown: str = Field(
        description=(
            "The answer in Markdown. Every factual sentence carries an inline "
            "clause citation such as (TS 38.331 §5.3.5.3). Empty string when "
            "confidence is insufficient_evidence."
        )
    )
    citations: list[Citation] = Field(
        default_factory=list, description="Every clause cited in answer_markdown."
    )
    caveats: list[str] = Field(
        default_factory=list,
        description="Limits of the answer, e.g. release scope or omitted options.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Questions that would need further clauses to answer.",
    )
    uncited_claims: list[str] = Field(
        default_factory=list,
        description="Statements the model could not attach to a retrieved clause.",
    )


class ValidationReport(BaseModel):
    """Result of the programmatic citation check run after the model answers."""

    ok: bool = Field(description="True when no problems were found.")
    sentence_count: int
    cited_sentence_count: int
    citation_coverage: float = Field(
        description="cited_sentence_count / sentence_count, 0.0 when there are none."
    )
    cited_refs: list[str] = Field(
        default_factory=list, description="Distinct clause refs found in the answer."
    )
    unknown_refs: list[str] = Field(
        default_factory=list,
        description="Refs cited by the model that are not in the retrieved set.",
    )
    uncited_sentences: list[str] = Field(
        default_factory=list,
        description="Factual sentences that carry no inline citation.",
    )
    missing_quotes: list[str] = Field(
        default_factory=list,
        description=(
            "Quote spans that do not occur in the clause they are attributed to, "
            "formatted as 'ref: quote'."
        ),
    )
    declared_uncited_claims: list[str] = Field(
        default_factory=list,
        description="Claims the model itself flagged as uncited.",
    )
    problems: list[str] = Field(
        default_factory=list, description="Human readable summary of every failure."
    )


class EvalQuestion(BaseModel):
    """One bundled evaluation question with its gold clause references."""

    id: str
    question: str
    gold_refs: list[str] = Field(
        description="Clause refs that a correct retrieval must surface, e.g. "
        "'TS 38.321 §5.1.2'."
    )
    note: str = ""


class EvalResult(BaseModel):
    """Aggregate retrieval metrics over the bundled question set."""

    question_count: int
    hit_rate_at_1: float
    hit_rate_at_5: float
    hit_rate_at_8: float
    mean_reciprocal_rank: float
    misses: list[str] = Field(
        default_factory=list, description="IDs of questions with no gold hit at k."
    )
