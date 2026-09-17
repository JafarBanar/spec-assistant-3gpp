"""Grounded answering: retrieval-only context, citation-required prompting, and
a programmatic citation check that runs after the model has spoken.

The three layers are deliberately independent:

1. **Context** — the model sees only clauses that retrieval selected, each
   labelled with its exact citation string.
2. **Prompt** — the system prompt forbids outside knowledge, requires an inline
   citation on every factual sentence, and requires
   ``confidence = insufficient_evidence`` with an empty answer when the context
   does not support one.
3. **Verification** — :func:`validate_citations` re-checks the answer in plain
   Python: every cited clause must exist in the retrieved set, every factual
   sentence must carry a citation, and every ``quote_span`` must occur verbatim
   in the clause it is attributed to. The model cannot talk its way past this
   step, which is the point.

The generic half of that verification — extracting citations, resolving them
against the supplied sources, measuring sentence coverage and checking quoted
spans — lives in `groundcite <https://pypi.org/project/groundcite/>`_, which was
extracted from this module so the same guarantee can be reused outside 3GPP.
What stays here is the domain part: the ``TS 38.331 §5.3.5.3`` citation syntax
(``groundcite.THREEGPP``), the structured ``SpecAnswer`` fields, and the rules
that tie ``confidence`` to the rest of the answer.
"""

from __future__ import annotations

from groundcite import THREEGPP, extract_citations
from groundcite import validate as validate_text

from . import MODEL, get_client
from .models import (
    AnswerConfidence,
    RetrievedChunk,
    SpecAnswer,
    ValidationReport,
)

#: Citation syntax for this corpus: ``TS 38.331 §5.3.5.3``, also written
#: ``clause 5.3.5.3`` or ``section 5.3.5.3``. Normalises to the ``Chunk.ref``
#: form so citations and retrieved clauses compare directly.
CITATION_PATTERN = THREEGPP

SYSTEM_PROMPT = """\
You are a 3GPP RAN specification assistant. You answer questions about NR (5G)
radio access using ONLY the specification clauses supplied in the context block
of the user message.

Absolute rules:

1. CONTEXT IS YOUR ONLY SOURCE. Do not use anything you know about 3GPP,
   telecommunications, or these specifications that is not written in the
   supplied clauses. If the context contradicts what you believe, the context
   wins. Never supply a clause number that is not in the context: a confident,
   wrong clause reference is the single worst output you can produce.

2. CITE EVERY FACTUAL SENTENCE, INLINE. Each sentence that states a fact must
   end with the citation of the clause it came from, formatted exactly as
   (TS 38.331 §5.3.5.3). Use the ref string shown in the context header of the
   clause. A sentence supported by several clauses may carry several citations,
   e.g. (TS 38.321 §5.1.3, TS 38.213 §8.2). Sentences that only organise the
   answer ("There are three cases:") need no citation.

3. REFUSE WHEN THE CONTEXT IS THIN. If the clauses do not contain the answer,
   set confidence to insufficient_evidence, leave answer_markdown as an empty
   string, and use follow_up_questions to say what would need to be retrieved.
   Do not partially answer from memory. Refusing is a correct outcome, not a
   failure.

4. REPORT YOUR OWN GAPS. Any statement you could not attach to a clause goes in
   uncited_claims. uncited_claims MUST be empty when confidence is "grounded".
   Use "partial" when you can answer the central question but some sub-part is
   unsupported, and list the unsupported parts.

5. QUOTE SPANS ARE SHORT. Each citation carries quote_span: a supporting phrase
   of at most about fifteen words taken from the clause. Never reproduce a whole
   clause.

Style: write for an experienced RAN engineer. Be direct, use the standard
terminology from the clauses, and prefer specific parameter and IE names over
paraphrase. Note release scope in caveats when the clauses disagree or are
release-specific.
"""


def build_context(results: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as an explicitly labelled context block.

    Each clause is wrapped with its citation ref so the model has no reason to
    reconstruct a clause number from memory.

    Args:
        results: Retrieved chunks in rank order.

    Returns:
        The context block as text.
    """
    blocks: list[str] = []
    for result in results:
        chunk = result.chunk
        blocks.append(
            f"<clause ref=\"{chunk.ref}\" title=\"{chunk.clause_title}\" "
            f"spec_title=\"{chunk.spec_title}\" release=\"{chunk.release}\" "
            f"chunk_id=\"{chunk.chunk_id}\" bm25_rank=\"{result.rank}\">\n"
            f"{chunk.text}\n"
            f"</clause>"
        )
    return "\n\n".join(blocks)


def build_user_message(question: str, results: list[RetrievedChunk]) -> str:
    """Assemble the user turn: the question plus the labelled context block."""
    if not results:
        return (
            f"Question:\n{question}\n\n"
            "Context: (retrieval returned no clauses for this question)\n\n"
            "No clauses were retrieved, so you must answer with "
            "confidence=insufficient_evidence and an empty answer_markdown."
        )
    return (
        f"Question:\n{question}\n\n"
        f"Context — {len(results)} retrieved clause(s). These are the only "
        f"sources you may use:\n\n{build_context(results)}\n\n"
        "Answer the question using only the clauses above, citing each factual "
        "sentence inline."
    )


def ask(question: str, results: list[RetrievedChunk], max_tokens: int = 4096) -> SpecAnswer:
    """Ask Claude the question against the retrieved clauses.

    Args:
        question: The engineer's question.
        results: Retrieved clauses to use as the only source.
        max_tokens: Output budget for the call.

    Returns:
        The parsed :class:`SpecAnswer`.

    Raises:
        RuntimeError: If the model returns no parsed output.
    """
    response = get_client().messages.parse(
        model=MODEL,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, results)}],
        output_format=SpecAnswer,
    )
    answer = response.parsed_output
    if answer is None:
        raise RuntimeError(
            "The model returned no structured answer "
            f"(stop_reason={response.stop_reason})."
        )
    return answer


def extract_refs(text: str) -> list[str]:
    """Return every citation ref found in ``text``, normalised and de-duplicated.

    Thin wrapper over :func:`groundcite.extract_citations` with this corpus's
    citation syntax, kept because "ref" is the word the rest of the package uses.
    """
    return extract_citations(text, CITATION_PATTERN)


def _clause_texts(results: list[RetrievedChunk]) -> dict[str, str]:
    """Map each retrieved clause ref to its text.

    A long clause is indexed as several sub-chunks that share one ref, so the
    sub-chunk texts are joined: a quote may legitimately come from any of them.
    """
    texts: dict[str, str] = {}
    for result in results:
        chunk = result.chunk
        texts[chunk.ref] = f"{texts.get(chunk.ref, '')}\n{chunk.text}".strip()
    return texts


def validate_citations(answer: SpecAnswer, results: list[RetrievedChunk]) -> ValidationReport:
    """Verify, in plain Python, that the answer is actually grounded.

    Checks performed:

    * every clause ref cited in the prose exists in the retrieved set;
    * every clause listed in ``answer.citations`` exists in the retrieved set;
    * every ``quote_span`` occurs verbatim in the clause it is attributed to,
      ignoring case and whitespace;
    * every factual sentence carries at least one inline citation;
    * a ``grounded`` answer declares no ``uncited_claims``;
    * an ``insufficient_evidence`` answer carries no prose and no citations.

    The first four are :func:`groundcite.validate`; the last two are specific to
    :class:`~specassist.models.SpecAnswer`.

    Args:
        answer: The model's structured answer.
        results: The clauses that were actually supplied as context.

    Returns:
        A :class:`ValidationReport`. ``ok`` is True only when nothing failed.
    """
    available = [result.chunk.ref for result in results]

    if answer.confidence is AnswerConfidence.insufficient_evidence:
        problems: list[str] = []
        if answer.answer_markdown.strip():
            problems.append(
                "confidence is insufficient_evidence but answer_markdown is not empty"
            )
        if answer.citations:
            problems.append(
                "confidence is insufficient_evidence but the answer lists citations"
            )
        return ValidationReport(
            ok=not problems,
            sentence_count=0,
            cited_sentence_count=0,
            citation_coverage=0.0,
            cited_refs=[],
            unknown_refs=[],
            uncited_sentences=[],
            missing_quotes=[],
            declared_uncited_claims=answer.uncited_claims,
            problems=problems,
        )

    report = validate_text(
        answer.answer_markdown,
        sources=available,
        pattern=CITATION_PATTERN,
        quotes={citation.ref: [citation.quote_span] for citation in answer.citations},
        source_texts=_clause_texts(results),
    )
    problems = list(report.problems)

    # The structured citations list is checked too: a clause can be declared
    # there without ever appearing in the prose.
    prose_refs = report.cited_refs
    structured_refs = [citation.ref for citation in answer.citations]
    all_refs = list(dict.fromkeys(prose_refs + structured_refs))
    unknown_refs = [ref for ref in all_refs if ref not in set(available)]
    extra_unknown = [ref for ref in unknown_refs if ref not in report.unresolved_refs]
    if extra_unknown:
        problems.append(
            "clauses listed in citations but absent from the retrieved context: "
            + ", ".join(extra_unknown)
        )

    if answer.confidence is AnswerConfidence.grounded and answer.uncited_claims:
        problems.append("confidence is grounded but the model declared uncited_claims")

    return ValidationReport(
        ok=not problems,
        sentence_count=report.sentence_count,
        cited_sentence_count=report.cited_sentence_count,
        citation_coverage=report.coverage,
        cited_refs=all_refs,
        unknown_refs=unknown_refs,
        uncited_sentences=report.uncited_sentences,
        missing_quotes=report.missing_quotes,
        declared_uncited_claims=answer.uncited_claims,
        problems=problems,
    )
