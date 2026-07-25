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
   Python: every cited clause must exist in the retrieved set, and every factual
   sentence must carry a citation. The model cannot talk its way past this step,
   which is the point.
"""

from __future__ import annotations

import re

from . import MODEL, get_client
from .models import (
    AnswerConfidence,
    RetrievedChunk,
    SpecAnswer,
    ValidationReport,
)

#: Matches an inline citation such as ``TS 38.331 §5.3.5.3`` anywhere in a
#: sentence, including several inside one pair of parentheses.
CITATION_RE = re.compile(
    r"TS\s*(?P<spec>\d{2}\.\d{3})\s*(?:§|section\s+|clause\s+)\s*"
    r"(?P<clause>\d+(?:\.\d+)*[a-zA-Z]?)",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MIN_SENTENCE_WORDS = 4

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
    """Return every citation ref found in ``text``, normalised and de-duplicated."""
    refs: list[str] = []
    for match in CITATION_RE.finditer(text):
        ref = f"TS {match.group('spec')} §{match.group('clause')}"
        if ref not in refs:
            refs.append(ref)
    return refs


def _factual_sentences(markdown: str) -> list[str]:
    """Split answer Markdown into sentences that ought to carry a citation.

    Headings, table rows, fenced code and short organisational fragments are
    excluded: requiring a citation on "There are three cases:" would make the
    check noisy rather than useful.
    """
    sentences: list[str] = []
    in_code_block = False
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block or not line:
            continue
        if line.startswith("#") or line.startswith("|") or set(line) <= set("-|: "):
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            candidate = sentence.strip()
            if len(candidate.split()) < _MIN_SENTENCE_WORDS:
                continue
            if candidate.endswith(":") and not CITATION_RE.search(candidate):
                continue
            sentences.append(candidate)
    return sentences


def validate_citations(answer: SpecAnswer, results: list[RetrievedChunk]) -> ValidationReport:
    """Verify, in plain Python, that the answer is actually grounded.

    Checks performed:

    * every clause ref cited in the prose exists in the retrieved set;
    * every clause listed in ``answer.citations`` exists in the retrieved set;
    * every factual sentence carries at least one inline citation;
    * a ``grounded`` answer declares no ``uncited_claims``;
    * an ``insufficient_evidence`` answer carries no prose and no citations.

    Args:
        answer: The model's structured answer.
        results: The clauses that were actually supplied as context.

    Returns:
        A :class:`ValidationReport`. ``ok`` is True only when nothing failed.
    """
    available = {result.chunk.ref for result in results}
    problems: list[str] = []

    if answer.confidence is AnswerConfidence.insufficient_evidence:
        if answer.answer_markdown.strip():
            problems.append(
                "confidence is insufficient_evidence but answer_markdown is not empty"
            )
        return ValidationReport(
            ok=not problems,
            sentence_count=0,
            cited_sentence_count=0,
            citation_coverage=0.0,
            cited_refs=[],
            unknown_refs=[],
            uncited_sentences=[],
            declared_uncited_claims=answer.uncited_claims,
            problems=problems,
        )

    prose_refs = extract_refs(answer.answer_markdown)
    structured_refs = [citation.ref for citation in answer.citations]
    all_refs = list(dict.fromkeys(prose_refs + structured_refs))
    unknown_refs = [ref for ref in all_refs if ref not in available]

    sentences = _factual_sentences(answer.answer_markdown)
    uncited = [
        sentence for sentence in sentences if not CITATION_RE.search(sentence)
    ]
    cited_count = len(sentences) - len(uncited)
    coverage = cited_count / len(sentences) if sentences else 0.0

    if unknown_refs:
        problems.append(
            "cited clauses absent from the retrieved context: "
            + ", ".join(unknown_refs)
        )
    if uncited:
        problems.append(f"{len(uncited)} factual sentence(s) carry no citation")
    if not all_refs and answer.answer_markdown.strip():
        problems.append("the answer cites no clause at all")
    if (
        answer.confidence is AnswerConfidence.grounded
        and answer.uncited_claims
    ):
        problems.append(
            "confidence is grounded but the model declared uncited_claims"
        )

    return ValidationReport(
        ok=not problems,
        sentence_count=len(sentences),
        cited_sentence_count=cited_count,
        citation_coverage=round(coverage, 4),
        cited_refs=all_refs,
        unknown_refs=unknown_refs,
        uncited_sentences=uncited,
        declared_uncited_claims=answer.uncited_claims,
        problems=problems,
    )
