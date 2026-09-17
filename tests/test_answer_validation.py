"""Tests for the post-hoc citation check. No API key and no network required."""

from __future__ import annotations

import pytest

from specassist.answer import extract_refs, validate_citations
from specassist.models import (
    AnswerConfidence,
    Chunk,
    Citation,
    RetrievedChunk,
    SpecAnswer,
)

T304_TEXT = (
    "The UE shall start timer T304 for the corresponding cell group with the "
    "value set to t304 as included in the reconfigurationWithSync. On expiry of "
    "T304 for the master cell group the UE reverts to the configuration used in "
    "the source PCell and initiates the RRC re-establishment procedure."
)
HO_TEXT = (
    "If T304 expires the UE declares handover failure and initiates RRC "
    "re-establishment towards a suitable cell."
)


def _chunk(spec: str, clause: str, text: str, title: str) -> Chunk:
    return Chunk(
        chunk_id=f"{spec}:{clause}#0",
        doc_id=f"{spec}:{clause}",
        spec=spec,
        spec_title=f"TS {spec}",
        release="Rel-17",
        clause=clause,
        clause_title=title,
        text=text,
        token_estimate=len(text.split()),
        source_path=f"/corpus/{spec}-{clause}.md",
    )


@pytest.fixture()
def results() -> list[RetrievedChunk]:
    chunks = [
        _chunk("38.331", "5.3.5.5.2", T304_TEXT, "Reconfiguration with sync"),
        _chunk("38.300", "9.2.3.2", HO_TEXT, "Handover in RRC_CONNECTED"),
    ]
    return [
        RetrievedChunk(chunk=chunk, score=10.0 - index, rank=index + 1)
        for index, chunk in enumerate(chunks)
    ]


def _answer(markdown: str, citations: list[Citation], **kwargs) -> SpecAnswer:
    payload = {
        "question": "What happens when T304 expires?",
        "confidence": AnswerConfidence.grounded,
        "answer_markdown": markdown,
        "citations": citations,
    }
    payload.update(kwargs)
    return SpecAnswer(**payload)


T304_CITATION = Citation(
    spec="38.331",
    clause="5.3.5.5.2",
    clause_title="Reconfiguration with sync",
    quote_span="start timer T304 for the corresponding cell group",
)


def test_grounded_answer_passes(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2). "
        "On expiry it reverts to the source PCell configuration and "
        "re-establishes (TS 38.331 §5.3.5.5.2).",
        [T304_CITATION],
    )
    report = validate_citations(answer, results)
    assert report.ok
    assert report.cited_refs == ["TS 38.331 §5.3.5.5.2"]
    assert report.citation_coverage == 1.0
    assert report.missing_quotes == []


def test_fabricated_clause_is_rejected(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2). "
        "The network sets t304 from the handover command (TS 38.331 §5.9.9.9).",
        [T304_CITATION],
    )
    report = validate_citations(answer, results)
    assert not report.ok
    assert "TS 38.331 §5.9.9.9" in report.unknown_refs


def test_clause_declared_only_in_citations_is_checked(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2).",
        [
            T304_CITATION,
            Citation(
                spec="38.321",
                clause="5.1.3",
                clause_title="Random access",
                quote_span="the MAC entity shall initiate random access",
            ),
        ],
    )
    report = validate_citations(answer, results)
    assert not report.ok
    assert "TS 38.321 §5.1.3" in report.unknown_refs
    assert any("listed in citations" in problem for problem in report.problems)


def test_uncited_sentence_is_flagged(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2). "
        "T304 is also used for conditional handover in later releases.",
        [T304_CITATION],
    )
    report = validate_citations(answer, results)
    assert not report.ok
    assert report.sentence_count == 2
    assert report.cited_sentence_count == 1
    assert len(report.uncited_sentences) == 1


def test_invented_quote_span_is_flagged(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2).",
        [
            Citation(
                spec="38.331",
                clause="5.3.5.5.2",
                clause_title="Reconfiguration with sync",
                quote_span="the UE shall start timer T310 and stop T304",
            )
        ],
    )
    report = validate_citations(answer, results)
    assert not report.ok
    assert report.missing_quotes
    assert any("quote" in problem for problem in report.problems)


def test_clause_word_form_is_accepted(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 clause 5.3.5.5.2).",
        [T304_CITATION],
    )
    report = validate_citations(answer, results)
    assert report.ok
    assert report.cited_refs == ["TS 38.331 §5.3.5.5.2"]


def test_grounded_with_declared_uncited_claims_is_contradictory(results):
    answer = _answer(
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2).",
        [T304_CITATION],
        uncited_claims=["T304 defaults to 2000 ms"],
    )
    report = validate_citations(answer, results)
    assert not report.ok
    assert any("grounded" in problem for problem in report.problems)


def test_refusal_is_a_pass(results):
    answer = _answer("", [], confidence=AnswerConfidence.insufficient_evidence)
    report = validate_citations(answer, results)
    assert report.ok
    assert report.sentence_count == 0


def test_refusal_with_prose_is_a_failure(results):
    answer = _answer(
        "There is no clause covering this, but T304 is probably around two seconds.",
        [],
        confidence=AnswerConfidence.insufficient_evidence,
    )
    report = validate_citations(answer, results)
    assert not report.ok


def test_answer_with_no_citation_at_all_fails(results):
    answer = _answer("The UE reverts to the source cell and re-establishes.", [])
    report = validate_citations(answer, results)
    assert not report.ok


def test_headings_and_tables_do_not_need_citations(results):
    answer = _answer(
        "## T304\n\n"
        "| timer | value |\n|---|---|\n"
        "The UE starts T304 on reconfigurationWithSync (TS 38.331 §5.3.5.5.2).",
        [T304_CITATION],
    )
    report = validate_citations(answer, results)
    assert report.ok
    assert report.sentence_count == 1


def test_extract_refs_deduplicates():
    text = (
        "First (TS 38.331 §5.3.5.5.2). Second (TS 38.331 §5.3.5.5.2). "
        "Third (TS 38.300 §9.2.3.2)."
    )
    assert extract_refs(text) == ["TS 38.331 §5.3.5.5.2", "TS 38.300 §9.2.3.2"]
