"""Optional Claude reranker over the top BM25 hits.

BM25 is strong on terminology but blind to intent: a query about *when* the UE
triggers a measurement report will happily match a clause that merely lists the
report contents. One structured Claude call scores the shortlist for relevance
and returns the reordered chunk ids.

This costs a round trip, so it is opt-in behind ``--rerank``. Retrieval remains
fully functional, and fully offline, without it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from . import MODEL, get_client
from .models import RetrievedChunk

RERANK_SYSTEM_PROMPT = """\
You score how well each candidate 3GPP specification clause answers a question.

Rules:
- Score every candidate you are given, using its exact chunk_id.
- Use a 0-10 integer scale:
    10  the clause directly and completely answers the question
    7-9 the clause answers the central part of the question
    4-6 the clause is on-topic and gives supporting detail
    1-3 the clause shares terminology but does not answer the question
    0   the clause is irrelevant
- Judge only the text shown. Do not use knowledge outside these candidates.
- Do not invent chunk_ids and do not omit any candidate.
"""


class RerankScore(BaseModel):
    """One relevance judgement produced by the reranker."""

    chunk_id: str = Field(description="The candidate's chunk_id, copied exactly.")
    score: int = Field(description="Relevance from 0 (irrelevant) to 10 (direct answer).")
    reason: str = Field(description="One short clause explaining the score.")


class RerankResult(BaseModel):
    """The full set of relevance judgements for one query."""

    rankings: list[RerankScore] = Field(
        description="One entry per candidate, best first."
    )


def _format_candidates(results: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for result in results:
        blocks.append(
            f"<candidate chunk_id=\"{result.chunk.chunk_id}\" "
            f"ref=\"{result.chunk.ref}\" title=\"{result.chunk.clause_title}\">\n"
            f"{result.chunk.text}\n</candidate>"
        )
    return "\n\n".join(blocks)


def rerank(query: str, results: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
    """Reorder BM25 results using a single structured Claude call.

    Args:
        query: The engineer's question, unexpanded.
        results: BM25 results to reorder.
        top_k: Keep at most this many results after reordering.

    Returns:
        The results reordered by model score, with ranks renumbered and the
        model's 0-10 score carried in :attr:`RetrievedChunk.score`. Candidates
        the model scores 0 are dropped. If the model returns nothing usable,
        the original ordering is returned unchanged.
    """
    if not results:
        return []

    response = get_client().messages.parse(
        model=MODEL,
        max_tokens=4096,
        system=RERANK_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"Candidates:\n{_format_candidates(results)}"
                ),
            }
        ],
        output_format=RerankResult,
    )
    judgement = response.parsed_output
    if judgement is None or not judgement.rankings:
        return results

    by_id = {result.chunk.chunk_id: result for result in results}
    scored: list[tuple[int, RetrievedChunk]] = []
    for entry in judgement.rankings:
        original = by_id.pop(entry.chunk_id, None)
        if original is None or entry.score <= 0:
            continue
        scored.append((entry.score, original))
    if not scored:
        return results

    scored.sort(key=lambda pair: pair[0], reverse=True)
    reordered: list[RetrievedChunk] = []
    for rank, (score, original) in enumerate(scored, start=1):
        reordered.append(
            RetrievedChunk(chunk=original.chunk, score=float(score), rank=rank)
        )
    return reordered[:top_k] if top_k else reordered
