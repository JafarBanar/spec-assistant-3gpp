"""Command line interface: build, ingest, search, why, ask, eval."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import __version__
from .corpus import CorpusError, chunk_clauses, load_corpus
from .expand import expand_query, expansion_terms
from .index import BM25Index
from .models import EvalQuestion, EvalResult, RetrievedChunk, SpecAnswer, ValidationReport

PACKAGE_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = PACKAGE_DIR / "eval" / "questions.json"

SUPPORTED_SUFFIXES = (".md", ".txt", ".pdf")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_UNGROUNDED = 2


def project_root() -> Path:
    """Return the directory that holds ``corpus/`` and the index file.

    Prefers the repository checkout the package lives in; falls back to the
    current working directory when the package is installed elsewhere.
    """
    candidate = PACKAGE_DIR.parent
    if (candidate / "corpus").is_dir():
        return candidate
    return Path.cwd()


def default_index_path() -> Path:
    """Return the default index location, ``<project root>/index.json``."""
    return project_root() / "index.json"


def corpus_directories() -> list[Path]:
    """Return the synthetic and user corpus directories, in that order."""
    root = project_root()
    return [root / "corpus" / "synthetic", root / "corpus" / "user"]


# --------------------------------------------------------------------- output


def _hr(width: int = 78) -> str:
    return "-" * width


def _print_results(results: list[RetrievedChunk], show_text: bool, text_chars: int = 320) -> None:
    """Print ranked retrieval results in an aligned, readable form."""
    if not results:
        print("No clauses matched. Nothing in the index scores above zero for this query.")
        return
    print(f"{'#':>2}  {'SCORE':>7}  {'CLAUSE':<22}  TITLE")
    print(_hr())
    for result in results:
        chunk = result.chunk
        print(
            f"{result.rank:>2}  {result.score:>7.3f}  {chunk.ref:<22}  {chunk.clause_title}"
        )
        if show_text:
            body = " ".join(chunk.text.split())
            if len(body) > text_chars:
                body = body[:text_chars].rstrip() + " ..."
            print(f"      {chunk.spec_title} | {chunk.release} | {chunk.chunk_id}")
            print(f"      {body}")
            print()


def _print_answer(answer: SpecAnswer, report: ValidationReport) -> None:
    """Print a structured answer and its validation report."""
    print(_hr())
    print(f"CONFIDENCE: {answer.confidence.value}")
    print(_hr())
    if answer.answer_markdown.strip():
        print(answer.answer_markdown.strip())
    else:
        print(
            "No answer. The retrieved clauses do not support one, so the "
            "assistant declined rather than answering from model memory."
        )
    print()

    if answer.citations:
        print("CITATIONS")
        for citation in answer.citations:
            print(f"  {citation.ref:<22}  {citation.clause_title}")
            print(f"  {'':22}  \"{citation.quote_span}\"")
        print()
    if answer.caveats:
        print("CAVEATS")
        for caveat in answer.caveats:
            print(f"  - {caveat}")
        print()
    if answer.uncited_claims:
        print("UNCITED CLAIMS (declared by the model)")
        for claim in answer.uncited_claims:
            print(f"  - {claim}")
        print()
    if answer.follow_up_questions:
        print("FOLLOW-UP QUESTIONS")
        for question in answer.follow_up_questions:
            print(f"  - {question}")
        print()

    print("CITATION VALIDATION")
    status = "PASS" if report.ok else "FAIL"
    print(
        f"  {status}  {report.cited_sentence_count}/{report.sentence_count} factual "
        f"sentences cited ({report.citation_coverage:.0%}); "
        f"{len(report.cited_refs)} clause(s) referenced"
    )
    for problem in report.problems:
        print(f"  ! {problem}")
    for sentence in report.uncited_sentences:
        print(f"  ! uncited: {sentence}")
    for quote in report.missing_quotes:
        print(f"  ! quote not found in clause: {quote}")


# -------------------------------------------------------------------- helpers


def _load_index(path: Path) -> BM25Index:
    """Load the index, with a clear message when it has not been built yet."""
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {path}. Build one first with: python -m specassist build"
        )
    return BM25Index.load(path)


def _retrieve(
    index: BM25Index, query: str, top_k: int, use_expansion: bool
) -> list[RetrievedChunk]:
    """Expand (optionally) and run BM25."""
    return index.search(expand_query(query) if use_expansion else query, top_k=top_k)


def _load_questions() -> list[EvalQuestion]:
    payload = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return [EvalQuestion(**record) for record in payload["questions"]]


# ------------------------------------------------------------------- commands


def command_build(args: argparse.Namespace) -> int:
    """Build or incrementally update the BM25 index."""
    directories = corpus_directories()
    clauses = load_corpus(directories)
    if not clauses:
        print(
            "No clauses found. Expected Markdown clause files under "
            f"{directories[0]}",
            file=sys.stderr,
        )
        return EXIT_ERROR

    chunks = chunk_clauses(clauses)
    index_path = Path(args.index)

    if index_path.exists() and not args.rebuild:
        index = BM25Index.load(index_path)
        added = index.add_chunks(chunks)
        mode = "incremental"
    else:
        index = BM25Index.build(chunks)
        added = len(chunks)
        mode = "full"
    index.save(index_path)

    specs = sorted({clause.spec for clause in clauses})
    print(f"Index      : {index_path} ({mode} build)")
    print(f"Clauses    : {len(clauses)} from {len(specs)} specification(s)")
    print(f"Chunks     : {index.document_count} indexed ({added} added this run)")
    print(f"Vocabulary : {len(index.postings)} terms")
    print(f"Avg length : {index.average_document_length:.1f} tokens per chunk")
    print(f"Specs      : {', '.join('TS ' + spec for spec in specs)}")
    return EXIT_OK


def command_ingest(args: argparse.Namespace) -> int:
    """Copy the operator's own specification files into ``corpus/user/``."""
    source = Path(args.path).expanduser()
    if not source.is_dir():
        print(f"Not a directory: {source}", file=sys.stderr)
        return EXIT_ERROR

    destination = project_root() / "corpus" / "user"
    destination.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            target = destination / path.name
            shutil.copy2(path, target)
            copied.append(target)

    if not copied:
        print(
            f"No {', '.join(SUPPORTED_SUFFIXES)} files found under {source}",
            file=sys.stderr,
        )
        return EXIT_ERROR

    print(f"Copied {len(copied)} file(s) into {destination}")
    clauses = load_corpus([destination])
    print(f"Parsed {len(clauses)} clause(s) from the ingested files")
    for clause in clauses[:10]:
        print(f"  {clause.ref:<22}  {clause.clause_title}")
    if len(clauses) > 10:
        print(f"  ... and {len(clauses) - 10} more")
    print("\nNow run: python -m specassist build")
    print("corpus/user/ is git-ignored, so ingested spec text is never committed.")
    return EXIT_OK


def command_search(args: argparse.Namespace) -> int:
    """Retrieval only: rank clauses for a query with no model call."""
    index = _load_index(Path(args.index))
    results = _retrieve(index, args.query, args.top_k, not args.no_expand)

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "expanded_query": expand_query(args.query),
                    "results": [result.model_dump() for result in results],
                },
                indent=2,
            )
        )
        return EXIT_OK

    added = expansion_terms(args.query)
    print(f"Query    : {args.query}")
    if added and not args.no_expand:
        print(f"Expanded : + {', '.join(added)}")
    print()
    _print_results(results, show_text=args.show_text)
    return EXIT_OK


def command_why(args: argparse.Namespace) -> int:
    """Explain a BM25 score term by term for one chunk."""
    index = _load_index(Path(args.index))
    query = args.query if args.no_expand else expand_query(args.query)
    try:
        chunk = index.get(args.chunk_id)
        records = index.explain(query, args.chunk_id)
    except KeyError as error:
        print(str(error), file=sys.stderr)
        return EXIT_ERROR

    total = sum(float(record["contribution"]) for record in records)

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "chunk_id": args.chunk_id,
                    "ref": chunk.ref,
                    "total_score": round(total, 4),
                    "terms": records,
                },
                indent=2,
            )
        )
        return EXIT_OK

    print(f"Query    : {args.query}")
    print(f"Chunk    : {args.chunk_id}")
    print(f"Clause   : {chunk.ref} — {chunk.clause_title}")
    print(f"Score    : {total:.4f}")
    print()
    if not records:
        print("No query term occurs in this chunk; its BM25 score is zero.")
        return EXIT_OK
    print(f"{'TERM':<24}  {'TF':>4}  {'DF':>4}  {'IDF':>7}  {'CONTRIB':>8}  SHARE")
    print(_hr())
    for record in records:
        share = float(record["contribution"]) / total if total else 0.0
        bar = "#" * max(1, int(round(share * 30)))
        print(
            f"{str(record['term']):<24}  {record['term_frequency']:>4}  "
            f"{record['document_frequency']:>4}  {float(record['idf']):>7.3f}  "
            f"{float(record['contribution']):>8.3f}  {bar}"
        )
    return EXIT_OK


def command_ask(args: argparse.Namespace) -> int:
    """Retrieve, answer with citations, then verify the citations."""
    import anthropic

    from .answer import ask, build_context, validate_citations
    from .rerank import rerank

    index = _load_index(Path(args.index))
    results = _retrieve(index, args.question, args.top_k, not args.no_expand)

    try:
        if args.rerank and results:
            results = rerank(args.question, results, top_k=args.top_k)
        answer = ask(args.question, results)
    except anthropic.RateLimitError as error:
        print(f"Rate limited by the Anthropic API: {error}", file=sys.stderr)
        print("Wait for the retry-after interval and try again.", file=sys.stderr)
        return EXIT_ERROR
    except anthropic.APIConnectionError as error:
        print(f"Could not reach the Anthropic API: {error}", file=sys.stderr)
        print("Check network connectivity and ANTHROPIC_BASE_URL.", file=sys.stderr)
        return EXIT_ERROR
    except anthropic.APIStatusError as error:
        print(
            f"Anthropic API error {error.status_code}: {error.message}", file=sys.stderr
        )
        if error.status_code in (401, 403):
            print("Set ANTHROPIC_API_KEY (see .env.example).", file=sys.stderr)
        return EXIT_ERROR
    except TypeError as error:
        # The SDK raises TypeError, not an APIError, when it cannot resolve any
        # credential at request time. Everything else is a real bug: re-raise.
        if "authentication" not in str(error).lower():
            raise
        print("No Anthropic credentials found.", file=sys.stderr)
        print(
            "Set ANTHROPIC_API_KEY (see .env.example). Every other command "
            "runs offline.",
            file=sys.stderr,
        )
        return EXIT_ERROR

    report = validate_citations(answer, results)

    if args.json:
        print(
            json.dumps(
                {
                    "question": args.question,
                    "retrieved": [result.model_dump() for result in results],
                    "answer": answer.model_dump(mode="json"),
                    "validation": report.model_dump(),
                },
                indent=2,
            )
        )
        return EXIT_OK if report.ok else EXIT_UNGROUNDED

    if args.show_context:
        print("RETRIEVED CONTEXT")
        print(_hr())
        _print_results(results, show_text=True)
        if results:
            print(f"(context block is {len(build_context(results))} characters)\n")

    _print_answer(answer, report)
    return EXIT_OK if report.ok else EXIT_UNGROUNDED


def evaluate(index: BM25Index, questions: list[EvalQuestion], top_k: int) -> tuple[EvalResult, list[tuple[EvalQuestion, int | None]]]:
    """Score retrieval against the bundled gold clause references.

    Args:
        index: The index to query.
        questions: Evaluation questions with gold refs.
        top_k: Depth to retrieve.

    Returns:
        A pair of aggregate metrics and per-question ``(question, best_rank)``
        records, where ``best_rank`` is ``None`` when no gold clause was found.
    """
    per_question: list[tuple[EvalQuestion, int | None]] = []
    hits_at = {1: 0, 5: 0, 8: 0}
    reciprocal_total = 0.0

    for question in questions:
        results = index.search(expand_query(question.question), top_k=top_k)
        gold = set(question.gold_refs)
        best_rank: int | None = None
        for result in results:
            if result.chunk.ref in gold:
                best_rank = result.rank
                break
        per_question.append((question, best_rank))
        if best_rank is not None:
            reciprocal_total += 1.0 / best_rank
            for depth in hits_at:
                if best_rank <= depth:
                    hits_at[depth] += 1

    count = len(questions) or 1
    result = EvalResult(
        question_count=len(questions),
        hit_rate_at_1=round(hits_at[1] / count, 4),
        hit_rate_at_5=round(hits_at[5] / count, 4),
        hit_rate_at_8=round(hits_at[8] / count, 4),
        mean_reciprocal_rank=round(reciprocal_total / count, 4),
        misses=[question.id for question, rank in per_question if rank is None],
    )
    return result, per_question


def command_eval(args: argparse.Namespace) -> int:
    """Run the bundled question set and report retrieval metrics (no API calls)."""
    index = _load_index(Path(args.index))
    questions = _load_questions()
    result, per_question = evaluate(index, questions, args.top_k)

    if args.json:
        print(
            json.dumps(
                {
                    "metrics": result.model_dump(),
                    "per_question": [
                        {"id": question.id, "best_rank": rank}
                        for question, rank in per_question
                    ],
                },
                indent=2,
            )
        )
        return EXIT_OK

    print(f"{'ID':<18}  {'RANK':>4}  QUESTION")
    print(_hr())
    for question, rank in per_question:
        shown = question.question if len(question.question) <= 50 else question.question[:47] + "..."
        print(f"{question.id:<18}  {(rank if rank else '-'):>4}  {shown}")
    print(_hr())
    print(f"Questions           : {result.question_count}")
    print(f"Hit rate @1         : {result.hit_rate_at_1:.3f}")
    print(f"Hit rate @5         : {result.hit_rate_at_5:.3f}")
    print(f"Hit rate @8         : {result.hit_rate_at_8:.3f}")
    print(f"MRR                 : {result.mean_reciprocal_rank:.3f}")
    if result.misses:
        print(f"Missed              : {', '.join(result.misses)}")
    print("\nBM25 only — no model calls, no API key needed.")
    return EXIT_OK


# --------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser for every subcommand."""
    parser = argparse.ArgumentParser(
        prog="specassist",
        description=(
            "Ask 3GPP RAN questions and get answers where every factual "
            "sentence carries an exact clause citation."
        ),
    )
    parser.add_argument("--version", action="version", version=f"specassist {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_index_option(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--index",
            default=str(default_index_path()),
            help="Path to the JSON index file (default: %(default)s)",
        )

    build = subparsers.add_parser(
        "build", help="Build the BM25 index from the synthetic corpus and ingested docs"
    )
    add_index_option(build)
    build.add_argument(
        "--rebuild",
        action="store_true",
        help="Discard the existing index instead of adding to it incrementally",
    )
    build.set_defaults(func=command_build)

    ingest = subparsers.add_parser(
        "ingest", help="Copy your own .txt/.md/.pdf spec files into corpus/user/"
    )
    ingest.add_argument("--path", required=True, help="Directory holding your spec files")
    ingest.set_defaults(func=command_ingest)

    search = subparsers.add_parser(
        "search", help="Retrieval only: rank clauses for a query, no model call"
    )
    search.add_argument("query", help="Search query")
    add_index_option(search)
    search.add_argument("--top-k", type=int, default=8, help="Results to return (default: %(default)s)")
    search.add_argument("--no-expand", action="store_true", help="Disable synonym expansion")
    search.add_argument("--show-text", action="store_true", help="Print clause text excerpts")
    search.add_argument("--json", action="store_true", help="Emit JSON")
    search.set_defaults(func=command_search)

    why = subparsers.add_parser(
        "why", help="Explain a BM25 score term by term for one chunk"
    )
    why.add_argument("query", help="Search query")
    add_index_option(why)
    why.add_argument("--chunk-id", required=True, help="Chunk to explain, e.g. 38.331:5.3.5.3#0")
    why.add_argument("--no-expand", action="store_true", help="Disable synonym expansion")
    why.add_argument("--json", action="store_true", help="Emit JSON")
    why.set_defaults(func=command_why)

    ask_parser = subparsers.add_parser(
        "ask", help="Answer a question from retrieved clauses, with citation checking"
    )
    ask_parser.add_argument("question", help="Your question")
    add_index_option(ask_parser)
    ask_parser.add_argument(
        "--top-k", type=int, default=8, help="Clauses to retrieve (default: %(default)s)"
    )
    ask_parser.add_argument(
        "--rerank", action="store_true", help="Rerank the BM25 shortlist with one Claude call"
    )
    ask_parser.add_argument("--no-expand", action="store_true", help="Disable synonym expansion")
    ask_parser.add_argument("--show-context", action="store_true", help="Print the retrieved context")
    ask_parser.add_argument("--json", action="store_true", help="Emit JSON")
    ask_parser.set_defaults(func=command_ask)

    eval_parser = subparsers.add_parser(
        "eval", help="Run the bundled question set and report hit-rate@k and MRR"
    )
    add_index_option(eval_parser)
    eval_parser.add_argument(
        "--top-k", type=int, default=8, help="Retrieval depth (default: %(default)s)"
    )
    eval_parser.add_argument("--json", action="store_true", help="Emit JSON")
    eval_parser.set_defaults(func=command_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (CorpusError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return EXIT_ERROR
