"""Corpus loading: synthetic clause files, user-ingested specs, and chunking.

Two sources feed the index:

* ``corpus/synthetic/`` — original, spec-style clause documents written for this
  project. One Markdown file per clause, with YAML-ish frontmatter.
* ``corpus/user/`` — whatever the operator ingests from their own legally
  obtained specification files (``.txt``, ``.md``, ``.pdf``). Nothing here is
  redistributed with the repository.

Both sources converge on :class:`~specassist.models.Clause`, then on
:class:`~specassist.models.Chunk`. Chunking never crosses a clause boundary:
long clauses become several overlapping sub-chunks that keep the clause
reference, so a citation always points at a real clause.
"""

from __future__ import annotations

import re
from pathlib import Path

from .models import Chunk, Clause

FRONTMATTER_DELIMITER = "---"

#: Matches a 3GPP clause heading such as ``5.3.5.3\tRRC reconfiguration`` or
#: ``5.1.2  Random Access Procedure initialization``.
CLAUSE_HEADING_RE = re.compile(
    r"^\s*(?P<clause>\d+(?:\.\d+){1,5})\s*[\t ]\s*(?P<title>\S.*?)\s*$"
)

#: Matches a specification number embedded in a filename, e.g. ``38331-h40.txt``
#: or ``TS_38.321.pdf``.
SPEC_IN_FILENAME_RE = re.compile(r"(?<!\d)(\d{2})[._]?(\d{3})(?!\d)")

#: Words per sub-chunk and the overlap between consecutive sub-chunks.
SUBCHUNK_WORDS = 190
SUBCHUNK_OVERLAP_WORDS = 45

#: Rough words-to-tokens factor for spec prose, which is abbreviation heavy.
TOKENS_PER_WORD = 1.35


class CorpusError(RuntimeError):
    """Raised when a corpus file cannot be parsed or a dependency is missing."""


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split ``key: value`` frontmatter from a document body.

    A tiny purpose-built parser is used instead of PyYAML so the package has no
    dependency beyond ``anthropic``, ``pydantic``, ``numpy`` and ``groundcite``.

    Args:
        text: Full file contents.

    Returns:
        A ``(metadata, body)`` pair. ``metadata`` is empty when the file has no
        frontmatter block.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != FRONTMATTER_DELIMITER:
        return {}, text

    metadata: dict[str, str] = {}
    for position, line in enumerate(lines[1:], start=1):
        if line.strip() == FRONTMATTER_DELIMITER:
            body = "\n".join(lines[position + 1 :])
            return metadata, body.strip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition(":")
        if not separator:
            continue
        metadata[key.strip()] = value.strip().strip('"').strip("'")
    raise CorpusError("Unterminated frontmatter block")


def infer_spec_from_filename(path: Path) -> str:
    """Guess a specification number such as ``38.331`` from a filename."""
    match = SPEC_IN_FILENAME_RE.search(path.stem)
    if match:
        return f"{match.group(1)}.{match.group(2)}"
    return path.stem


def _clause_from_frontmatter(path: Path, metadata: dict[str, str], body: str) -> Clause:
    """Build a :class:`Clause` from a single-clause Markdown file."""
    missing = [key for key in ("spec", "clause") if not metadata.get(key)]
    if missing:
        raise CorpusError(f"{path}: frontmatter is missing {', '.join(missing)}")
    spec = metadata["spec"]
    clause = metadata["clause"]
    return Clause(
        doc_id=f"{spec}:{clause}",
        spec=spec,
        spec_title=metadata.get("title", f"TS {spec}"),
        release=metadata.get("release", "unspecified"),
        clause=clause,
        clause_title=metadata.get("clause_title", ""),
        text=body.strip(),
        source_path=str(path),
    )


def parse_clause_document(text: str, path: Path, spec: str, spec_title: str, release: str) -> list[Clause]:
    """Split a plain specification dump into clauses on 3GPP clause numbering.

    Lines that look like ``5.3.5.3<TAB>RRC reconfiguration`` start a new clause;
    everything until the next such line becomes its body. Text appearing before
    the first heading is discarded, since it is normally a cover page or table
    of contents.

    Args:
        text: The document text.
        path: Source path, recorded on each clause.
        spec: Specification number to attach, e.g. ``38.331``.
        spec_title: Human readable specification title.
        release: Release label to attach.

    Returns:
        Every clause found, in document order.
    """
    clauses: list[Clause] = []
    current_clause: str | None = None
    current_title = ""
    buffer: list[str] = []

    def flush() -> None:
        if current_clause is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return
        clauses.append(
            Clause(
                doc_id=f"{spec}:{current_clause}",
                spec=spec,
                spec_title=spec_title,
                release=release,
                clause=current_clause,
                clause_title=current_title,
                text=body,
                source_path=str(path),
            )
        )

    for line in text.splitlines():
        heading = CLAUSE_HEADING_RE.match(line)
        # A heading line is short and does not end in a sentence terminator;
        # this keeps numbered list items inside clause bodies from splitting.
        if heading and len(line.strip()) <= 90 and not line.rstrip().endswith("."):
            flush()
            current_clause = heading.group("clause")
            current_title = heading.group("title")
            buffer = []
            continue
        buffer.append(line)
    flush()
    return clauses


def extract_pdf_text(path: Path) -> str:
    """Extract text from a PDF using ``pypdf``, imported lazily.

    Args:
        path: PDF file to read.

    Returns:
        Concatenated page text.

    Raises:
        CorpusError: If ``pypdf`` is not installed.
    """
    try:
        from pypdf import PdfReader
    except ImportError as error:  # pragma: no cover - depends on environment
        raise CorpusError(
            "Reading PDF specs requires the optional 'pypdf' package. "
            "Install it with: pip install pypdf"
        ) from error

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_clause_file(path: Path) -> list[Clause]:
    """Load one file into clauses, dispatching on suffix and frontmatter."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = extract_pdf_text(path)
        metadata: dict[str, str] = {}
    else:
        raw = path.read_text(encoding="utf-8", errors="replace")
        metadata, text = parse_frontmatter(raw)

    if metadata.get("clause"):
        return [_clause_from_frontmatter(path, metadata, text)]

    spec = metadata.get("spec") or infer_spec_from_filename(path)
    spec_title = metadata.get("title", f"TS {spec}")
    release = metadata.get("release", "unspecified")
    return parse_clause_document(text, path, spec, spec_title, release)


def load_corpus(directories: list[Path]) -> list[Clause]:
    """Load every supported file under the given directories.

    Args:
        directories: Directories to walk. Missing directories are skipped.

    Returns:
        Clauses sorted by specification then clause number.
    """
    clauses: list[Clause] = []
    seen: set[str] = set()
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".pdf"} or not path.is_file():
                continue
            for clause in load_clause_file(path):
                if clause.doc_id in seen:
                    continue
                seen.add(clause.doc_id)
                clauses.append(clause)
    return sorted(clauses, key=lambda c: (c.spec, clause_sort_key(c.clause)))


def clause_sort_key(clause: str) -> tuple[int, ...]:
    """Return a numeric sort key so ``5.10`` sorts after ``5.9``."""
    parts: list[int] = []
    for piece in clause.split("."):
        digits = "".join(character for character in piece if character.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _split_words(text: str) -> list[str]:
    return text.split()


def chunk_clause(clause: Clause) -> list[Chunk]:
    """Split one clause into indexable chunks without crossing its boundary.

    Short clauses become a single chunk. Long clauses become overlapping
    sub-chunks so a sentence near a split is still retrievable, and every
    sub-chunk keeps the parent clause reference.
    """
    words = _split_words(clause.text)
    header = f"{clause.ref} {clause.clause_title}"
    chunks: list[Chunk] = []

    if len(words) <= SUBCHUNK_WORDS:
        windows = [clause.text]
    else:
        windows = []
        step = SUBCHUNK_WORDS - SUBCHUNK_OVERLAP_WORDS
        for start in range(0, len(words), step):
            window = words[start : start + SUBCHUNK_WORDS]
            if not window:
                break
            windows.append(" ".join(window))
            if start + SUBCHUNK_WORDS >= len(words):
                break

    for position, window in enumerate(windows):
        body = f"{header}\n{window}"
        chunks.append(
            Chunk(
                chunk_id=f"{clause.doc_id}#{position}",
                doc_id=clause.doc_id,
                spec=clause.spec,
                spec_title=clause.spec_title,
                release=clause.release,
                clause=clause.clause,
                clause_title=clause.clause_title,
                text=body,
                token_estimate=int(len(_split_words(body)) * TOKENS_PER_WORD),
                source_path=clause.source_path,
            )
        )
    return chunks


def chunk_clauses(clauses: list[Clause]) -> list[Chunk]:
    """Chunk every clause, preserving order."""
    chunks: list[Chunk] = []
    for clause in clauses:
        chunks.extend(chunk_clause(clause))
    return chunks
