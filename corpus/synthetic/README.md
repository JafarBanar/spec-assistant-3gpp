# Synthetic corpus — original text, not 3GPP text

Every `.md` file in this directory is **original, hand-authored, spec-style content written
for this project**. Nothing here is copied, extracted, paraphrased line-by-line, or otherwise
derived from a 3GPP document. 3GPP specification text is copyrighted and is not redistributed
by this repository.

The files imitate the *structure and register* of 3GPP prose — clause numbering, "shall"
language, IE tables, numbered procedure steps — so that the retrieval, citation and
validation machinery can be exercised end to end on realistic input. They are technically
accurate to the author's knowledge, but they are a demonstration corpus:

**Do not cite these clauses as the standard, and do not rely on them for design or
compliance work. Read the actual specification.**

Each file carries a `synthetic: true` marker and a `notice` field in its frontmatter:

```yaml
---
spec: 38.321
title: NR; Medium Access Control (MAC) protocol specification
release: Rel-17
clause: 5.1.4
clause_title: Random Access Response reception
synthetic: true
notice: Original spec-style text authored for this demo. Not 3GPP text.
---
```

Filenames follow `<spec without dots>-<clause>.md`, e.g. `38321-5.1.4.md`.

To work against real specifications, download the ones you are entitled to use from the
[3GPP portal](https://www.3gpp.org/ftp/Specs/archive) and ingest them into `corpus/user/`,
which is git-ignored:

```bash
python -m specassist ingest --path ~/Documents/3gpp-specs
python -m specassist build
```
