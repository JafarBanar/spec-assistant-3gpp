# spec-assistant-3gpp

A retrieval-augmented assistant over 3GPP NR specifications (TS 38-series) that answers RAN
engineering questions with exact clause citations — or refuses to answer at all.

**The defining property: every factual sentence in an answer carries a clause citation, and
the system refuses to answer from model memory when retrieval finds nothing relevant.**
Uncited answers are the failure mode this project exists to prevent.

---

## The problem

Engineers lose hours in the specs. Answering "when exactly does the UE start T304, and what
does it do when it expires" means finding TS 38.331 §5.3.5.5.2, reading its cross-references
into §5.3.5.3, and checking whether TS 38.300 says something different at stage 2. The
lookup is slow, and the specs are written to be precise rather than searchable.

A general chatbot answers that question instantly, in fluent RAN vocabulary, with a clause
number that is often wrong. That is worse than no answer. A wrong clause number is expensive
in a way a wrong sentence is not: it survives review, gets pasted into a design document or a
compliance matrix, and is only caught when someone finally opens the PDF. The confident
citation is exactly the part a reader cannot verify at a glance and is therefore most likely
to trust.

This project is built around the opposite bias. It would rather return nothing than return
something plausible.

---

## What it does

- **Clause-level retrieval** over a corpus of NR specification clauses, using a from-scratch
  BM25 index (no vector database, no embedding service, no network dependency).
- **3GPP-aware tokenization** that keeps `CSI-RS`, `SIB1`, `drx-InactivityTimer` and
  `38.331` intact, while still matching `SIB 1` against `SIB1`.
- **Query expansion** through a hand-built abbreviation and synonym map (RACH ↔ random
  access, CHO ↔ conditional reconfiguration, BWP ↔ bandwidth part, and ~70 more).
- **Citation-required answering**: the model sees only retrieved clauses and must cite each
  factual sentence inline.
- **Programmatic citation validation** after the answer is produced — the model cannot mark
  its own homework.
- **Optional Claude reranking** of the BM25 shortlist (`--rerank`), one structured call.
- **Inspectable retrieval**: `search` shows the ranking, `why` decomposes any score into
  per-term contributions.
- **Reproducible evaluation**: `eval` reports hit-rate@k and MRR over a bundled question set
  using BM25 only, with no API calls.

### A cited answer

```console
$ python -m specassist ask "Which timer runs during reconfiguration with sync and what happens if it expires?"
------------------------------------------------------------------------------
CONFIDENCE: grounded
------------------------------------------------------------------------------
On reception of `reconfigurationWithSync` the UE starts timer T304 for the
corresponding cell group, with the value taken from the `t304` field of that IE
(TS 38.331 §5.3.5.5.2). It also stops T310 for the SpCell if running, resets the MAC
entity of the cell group, and applies `newUE-Identity` as the C-RNTI
(TS 38.331 §5.3.5.5.2).

The reconfiguration is complete when random access towards the target SpCell succeeds
and `RRCReconfigurationComplete` has been submitted to lower layers, at which point the
UE stops T304 (TS 38.331 §5.3.5.5.2).

On expiry of T304 for the master cell group, the UE reverts to the configuration used in
the source PCell — excluding any physical cell group configuration — and initiates the RRC
re-establishment procedure (TS 38.331 §5.3.5.5.2). Expiry of T304 for a secondary cell
group instead triggers the SCG failure information procedure with `failureType` set to
`synchReconfigFailure-SCG` (TS 38.331 §5.3.5.5.2). At stage 2 the same event is described
as handover failure, after which the UE declares failure and re-establishes
(TS 38.300 §9.2.3.2).

CITATIONS
  TS 38.331 §5.3.5.5.2    Reconfiguration with sync
                          "start timer T304 for the corresponding cell group"
  TS 38.300 §9.2.3.2      Handover in RRC_CONNECTED
                          "If T304 expires ... the UE declares handover failure"

CAVEATS
  - The retrieved clauses do not give the permitted value range for t304.

CITATION VALIDATION
  PASS  5/5 factual sentences cited (100%); 2 clause(s) referenced
```

### A correct refusal

The corpus used below has no PDCP clauses, so retrieval returns adjacent-but-wrong material
— the protocol-stack overview mentions PDCP duplication in one sentence, which is enough to
score highly and nowhere near enough to answer the question:

```console
$ python -m specassist ask "How does the MAC entity activate PDCP duplication, and which RLC entity is used for the primary leg?"
------------------------------------------------------------------------------
CONFIDENCE: insufficient_evidence
------------------------------------------------------------------------------
No answer. The retrieved clauses do not support one, so the assistant declined
rather than answering from model memory.

FOLLOW-UP QUESTIONS
  - Which clause of TS 38.323 defines the transmitting PDCP entity behaviour when
    duplication is activated?
  - Which clause of TS 38.321 defines the Duplication Activation/Deactivation MAC CE?

CITATION VALIDATION
  PASS  0/0 factual sentences cited (0%); 0 clause(s) referenced
```

The retrieval layer was not silent here — it returned the user-plane protocol stack clause
with a high score. The refusal came from the answering layer recognising that "on-topic" is
not the same as "answers the question". Ingest TS 38.323 (see *Corpus & copyright*) and the
same question becomes answerable, with citations.

`ask` exits `0` when validation passes, `2` when the answer fails validation, and `1` on an
operational error — so it can be wired into CI or a batch harness.

---

## Grounding guarantees

Three independent layers. Each one alone is defeatable; the combination is what makes an
uncited or fabricated clause number hard to produce.

**1. Retrieval-only context.** The model is given a context block containing nothing but the
clauses BM25 (optionally reranked) selected, each wrapped with its exact citation string:

```
<clause ref="TS 38.331 §5.3.5.5.2" title="Reconfiguration with sync" release="Rel-17" ...>
```

There is no reason for the model to reconstruct a clause number from memory, because the
correct string is sitting next to the text. When retrieval returns nothing, the context block
says so explicitly and instructs a refusal.

**2. Citation-required prompting.** The system prompt forbids using knowledge outside the
supplied clauses, requires an inline citation on every factual sentence, requires
`confidence = insufficient_evidence` with an empty answer when the context does not support
one, and requires any unsupported statement to be listed in `uncited_claims`. The answer
comes back as a validated Pydantic model (`SpecAnswer`) rather than free text, so the
structure is guaranteed before anything is inspected.

**3. Post-hoc programmatic validation.** `validate_citations()` runs in plain Python, with
no model involved:

- every clause ref appearing in the prose is checked against the set of clauses that were
  actually retrieved — a citation to anything else is flagged as fabricated;
- every clause in the structured `citations` list is checked the same way;
- every `quote_span` must occur verbatim in the clause it is attributed to, ignoring case
  and whitespace — a quote the model composed rather than copied is flagged;
- the answer is split into factual sentences (headings, table rows and fenced code excluded)
  and each is checked for at least one inline citation;
- a `grounded` answer that declares its own `uncited_claims` is flagged as contradictory;
- an `insufficient_evidence` answer that nonetheless contains prose is flagged.

The result is a `ValidationReport` printed alongside every answer, and a non-zero exit code
when it fails. This layer is deliberately dumb, deterministic and cheap — it is the part that
still works when the model is having a bad day.

The corpus-independent half of it — extracting citations, resolving them against the supplied
sources, measuring sentence coverage, checking quoted spans — was extracted into
[**groundcite**](https://pypi.org/project/groundcite/), a zero-dependency package this project
now depends on. What stays in `answer.py` is the 3GPP part: the `TS 38.331 §5.3.5.3` citation
syntax, the `SpecAnswer` fields, and the rules that tie `confidence` to the rest of the answer.

```python
from groundcite import validate, THREEGPP

report = validate(answer_markdown, sources=[c.chunk.ref for c in retrieved], pattern=THREEGPP)
report.ok, report.unresolved_refs, report.coverage
```

---

## Retrieval design

### Why BM25 for specification text

Spec queries are dominated by exact terminology: IE names (`condExecutionCond`), message
names (`RRCReestablishmentRequest`), timer names (`T304`), MAC CE names, procedure names.
This is the regime where lexical retrieval is strongest and dense retrieval's paraphrase
tolerance buys the least — "measurement report" and "measurement configuration" are
semantically adjacent and operationally different, and an embedding model is quite happy to
blur them.

The practical arguments matter as much as the accuracy argument:

- **Zero setup, zero services.** No vector database to run, no embedding endpoint to call,
  no model weights to download. `pip install`, `build`, done — offline, on any machine.
- **The index is inspectable.** It is a JSON file. You can read it, diff it, and grep it.
- **Every score is explainable.** `why` decomposes a document's score into per-term
  contributions with term frequency, document frequency and IDF. When a retrieval looks
  wrong you can see precisely which token caused it, which is not true of a cosine
  similarity between two vectors:

```console
$ python -m specassist why "Which timer does the UE start on reconfiguration with sync?" \
      --chunk-id "38.331:5.3.5.5.2#0"
Query    : Which timer does the UE start on reconfiguration with sync?
Chunk    : 38.331:5.3.5.5.2#0
Clause   : TS 38.331 §5.3.5.5.2 — Reconfiguration with sync
Score    : 11.9514

TERM                        TF    DF      IDF   CONTRIB  SHARE
------------------------------------------------------------------------------
sync                         5    10    2.321     4.278  ###########
reconfiguration              5    12    2.147     3.957  ##########
timer                        2    27    1.359     1.796  #####
start                        1    19    1.702     1.529  ####
ue                           2    79    0.297     0.393  #
```

Debuggability is not a consolation prize here. A grounding system whose retrieval step is
opaque cannot be audited, and an unauditable grounding system is a trust exercise.

### Implementation

Okapi BM25 (`k1 = 1.5`, `b = 0.75`) in ~80 lines of pure Python and numpy, with
`idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))`. Scoring accumulates into a single numpy
vector over documents. The index persists as JSON and supports incremental rebuilds: newly
ingested clauses are tokenized and appended without touching existing postings.

**Tokenizer.** Hyphens, slashes, dots and digits are preserved, and each raw token is emitted
along with useful variants — separator-split parts, the separator-free join, alphabetic /
numeric splits, and camelCase splits. So `CSI-RS` indexes as `csi-rs`, `csi`, `rs` and
`csirs`; `SIB1` as `sib1`, `sib` and `1`; `drx-InactivityTimer` as the full form plus
`inactivity` and `timer`. A stop list removes function words *and interrogatives* — "how" and
"when" are rare in spec prose, so without one a single incidental occurrence earns a high IDF
and hijacks the ranking.

**Chunking** never crosses a clause boundary. Clauses over ~190 words become overlapping
sub-chunks (45-word overlap) that all keep the parent clause reference, so a citation always
resolves to a real clause and a sentence near a split stays retrievable.

**Query expansion** runs before BM25, matching n-grams (up to trigrams, longest first)
against a curated map and appending the mapped terms. The original wording always comes
first, so exact terminology still dominates the score and expansion only adds recall.

### Reranking

`--rerank` sends the BM25 shortlist to Claude in one structured call, which scores each
candidate 0–10 for relevance and returns the reordering. It is opt-in because BM25 alone is
adequate for terminology-heavy queries, and because retrieval should stay usable with no API
key. Reranking earns its cost on intent-shaped queries ("when does the UE *trigger* a
measurement report") where lexical overlap ranks a merely on-topic clause first.

---

## Evaluation

`python -m specassist eval` runs the bundled question set (`specassist/eval/questions.json`)
against the index and reports retrieval quality. It uses BM25 only: no model calls, no API
key, fully reproducible.

Measured on the shipped synthetic corpus — 53 clauses, 106 chunks, 2,325 index terms —
against 23 questions with hand-labelled gold clause references:

| Metric        | Value |
| ------------- | ----- |
| Questions     | 23    |
| Hit rate @1   | 0.913 |
| Hit rate @5   | 1.000 |
| Hit rate @8   | 1.000 |
| MRR           | 0.957 |

Two questions place the gold clause at rank 2 rather than 1 (transport block size
determination, and aperiodic CSI reporting); both lose the top slot to a neighbouring clause
of the same specification. Nothing is missed by rank 5.

**Read these numbers honestly.** They measure the retriever, not the product, and the setting
is favourable in three ways: the corpus is small (53 clauses, so there are few near-duplicate
distractors), it is single-release (no cross-release ambiguity), and the questions were
written by the same author as the corpus, which is the standard optimistic bias of a
self-made evaluation set. Expect a materially harder ranking problem on a full specification
set, where dozens of clauses share the same vocabulary. The value of the number here is as a
regression baseline: change the tokenizer, the expansion map or the chunker, re-run `eval`,
and see immediately whether retrieval got better or worse.

---

## Corpus & copyright

**3GPP specification text is copyrighted. This repository does not contain, redistribute, or
reproduce any of it.**

What ships in `corpus/synthetic/` is 53 **original, hand-authored, spec-style clause
documents** written for this demonstration. They imitate the structure and register of 3GPP
prose — clause numbering, "shall" language, IE tables, numbered procedure steps — and are
technically accurate to the author's knowledge, but they are paraphrase-style original text,
not extracts. Every file is labelled as such in its frontmatter:

```yaml
---
spec: 38.331
title: NR; Radio Resource Control (RRC) protocol specification
release: Rel-17
clause: 5.3.5.5.2
clause_title: Reconfiguration with sync
synthetic: true
notice: Original spec-style text authored for this demo. Not 3GPP text.
---
```

They should not be cited as, or relied upon as, the actual standard. They exist so that the
retrieval and grounding machinery can be demonstrated and evaluated end to end without
redistributing anything.

Coverage of the synthetic slice:

| Specification | Clauses | Topics                                                                 |
| ------------- | ------- | ---------------------------------------------------------------------- |
| TS 38.331     | 13      | RRC establishment, reconfiguration, re-establishment, resume, measurement config, event A3, SIB1, conditional handover |
| TS 38.321     | 12      | Random access (initialization → contention resolution), DRX, HARQ, BSR, SR, PHR, time alignment |
| TS 38.213     | 7       | PDCCH monitoring, CORESET#0, PUSCH/PUCCH/PRACH power control, HARQ-ACK and SR reporting |
| TS 38.214     | 7       | PDSCH/PUSCH time and frequency allocation, MCS, TBS, CSI reporting     |
| TS 38.401     | 5       | CU/DU split, CU-CP/CU-UP separation, F1 setup, initial access, Xn handover |
| TS 38.300     | 9       | Architecture, protocol stacks, RRC states, mobility, RLF, BWP, system information, QoS |

### Using your own specification files

Download the specifications you are entitled to use from the
[3GPP portal](https://www.3gpp.org/ftp/Specs/archive) — the `.docx`/`.zip` archives per
series — and convert them to `.txt`, `.md` or `.pdf`. Then:

```bash
python -m specassist ingest --path ~/Documents/3gpp-specs
python -m specassist build
```

`ingest` copies supported files into `corpus/user/` and reports the clauses it parsed. The
parser splits on 3GPP clause numbering (`5.3.5.3<TAB>RRC reconfiguration`), infers the
specification number from the filename (`38331-h40.txt` → `38.331`), and honours frontmatter
overrides when present. `build` then adds only the new clauses to the existing index.

**`corpus/user/` is in `.gitignore`.** Your specification files stay on your machine and are
never committed by this repository — that separation is the whole reason ingested text lives
in a different directory from the synthetic corpus.

PDF support requires the optional `pypdf` package (`pip install pypdf`); the import is lazy,
so everything else works without it, and the error message tells you what to install.

---

## Quickstart

```bash
git clone https://github.com/JafarBanar/spec-assistant-3gpp
cd spec-assistant-3gpp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Build the index from the synthetic corpus (offline, no API key)
python -m specassist build

# Retrieval only — no model call
python -m specassist search "RA-RNTI formula preamble occasion"
python -m specassist search "conditional handover execution condition" --show-text

# Why did that clause score what it scored?
python -m specassist why "conditional handover execution condition" \
    --chunk-id "38.331:5.3.5.13#0"

# Retrieval quality on the bundled question set
python -m specassist eval

# Ask a question (needs ANTHROPIC_API_KEY)
cp .env.example .env       # then set the key, or export it
export ANTHROPIC_API_KEY=sk-ant-...
python -m specassist ask "What triggers RRC connection re-establishment?"
python -m specassist ask "How is the transport block size determined?" --rerank --show-context
python -m specassist ask "How does DRX Active Time work?" --json
```

Only `ask` needs credentials. `build`, `ingest`, `search`, `why` and `eval` run entirely
offline.

---

## Project structure

```
spec-assistant-3gpp/
├── specassist/
│   ├── __init__.py          # MODEL constant + lazily constructed Anthropic client
│   ├── __main__.py          # python -m specassist
│   ├── models.py            # Clause, Chunk, RetrievedChunk, Citation, SpecAnswer, ValidationReport
│   ├── corpus.py            # frontmatter + clause-aware parsing, lazy PDF, clause-safe chunking
│   ├── index.py             # from-scratch BM25, 3GPP tokenizer, JSON persistence, explain()
│   ├── expand.py            # 3GPP abbreviation / synonym map and query expansion
│   ├── rerank.py            # optional one-call Claude reranker
│   ├── answer.py            # context assembly, system prompt, validate_citations()
│   ├── cli.py               # build / ingest / search / why / ask / eval
│   └── eval/questions.json  # 23 questions with gold clause refs
├── tests/
│   └── test_answer_validation.py  # the citation check, offline, no API key
├── corpus/
│   ├── synthetic/           # 53 original spec-style clause files (shipped)
│   └── user/                # your own ingested specs (git-ignored, never committed)
├── requirements.txt         # anthropic, pydantic, numpy, groundcite
├── pytest.ini
├── .env.example
├── LICENSE
└── README.md
```

---

## Limitations & next steps

- **The synthetic corpus is not the spec set.** 53 clauses across 6 specifications is a
  demonstration slice. Real usage means ingesting the actual documents, where the ranking
  problem is substantially harder and the evaluation numbers above will not hold.
- **No cross-release diffing.** Clauses carry a `release` field, but nothing reasons over it.
  "What changed in the random access procedure between Rel-15 and Rel-17" is exactly the
  question an engineer wants answered, and it needs clause alignment across versions plus a
  diff-aware answering path.
- **No figure or table extraction from PDFs.** Text extraction only, so message sequence
  charts, state diagrams and many of the parameter tables are lost. A large share of the
  information density in the 38-series lives in exactly those artefacts.
- **Cross-reference following is not implemented.** Specs are a graph: §5.3.5.3 sends you to
  §5.3.5.5.2 which sends you to §5.3.10. Retrieval currently treats clauses as independent
  documents; expanding retrieval along explicit clause references would recover multi-hop
  answers.
- **The citation validator checks provenance, not entailment.** It proves a cited clause was
  retrieved and that each sentence carries a citation. It does not prove the sentence is
  supported by that clause. An NLI-style entailment check per sentence is the obvious next
  layer, and the `quote_span` field already exists to anchor it.
- **The evaluation set measures retrieval only.** There is no answer-quality evaluation —
  scoring citation precision against human-labelled answers would need an annotated set that
  does not exist yet.
- **Single-corpus assumptions.** Chunking parameters, the stop list and the expansion map are
  tuned for the 38-series. Core-network specs (23-/24-series) would want their own expansion
  map.

---

## License

MIT — see [LICENSE](LICENSE).

The MIT license covers the code and the original synthetic corpus in this repository. It does
not, and cannot, extend to any 3GPP specification text you ingest into `corpus/user/`; that
material remains subject to 3GPP's own terms.
