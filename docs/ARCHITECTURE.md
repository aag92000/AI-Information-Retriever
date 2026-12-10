# AI Information Retriever: Architecture

A local, citation-first question-answering agent over your own material (PDF, Word,
PowerPoint, web pages, text) using Ollama. The design goal is **traceability over
fluency**: every statement shown to the user must be traceable to a source, page/slide
and section, and anything that cannot be traced is withheld.

## 1. Requirements

| ID | Requirement | How it is met |
|----|-------------|---------------|
| R1 | Answer only from the user's material, no outside knowledge | Grounding prompt + verifier + evidence gate (§4.3–4.5) |
| R2 | Cite source, page/slide and section for every statement | Location metadata on every chunk; per-sentence citations enforced by JSON schema |
| R3 | Say "not found" instead of guessing | Evidence gate before the LLM; `answerable=false` path; unverified sentences dropped |
| R4 | Ingest PDF, DOCX, PPTX, web pages, text | Format-specific loaders producing a common `Block` model |
| R5 | Run fully locally on the user's laptop via Ollama | Ollama for embeddings + generation; SQLite/NumPy index; no cloud calls |
| R6 | Usable on a CPU-only laptop (i5, 12 GB RAM, no GPU) | 3B chat model, small embedding model, short prompts (top-5 excerpts), no vector-DB server |
| R7 | Interactive: take a question, show the answer with sources | CLI chat + local web UI (also usable from a tablet on the same Wi-Fi) |

## 2. Logical architecture

What the system does, independent of technology.

```mermaid
flowchart LR
    subgraph Ingestion
        A[Source material<br/>PDF · DOCX · PPTX · Web · Text] --> B[Extract text<br/>+ page/slide + section]
        B --> C[Chunk within<br/>page & section boundaries]
        C --> D[Embed chunks]
        D --> E[(Knowledge index<br/>text · location · vector · keywords)]
    end
    subgraph Answering
        Q[User question] --> R[Hybrid retrieval<br/>semantic + keyword]
        E --> R
        R --> G{Evidence<br/>gate}
        G -- no relevant evidence --> NF[Not found in your documents]
        G -- evidence --> P[Grounded generation<br/>tagged excerpts → JSON claims + citations]
        P --> V[Verification<br/>claim vs cited text]
        V --> O[Answer + numbered sources<br/>file · page · section · quote]
        V -. unverifiable claims .-> X[Removed & reported]
    end
```

**Key principle:** the location (source, page, section) is attached at extraction time
and travels with the text through every stage. The model never has to "remember" where
something came from; it only has to say which tagged excerpt it used, and that claim is
then checked.

## 3. System architecture

How the components are deployed on the laptop.

```mermaid
flowchart TB
    subgraph Laptop["Windows laptop (CPU only)"]
        subgraph UI["Interfaces"]
            CLI["air chat / air ask<br/>(terminal)"]
            WEB["air serve<br/>web UI :8765"]
        end
        subgraph APP["air Python package"]
            AG[Agent orchestrator]
            LD[Loaders<br/>PyMuPDF · python-docx · python-pptx · BeautifulSoup]
            CH[Chunker]
            RT[Hybrid retriever<br/>NumPy cosine + BM25 + RRF]
            GN[Generator<br/>prompt + JSON schema]
            VF[Verifier]
            RN[Renderer]
        end
        DB[(data/index.sqlite<br/>sources · chunks · vectors)]
        OL["Ollama server :11434<br/>llama3.2:3b (chat)<br/>nomic-embed-text (embeddings)"]
        FILES[/Your folders: PDFs, Word, slides/]
    end
    TAB["Tablet / phone browser<br/>(optional, same Wi-Fi)"] -. http .-> WEB
    INTERNET((Web pages)) -. fetched on ingest .-> LD
    CLI --> AG
    WEB --> AG
    FILES --> LD
    AG --> LD --> CH --> AG
    AG --> RT --> DB
    AG --> GN
    AG --> VF
    AG --> RN
    AG -- /api/embed --> OL
    GN -- /api/chat (format=schema) --> OL
    AG --> DB
```

### Technology choices

| Concern | Choice | Why |
|---------|--------|-----|
| LLM runtime | Ollama (existing install) | Local, simple HTTP API, structured JSON output |
| Chat model | `llama3.2:3b` (default), swappable (`qwen2.5:3b`, `phi3.5`, `llama3.1:8b` if RAM allows) | Fits 12 GB RAM on CPU; temperature 0 |
| Embeddings | `nomic-embed-text` | Small, fast on CPU, good retrieval quality; task prefixes used |
| Vector + keyword index | SQLite + NumPy + `rank-bm25` | Single file, no server, transparent; enough for tens of thousands of chunks |
| PDF parsing | PyMuPDF | Exact page numbers, font metadata for headings, bookmarks (TOC) |
| Word | python-docx | Heading styles → sections; Word's saved page-break markers → page numbers |
| PowerPoint | python-pptx | Slide number + slide title; tables and speaker notes |
| Web | requests + BeautifulSoup | Headings (with `#anchors`) → sections |
| UI | argparse CLI + stdlib HTTP server | Zero extra dependencies |

## 4. Functional architecture

### 4.1 Ingestion

| Function | Input → Output | Details |
|----------|----------------|---------|
| F1 Load | file/URL → `Block[]` (text, page, section) | One loader per format. PDF sections from bookmarks, else bold/large/numbered headings. DOCX pages from `w:lastRenderedPageBreak`. PPTX page = slide number, section = slide title. |
| F2 Chunk | `Block[]` → `Chunk[]` | ~900 chars, 150 overlap, split on sentences, **never across a page or section**, so each chunk has exactly one location. |
| F3 Embed | `Chunk[]` → vectors | Section path is embedded with the text so headings are searchable. |
| F4 Index | chunks + vectors → SQLite | Upsert per source; SHA-1 fingerprint skips unchanged files. |

### 4.2 Retrieval (F5)
Semantic top-20 (cosine) and keyword top-20 (BM25 over section + text) are fused with
Reciprocal Rank Fusion; the top 5 go forward. Keyword search catches exact identifiers
(clause numbers, requirement IDs, part numbers) that embeddings blur.

### 4.3 Evidence gate (F6)
If no excerpt passes a minimum semantic similarity and none has a meaningful keyword
match, the agent answers "not found" **without calling the LLM**. This removes the most
common hallucination case: asking about something that is not in the material.

### 4.4 Grounded generation (F7)
The model receives only the tagged excerpts `[S1]…[S5]`, each headed by its location
label, plus strict rules (no outside knowledge; cite every sentence; copy numbers exactly;
say what is not covered). Ollama's structured-output mode constrains the reply to:

```json
{"answerable": true, "sentences": [{"text": "...", "sources": ["S2"]}]}
```

### 4.5 Verification (F8): the anti-hallucination guard
The model's citations are checked, not trusted:

1. A sentence must cite at least one excerpt that was actually provided.
2. Every number in the sentence must appear in the cited text.
3. Enough of its content words (default 50%) must appear in the cited text.
4. If it fails against its own citation but passes against another retrieved excerpt,
   the citation is **corrected**.
5. Otherwise it is **removed** and listed as unverifiable.
6. Optional `--strict`: a second LLM pass asks "is this statement supported by this
   evidence alone?" for each kept sentence (slower on CPU).

Statements about absence ("the documents do not specify X") are kept as un-cited notes.

### 4.6 Presentation (F9)
Kept sentences are shown with `[n]` markers. The sources list gives, for each `n`:
file name, page or slide, section path, and the best-matching quoted sentence from the
excerpt so you can check it at a glance. Web sources include the URL.

## 5. Failure modes and mitigations

| Failure mode | Mitigation |
|--------------|------------|
| Question not covered by the material | Evidence gate; `answerable=false`; "not found" message |
| Model adds facts from its training data | Grounding prompt; lexical + number checks; optional LLM entailment check |
| Model cites the wrong excerpt | Verifier re-attributes to the excerpt that actually supports it |
| Model omits citations | JSON schema requires `sources`; uncited sentences are dropped |
| Wrong numbers / units | Number-presence check per sentence |
| Scanned PDFs (no text layer) | Warning at ingest; OCR first (e.g. `ocrmypdf`) |
| Word files without page markers | Warning; section-only citations; export to PDF for page numbers |
| Stale index after a document changes | Fingerprint check re-indexes changed files on next `air ingest` |
| Embedding model changed | Agent refuses to mix vector spaces and asks for `--force` re-ingest |

## 6. Limits and possible extensions

* The lexical verifier is conservative: a correct but heavily paraphrased sentence can be
  removed. Raise recall with `min_support` (lower) or use `--strict` with a lower threshold.
* Images, charts and diagrams inside documents are not read (text only).
* Extensions: OCR pipeline; a cross-encoder re-ranker; per-folder collections; streaming
  answers; evaluation set with expected citations (precision/recall of citations).
