# AI Information Retriever: Architecture

A local, citation-first question-answering agent over your own material (PDF, Word,
PowerPoint, web pages, text) using Ollama. The design goal is **traceability over
fluency**: every statement shown to the user must be traceable to a source, page/slide
and section, and anything that cannot be traced is withheld.

Architecturally it is a **Retrieval-Augmented Generation (RAG)** system (§2.1) with two
guards added around the standard RAG loop: an **evidence gate** before generation and a
**verifier** after it. Each building block is described in §3.1.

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

### 2.1 RAG pipeline

RAG means the model answers from passages **retrieved from your documents at question
time**, not from what it memorised in training. The model is never retrained: "teaching"
it a new document means indexing that document so it can be retrieved.

```mermaid
flowchart LR
    subgraph OFF["Indexing (offline, once per document)"]
        direction TB
        L[Loaders] --> C[Chunker] --> E[Embed<br/>nomic-embed-text] --> I[(Index)]
    end
    subgraph ON["Answering (online, every question)"]
        direction TB
        Q[Question] --> R["<b>R</b>etrieve<br/>hybrid search, top 5"]
        R --> GATE{Evidence gate}
        GATE -- weak --> NF[Not found]
        GATE -- ok --> A["<b>A</b>ugment<br/>prompt = rules + tagged excerpts S1..S5"]
        A --> G["<b>G</b>enerate<br/>llama3.2:3b, JSON with citations"]
        G --> V[Verify claims<br/>against cited excerpts]
        V --> OUT[Answer + sources]
    end
    I --> R
```

| RAG stage | What happens here | Blocks (§3.1) | Added beyond basic RAG |
|-----------|-------------------|---------------|------------------------|
| Indexing | Documents are split into location-tagged chunks, embedded and stored | Loaders, Chunker, Ollama client, Index store | Page/section captured per chunk; chunks never cross pages or sections |
| **R**etrieve | The question is embedded and matched against the index by meaning and by exact words | Retriever | Hybrid (semantic + BM25) with rank fusion; **focused** or **broad** (per-document) mode, §4.2; documents named in the question restrict the search; follow-up questions borrow the previous question |
| (gate) | Stop if nothing relevant was found | Evidence gate | Not part of basic RAG: removes the "answer anyway" failure |
| **A**ugment | Retrieved excerpts are tagged `[S1]…[Sn]` with their location and inserted into the prompt with grounding rules | Prompt builder | Location label inside the prompt; strict no-outside-knowledge rules; in broad mode excerpts are grouped by document with rules to cover each document |
| **G**enerate | The LLM writes the answer from the excerpts only | Generator, Ollama server | JSON schema forces a citation list on every sentence |
| (verify) | Each sentence is checked against the text it cites | Verifier | Not part of basic RAG: removes or re-attributes unsupported sentences |
| Present | Answer and numbered sources with quotes | Renderer, Interfaces | Best-matching quote per source for quick checking |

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

### 3.1 Building blocks

| Block | RAG stage | Code | Function | Input → Output |
|-------|-----------|------|----------|----------------|
| **Interfaces** (CLI, web UI) | Present | `cli.py`, `web.py`, `static/index.html` | Take your question and commands (`ingest`, `ask`, `chat`, `serve`, `doctor`) and show the answer with its sources. The web UI can be opened from a tablet on the same Wi-Fi. | Typed question → displayed answer |
| **Agent orchestrator** | All | `agent.py` | Runs the pipeline in order: ingest → retrieve → gate → generate → verify → collect sources. Decides focused vs broad mode and spots documents named in the question ("UL 4600", "AMLAS"). Skips unchanged files, expands short follow-up questions with the previous question, refuses to mix embedding models, records timings. | Question → `Answer` object |
| **Configuration** | All | `config.py`, `air.toml` | Holds models, chunk size, top-k and thresholds; overridable by `air.toml` or `AIR_*` environment variables. | File / env → settings |
| **Loaders** | Indexing | `loaders/` (`pdf`, `docx_loader`, `pptx_loader`, `web`, `text`) | Read each format and attach a location to every piece of text: page or slide, and section path. PDFs: bookmarks, clause numbers or styled headings; strips running headers and draft line numbers. | File / URL → `Block[]` (text, page, section) |
| **Chunker** | Indexing | `chunking.py` | Merges and splits blocks into ~900-character chunks with overlap, on sentence boundaries, never across a page or section. | `Block[]` → `Chunk[]` with one `Location` each |
| **Ollama client** | Indexing, Retrieve, Generate | `ollama_client.py` | Talks to the local Ollama server: embeddings (`/api/embed`, with nomic task prefixes) and chat (`/api/chat` with JSON-schema output). Gives clear errors if Ollama is not running or a model is missing. | Text → vectors; messages → JSON |
| **Index store** | Indexing, Retrieve | `store.py` | Keeps sources, chunks, locations and vectors in one SQLite file; serves cosine-similarity and BM25 keyword search from memory. Gives each document a short citation name ("ISO PAS 8800", "UL 4600"), overridable with `air rename`. | Chunks + vectors → `data/index.sqlite`; query → ranked chunk ids |
| **Retriever** | Retrieve | `retriever.py` | Runs semantic and keyword search (top 20 each) and fuses them with Reciprocal Rank Fusion. Focused mode keeps the top 5 overall; broad mode keeps the top 2 from each relevant document (up to 8) and reports documents with nothing relevant. Can be restricted to named documents. | Question → `RetrievedChunk[]` with scores |
| **Evidence gate** | Before Augment | `retriever.py` (`has_evidence`) | Answers "not found" without calling the LLM when no excerpt is close enough by meaning or by keywords. | Retrieved chunks → go / stop |
| **Prompt builder** | Augment | `generator.py` (`build_context`, `SYSTEM_PROMPT`, `BROAD_RULES`) | Tags each excerpt `[S1]…[Sn]` with its location label and wraps them in the grounding rules. In broad mode, groups excerpts under a heading per document and adds rules: cover each document by name, then compare only where excerpts from each document support it. | Chunks + question → prompt |
| **Overview builder** | Augment + Generate (overview mode) | `overview.py` | Builds each document's outline (main clauses, page ranges, sub-clause titles, first words of untitled clauses), asks the model for shared themes citing outline entries, checks each citation, and attaches the best passage per theme and document. | Question + documents → themes × documents with clauses, pages and passages |
| **Generator** | Generate | `generator.py` (`generate`) | Calls the chat model with a JSON schema so every sentence comes back with the excerpt tags it used; parses tags the model put inline. | Prompt → `Claim[]` (sentence + citations) |
| **Verifier** | After Generate | `verifier.py` | Checks each sentence against the text it cites (plus that excerpt's document name and section): valid tag, every number present, enough content words present. Corrects a wrong citation (to one excerpt, or a pair for comparisons) or removes the sentence; optional second LLM check (`--strict`). | `Claim[]` → kept and removed claims |
| **Renderer** | Present | `render.py` | Numbers the cited sources `[1]`, `[2]`…, picks the best-matching quote from each excerpt, lists removed statements, and formats text (CLI) or JSON (web UI). In broad mode, groups sentences under the document they cite ("UL 4600: …", then "Across documents") and lists relevant passages from documents the answer did not use. | `Answer` → text / JSON |
| **Ollama server** (external) | Indexing, Retrieve, Generate | Ollama app on the laptop | Runs `nomic-embed-text` for embeddings and `llama3.2:3b` for answers, locally. | HTTP requests → vectors / text |

### 3.2 Technology choices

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
Reciprocal Rank Fusion. Keyword search catches exact identifiers (clause numbers,
requirement IDs, part numbers) that embeddings blur.

Two modes, chosen per question (`broad_mode = "auto"`), or forced with `--broad` /
`--focused`, `/broad` in chat, or the selector in the web UI:

| Mode | Used when | What is retrieved | Prompt |
|------|-----------|-------------------|--------|
| Focused | A specific question ("what does clause 8.5.2 require?") | Top 5 excerpts overall | ~1,500 tokens, up to 6 sentences |
| Broad | The question spans documents: words such as *standards, documents, compare, across, differ, both*, or two or more documents named | Up to 2 relevant excerpts **from each document**, taken best-document-first, up to 8 | ~3,000 tokens grouped by document, up to 10 sentences, context 6,144 |
| Overview | The question is about the documents as a whole: *common themes, in common, overview, similarities, key topics, big picture* | Each document's **outline** (main clauses / stages, page ranges, sub-clause titles) built from the index; then one passage per theme and document | ~1,600–2,500 tokens of outlines; the model names shared themes and cites outline entries |

Why broad mode exists: with one global top 5, a cross-standard question is answered from
whichever document is largest or repeats the question's wording most. Measured on the
five-document index (PAS 8800, TR 5469, TS 22440, UL 4600, AMLAS), keyword search put
all top-5 excerpts for "monitoring after deployment" in PAS 8800 and all of them for
"safety case" in AMLAS; UL 4600's post-deployment clause did not reach the top 20.

**Overview mode (themes).** Themes live in a document's structure, not in a few paragraphs,
so retrieval-based modes cannot answer "what are the common themes across X, Y and Z".
Overview mode builds an outline of each document from the clause paths already in the
index (no re-ingest), asks the model for themes shared by at least two documents, each
citing outline entries, and checks every citation: the entry must exist and a distinctive
word of the theme must appear in its titles or in at least two of its passages. For each
theme and document it then picks the best passage inside the cited clause, so every line
has a page, section and quote. If no theme survives the checks, the question is answered
in broad mode instead (and the answer says so).

**Named documents.** If the question names a document (by a number such as 8800, 4600,
5469 or 22440, or an acronym such as AMLAS), only that document is searched; two or more
named documents trigger broad mode over just those documents. A one-digit slip is
tolerated ("TS22400" is taken to mean TS 22440-1, and the answer states the assumption),
and a referenced standard that is not indexed ("ISO 26262") is reported as not searched.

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
| Cross-document question answered from one document | Broad mode: per-document retrieval, grouped prompt, "no relevant passages in …" note |
| Correct sentence removed because it names its standard ("PAS 8800 requires …") | Verifier evidence includes the document name and section; generic comparison words ignored |
| Answer does not say which standard says what | Short document names in the prompt and citations; broad answers grouped by document |
| Model skips a document it was given | "Also relevant, not used in this answer" list with location and quote |
| Tags like "(S2)", empty "( )" or the standard's own reference numbers ([7]) in the answer | Removed from the model output; reference numbers stripped from excerpts before prompting |
| Unverified claim attached to a "not covered" note ("…do not say X, but they do require Y") | Notes containing a contrast word are verified like any other sentence |
| Sentence names one standard but cites another as well, or cites the wrong one | Attribution check: a sentence opening with a document's name must be supported by that document's excerpts; extra citations are trimmed, unsupported ones removed |
| The same point stated twice | Near-duplicate sentences are merged (citations combined) |
| Scope, Introduction, abbreviations or cover pages chosen as a document's "best" passage | Front matter is down-weighted in retrieval and left out of the "also relevant" list |
| "Common themes" question answered "not found" (needs whole-document view) | Overview mode from document outlines |
| Typo in a document number in the question ("TS22400") silently drops that document | One-digit tolerance with the assumption stated; unindexed standards reported |
| Model declines a cross-document question despite relevant excerpts | One retry with a simpler one-sentence-per-document prompt; if still nothing, the best passage of each document is shown instead of an empty answer |
| Clause numbered only ("8.5.1") on an early page treated as front matter | Clause-number pattern accepts a bare number; values such as "0.01" are not clause numbers |
| Paraphrase that overstates the clause passes the word-overlap check | Known limit of the lexical verifier; use `--strict` (LLM entailment check) for high-stakes answers |

## 6. Limits and possible extensions

* The lexical verifier is conservative: a correct but heavily paraphrased sentence can be
  removed. Raise recall with `min_support` (lower) or use `--strict` with a lower threshold.
* Images, charts and diagrams inside documents are not read (text only).

### 6.1 Ways to strengthen the RAG

Ordered by expected benefit for standards documents on a CPU-only laptop.

| Upgrade | What it improves | Block it changes | Cost on CPU |
|---------|------------------|------------------|-------------|
| Evaluation set: 20–30 questions with the expected clause/page | Lets every other change be measured (retrieval hit-rate, citation precision) instead of judged by feel | New `eval/` script using the Agent | None at run time |
| Re-ranker: score the top 20 against the question before keeping 5 | Better top-5 for long, similar-sounding clauses | Retriever | Medium (one small model call per candidate, or the LLM in batch) |
| Neighbour expansion: add the chunk before/after a hit | Requirements split across chunks arrive whole | Retriever / Prompt builder | Low (bigger prompt) |
| Collections and filters (e.g. only ISO PAS 8800) | Partly done: naming a document in the question restricts the search. Still to add: saved collections (e.g. "automotive") | Index store, Retriever, Interfaces | Low |
| Map-reduce for very broad questions | Summarise each document separately, then combine, so more than 2 excerpts per document can be used | Agent orchestrator, Generator | High (one LLM call per document) |
| Query rewriting / multi-query | Finds clauses that use different words from the question | Agent orchestrator | Medium (one extra LLM call) |
| Clause-number lookup ("what does 8.5.2 say?") | Exact clause retrieval without relying on similarity | Retriever (section index) | Low |
| OCR for scanned pages | Makes image-only pages citable | Loaders | High at ingest only |
| Streaming answer | Text appears as it is generated (feels faster) | Generator, Interfaces | None |
