# AI Information Retriever

Ask questions about your own PDFs, Word documents, PowerPoint decks and web pages, and get
answers that come **only** from that material, with the **source, page (or slide) and
section** for every statement. Runs entirely on your laptop with [Ollama](https://ollama.com).

📐 **Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): requirements, logical, system and
functional architecture (with diagrams), and failure modes and mitigations.

```
You> What clamping force does the parking brake apply?

Answer
------
The clamping force applied is 18 kN at each rear wheel. [1]

Sources
-------
[1] brake_manual.pdf, p. 2, § 2 Operation > 2.1 Engagement
    "The clamping force applied is 18 kN at each rear wheel."

(1 statement(s) removed because they could not be verified against the sources)
```

## How it stays honest

* **Location-tagged chunks**: page/slide and section are captured when the file is read and travel with the text.
* **Evidence gate**: if nothing relevant is found, it says so without asking the model.
* **Structured citations**: the model must return JSON where every sentence lists the excerpt(s) it used.
* **Verification**: each sentence is checked against the text it cites (numbers must match exactly). Wrong citations are corrected; unverifiable sentences are removed and reported.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the logical, system and functional architecture.

## Setup (Windows)

1. Install Python 3.11+ and make sure Ollama is running.
2. Pull the models:
   ```powershell
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
3. Install:
   ```powershell
   git clone https://github.com/aag92000/AI-Information-Retriever.git
   cd AI-Information-Retriever
   .\scripts\setup_windows.ps1        # creates .venv and installs
   .\.venv\Scripts\Activate.ps1
   air doctor                          # checks Ollama + models
   ```

## Use

```powershell
air ingest "C:\Docs\Standards" "C:\Docs\project_plan.docx" https://example.com/page
air sources                 # what is indexed
air chat                    # interactive Q&A
air ask "What is the unit test coverage target?" --show-removed
air serve                   # web UI at http://localhost:8765
air serve --host 0.0.0.0    # also reachable from a tablet on your Wi-Fi
air remove project_plan.docx
air rename <id> "UL 4600"   # name shown in citations (standards get one automatically)
```

**Questions across several documents** ("How do the standards treat data quality?",
"Compare PAS 8800 and UL 4600 on monitoring") are detected automatically and answered in
*broad* mode: the best passages are taken from **each** document and the answer covers
each one by name. Force it with `air ask "..." --broad` (or `--focused`), `/broad` in
`air chat`, or the selector in the web UI. Naming one document ("What does UL 4600
require ...") searches only that document. Broad answers take longer on CPU (larger prompt).

**Questions about the documents as a whole** ("What are the common themes across UL 4600,
TS 22440 and PAS 8800?") use *overview* mode: themes are found from each document's clause
structure and every line cites the clause, pages and a representative passage. Force it with
`--overview`, or cycle modes with `/mode` in `air chat`. A slip in a document number
("TS22400") is tolerated and the assumption is stated.

To compare both modes on your own questions: `python scripts/compare_modes.py [questions.txt]`.

Re-running `air ingest` on a folder only re-indexes files that changed.

## Configuration

Copy `air.toml.example` to `air.toml` and edit, or set environment variables such as
`AIR_CHAT_MODEL=qwen2.5:3b`. Useful knobs:

| Setting | Default | Effect |
|---------|---------|--------|
| `chat_model` | `llama3.2:3b` | Larger models (e.g. `llama3.1:8b`) paraphrase better but are slower on CPU |
| `top_k` | 5 | Excerpts given to the model per question |
| `min_dense_score` | 0.45 | Evidence-gate threshold; lower it if relevant questions get "not found" |
| `min_support` | 0.5 | How much of a sentence must be found in its cited text; lower = more permissive |
| `llm_verify` | false | Extra LLM check per sentence (`--strict`) |
| `broad_mode` | auto | `auto` detects cross-document questions; `always` / `never` |
| `broad_per_source`, `broad_max_excerpts` | 2, 8 | Excerpts per document and in total for broad questions; lower `broad_max_excerpts` for speed |

## Citation formats

| Source | Citation |
|--------|----------|
| PDF | `file.pdf, p. 12, § 4 Design > 4.2 Interfaces` (sections from bookmarks or headings) |
| Word | `file.docx, p. 3, § Verification` (pages from Word's saved layout; section only if unavailable) |
| PowerPoint | `deck.pptx, slide 7, § Slide title` (speaker notes labelled) |
| Web | `site/path, § Heading (#anchor)` + URL |
| Text/Markdown | `notes.md, § Heading (lines 10-14)` |

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests use a fake Ollama client and generated sample PDF/DOCX/PPTX/HTML files, so they run without Ollama.

## Limitations

* Scanned PDFs need OCR first (e.g. `ocrmypdf in.pdf out.pdf`).
* Text inside images and charts is not read.
* The verifier is deliberately strict; a correct but heavily reworded sentence may be removed (use `--show-removed` to see these).
