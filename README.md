# ReAct-ExtrAct

Structured data extraction from full-text PDF papers for systematic reviews, powered by a ReAct agent with section-aware retrieval, per-passage PDF highlighting, and human-in-the-loop review and export.

PDFs are parsed locally with [Docling](https://github.com/docling-project/docling) (cached automatically by file hash so each PDF is parsed once). Extraction runs through either **OpenRouter** (cloud models) or a local **Ollama** server (nothing leaves your machine).

## Quickstart

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/):

```sh
bash setup.sh --with-docling
.venv/bin/streamlit run ui.py
```

Open **http://localhost:8501** in your browser.

> If you only want to install the base dependencies without Docling, run `bash setup.sh` (note: Docling is required to parse uploaded PDFs).

## Workflow

1. **Upload PDFs.** Create a project and upload the full-text PDF papers you want to extract from. Parsed documents are cached locally by file hash so re-running with updated questions does not re-parse PDFs.
2. **Define extraction fields.** Add the questions to extract (with an optional codebook of allowed codes and definitions for structured fields).
3. **Run extraction.** Choose **OpenRouter** (default: `qwen/qwen3.5-9b` + `qwen/qwen3-embedding-4b`) or **Ollama** (local or remote server, e.g. `http://localhost:11434`).
   - For OpenRouter, paste your API key in the sidebar, click **Connect with OpenRouter**, or export `OPENROUTER_API_KEY` before starting the app. The key stays in your session and is never written to disk.
   - For Ollama, no API key is needed; with a local server (`localhost`), no paper text leaves your computer.
4. **Review in the Results dashboard & Inspector.** Inspect every extracted answer side by side with the PDF page and highlighted supporting passages, then **Accept**, **Edit**, or **Reject** (all decisions are stored append-only with reviewer initials and timestamps).
5. **Export.** Download an Excel workbook (`results.xlsx` with Results, Decisions, and Details sheets) or individual CSV files (`results.csv`, `decisions.csv`, `details.csv`). Only answers confirmed by a reviewer populate `final_value`.

## Running from the command line

You can also run the extraction pipeline directly without the UI:

```sh
export OPENROUTER_API_KEY="sk-or-..."
INPUT_PATH=./input OUTPUT_PATH=./output .venv/bin/python backend/main_react_extract.py
```

Set `QUERIES_PATH` to a JSON file containing `[{"topic": "...", "possible_options": "None"}]` to override the default example queries in `config/queries.py`. See `config/config.py` for all environment variables (including `API=ollama`, `EMBEDDING_API=ollama`, `OLLAMA_BASE_URL`, `CONCURRENCY`, and `GLOBAL_MAX_WORKERS`).

## Project layout

| Path | Description |
|---|---|
| `ui.py`, `ui/` | Streamlit interface: `app.py`, `setup.py`, `progress.py`, `results.py`, `inspector.py`, `decide.py`, `evidence.py`, `pdf_view.py`, `export.py`, `auth.py`, `runner.py`, `store.py` |
| `backend/` | ReAct-ExtrAct pipeline (`main_react_extract.py` and shared helpers in `common.py`) |
| `utils/` | Docling indexing (`docling_index.py`), OpenRouter/Ollama model clients (`models.py`), ReAct search & answer utilities (`react_agent_utils.py`), section classification, token and trace writers |
| `config/` | Runtime configuration (`config.py`) and default CLI example queries (`queries.py`) |

Projects, runs, uploaded PDFs, cached parses, and reviewer decisions are stored in `.runs/` (git-ignored; override with `UI_STATE_DIR`).
