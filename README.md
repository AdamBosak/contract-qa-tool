# Contract QA Tool (RAG over PDF contracts)

Small tool that indexes a folder of PDF contracts and lets you ask questions in natural language.
Answers are generated **only from retrieved document passages** and include **citations** (PDF filename + page).
Supports both:
- CLI interactive mode
- REST API (`/ask?question=...`)

## Features
- Indexes all PDFs in `data/` into a persistent vector DB (`index/`)
- Semantic search with multilingual embeddings (E5) over document chunks
- RAG answering via OpenAI API with citations in format: `[filename, str. N]`
- Optional document filter (search within one PDF only)
- JSONL logging of all questions + answers (`logs/qa_log.jsonl`)
- Simple evaluation runner with a generic test set

---

## Project structure

- `build_index.py`  
  Loads PDFs from `data/`, extracts text page-by-page, chunks it, embeds chunks, and stores them in Chroma (`index/`).

- `qa.py`  
  Core logic:
  - retrieves top relevant passages from Chroma (optionally filtered by `document`)
  - calls OpenAI to generate a grounded answer using only retrieved sources
  - logs every Q/A to `logs/qa_log.jsonl`

- `cli.py`  
  Interactive console app that asks questions and prints answer + sources.

- `app.py`  
  FastAPI service:
  - `GET /ask`
  - `GET /documents`
  - `GET /health`

- `eval/questions_generic.json`  
  Generic evaluation set (works on any mix of contracts; checks citations + topical relevance).

- `eval/questions_doc_specific.json`  
  Document-specific evaluation set (each question includes a document filename; checks the answer is grounded in that PDF and matches expected patterns).

- `run_eval.py`  
  Runs a question set and writes `eval/results*.json`.

Generated folders (not committed):
- `index/` (Chroma vector index)
- `logs/` (question/answer logs)

---

## Requirements
- Python 3.10+ recommended
- OpenAI API key (for answer generation)
- PDFs placed in `data/`

---

## Setup

### 1) Create venv + install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```
### 2) Set OpenAI API key (do NOT commit it)

PowerShell (temporary for current terminal):

```powershell
$env:OPENAI_API_KEY="YOUR_KEY"
```

(Optional) Set model (otherwise defaults to `gpt-5`):

```powershell
$env:OPENAI_MODEL="gpt-5"
```

---

## Prepare data

Put PDFs into:

data/
contract1.pdf
contract2.pdf
...
contract10.pdf

---

## Build / rebuild the index

This scans `data/` and creates/overwrites the vector index in `index/`.

```bash
python build_index.py --reset
```

---

## Run CLI

```bash
python cli.py
```

Example questions:

* `Jaká je splatnost faktury?`
* `Jaká je cena včetně DPH?`
* `Jaký je předmět smlouvy?`
* `Je uvedena smluvní pokuta?`

Output format:

* **ANSWER** (Czech, grounded, with citations)
* **SOURCES USED** (file + page + chunk)

Logs are appended to:

* `logs/qa_log.jsonl`

---

## Run API (FastAPI)

Start server:

```bash
uvicorn app:app --reload
```

Open Swagger UI:

* `http://127.0.0.1:8000/docs`

### Endpoints

#### `GET /documents`

Lists PDFs found in `data/`.

#### `GET /ask`

Query parameters:

* `question` (required): natural language question
* `k` (optional, default 12): how many chunks to retrieve
* `document` (optional): restrict search to a single PDF filename

Examples:

Search across all documents (example URL-encoded):
`/ask?question=Jak%C3%A1%20je%20splatnost%20faktury%3F`

Restrict to one PDF:
`/ask?question=Jak%C3%A1%20je%20splatnost%20faktury%3F&document=some_contract.pdf`

Response JSON:

```json
{
  "answer": "... [file.pdf, str. 3]",
  "sources": [
    {"file": "file.pdf", "page": 3, "chunk": 11}
  ]
}
```

#### `GET /health`

Simple health check.

---

## Logging

Every answered question is appended as one JSON object per line to:

* `logs/qa_log.jsonl`

Example record:

```json
{
  "ts": "2026-03-02T13:47:08.245124+00:00",
  "question": "Jaká je splatnost faktury?",
  "answer": "… [file.pdf, str. 3]",
  "sources": [{"file": "file.pdf", "page": 3, "chunk": 11}],
  "model": "gpt-5",
  "candidate_passages_n": 2,
  "used_sources_n": 2
}
```

---

## Evaluation / quality testing

Generic (sanity) suite — works with any 10 PDFs:

```bash
python run_eval.py --questions eval/questions_generic.json --out eval/results_generic.json
```

Document-specific (correctness) suite — requires the PDFs listed in the file to be present in `data/` and uses `document` filtering:

```bash
python run_eval.py --questions eval/questions_doc_specific.json --out eval/results_doc_specific.json
```

Notes:

* **Generic suite** validates that answers contain citations and are topically relevant. Some questions allow “not stated in documents”.
* **Document-specific suite** validates that the answer cites the expected PDF (`must_cite_files`) and contains expected keywords/numbers (`must_match_any`).

---

