from typing import Optional
from fastapi import FastAPI, Query
from qa import retrieve_passages, answer_question_openai
import os
from pathlib import Path

app = FastAPI(title="Contract QA Tool", version="0.1.0")


@app.get("/ask")
def ask(
    question: str = Query(..., min_length=1, description="Natural language question"),
    k: int = Query(12, ge=1, le=50, description="How many passages to retrieve before filtering"),
    document: Optional[str] = Query(None, description="Optional PDF filename to restrict search (source_file)"),
):
    passages = retrieve_passages(question, k=k, document=document)
    result = answer_question_openai(question, passages)
    return result

@app.get("/documents")
def documents():
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    pdfs = sorted([p.name for p in data_dir.glob("*.pdf")])
    return {"documents": pdfs}


@app.get("/health")
def health():
    return {"status": "ok"}