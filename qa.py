import os
import re
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Tuple

import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# ---- CACHES (loaded once per process) ----
_EMBED_MODEL = None
_COLLECTION = None


SYSTEM_PROMPT = """You are a contract QA assistant.
Answer ONLY using the provided SOURCES.
If the answer is not explicitly in the sources, say: "V poskytnutých dokumentech to není uvedeno."
Always include citations exactly in this format: [filename, str. N]
Keep the answer concise and in Czech.
When possible, include the exact relevant sentence (or a short quote) from the sources.
"""


def log_qa_event(
    log_path: str,
    question: str,
    answer: str,
    sources: List[Dict[str, Any]],
    model_name: str,
    extra: Dict[str, Any] | None = None,
) -> None:
    """
    Append one JSON object per line (JSONL).
    Keeps logs simple, append-only, and easy to parse later.
    """
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    event = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "answer": answer,
        "sources": sources,
        "model": model_name,
    }
    if extra:
        event.update(extra)

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _get_collection(index_dir: str, collection_name: str):
    global _COLLECTION
    if _COLLECTION is None:
        client = chromadb.PersistentClient(path=index_dir)
        _COLLECTION = client.get_collection(name=collection_name)
    return _COLLECTION


def _get_embed_model(embed_model: str):
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(embed_model)
    return _EMBED_MODEL


def _dedup_passages(passages: List[Tuple[str, Dict[str, Any], float]]) -> List[Tuple[str, Dict[str, Any], float]]:
    seen = set()
    out = []
    for text, meta, dist in passages:
        key = re.sub(r"\s+", " ", text).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((text, meta, dist))
    return out


def retrieve_passages(
    question: str,
    index_dir: str = "index",
    collection_name: str = "contracts",
    embed_model: str = "intfloat/multilingual-e5-small",
    k: int = 12,
    prefer_distinct_pages: bool = True,
    document: str | None = None,
) -> List[Tuple[str, Dict[str, Any], float]]:
    """Return list of (chunk_text, metadata, distance)."""
    collection = _get_collection(index_dir, collection_name)
    model = _get_embed_model(embed_model)

    q_emb = model.encode([f"query: {question}"], normalize_embeddings=True).tolist()
    where_filter = {"source_file": document} if document else None

    res = collection.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents", "metadatas", "distances"],
        where=where_filter,
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    passages = _dedup_passages(list(zip(docs, metas, dists)))

    if prefer_distinct_pages:
        used_pages = set()
        filtered = []
        for text, meta, dist in passages:
            page = meta.get("page")
            if page in used_pages:
                continue
            used_pages.add(page)
            filtered.append((text, meta, dist))
        passages = filtered

    return passages


def answer_question_openai(
    question: str,
    passages: List[Tuple[str, Dict[str, Any], float]],
    model_name: str | None = None,
    log_path: str | None = None,
) -> Dict[str, Any]:
    """
    Returns:
      {
        "answer": "...",
        "sources": [{"file": "...", "page": 3, "chunk": 11}, ...]
      }
    """
    if model_name is None:
        model_name = os.getenv("OPENAI_MODEL", "gpt-5")

    if log_path is None:
        log_path = os.getenv("QA_LOG_PATH", "logs/qa_log.jsonl")

    # Build a compact sources block
    sources_lines = []
    sources_meta: List[Dict[str, Any]] = []
    for text, meta, _dist in passages[:5]:
        src = meta.get("source_file", "?")
        page = meta.get("page", "?")
        chunk = meta.get("chunk", "?")
        sources_meta.append({"file": src, "page": page, "chunk": chunk})
        sources_lines.append(f"[SOURCE: {src} | page {page} | chunk {chunk}]\n{text}")

    context = "\n\n".join(sources_lines) if sources_lines else "(NO SOURCES FOUND)"

    user_prompt = f"""QUESTION:
    {question}
    
    SOURCES:
    {context}
    
    INSTRUCTIONS:
    - Use ONLY the SOURCES to answer.
    - If the answer is missing, say it's not stated in the documents.
    - Add citations exactly as [filename, str. N] for key claims.
    """

    client = OpenAI()  # reads OPENAI_API_KEY from environment
    resp = client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer_text = resp.output_text.strip()

    # ---- LOG (JSONL) ----
    try:
        log_qa_event(
            log_path=log_path,
            question=question,
            answer=answer_text,
            sources=sources_meta,
            model_name=model_name,
            extra={
                # how many candidate passages we had AFTER retrieval filtering (dedup/distinct-pages)
                "candidate_passages_n": len(passages),
                # how many passages were actually sent to the LLM (max 3)
                "used_sources_n": len(sources_meta),
            },
        )
    except Exception:
        # Logging should never break answering (optional requirement)
        pass

    return {"answer": answer_text, "sources": sources_meta}


def ask(question: str) -> Dict[str, Any]:
    passages = retrieve_passages(question)
    return answer_question_openai(question, passages)