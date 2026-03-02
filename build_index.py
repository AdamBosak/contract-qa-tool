import argparse
import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import List, Dict, Any, Tuple

import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    # Remove excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize weird currency / artifacts
    text = text.replace("$", " ")
    text = re.sub(r"\s+r\s+\$", " ", text)  # your PDF shows "r  $ Středočeský kraj"

    # Normalize line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Trim
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 1) -> list[str]:
    """
    Paragraph-aware chunking, but keeps the old parameter names so existing calls work.
    chunk_size = max characters per chunk
    overlap = number of last paragraphs to carry over
    """
    if not text:
        return []

    max_chars = chunk_size
    overlap_paragraphs = overlap

    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(parts) < 3:
        parts = [p.strip() for p in text.split("\n") if p.strip()]

    chunks = []
    buf = []
    buf_len = 0

    for p in parts:
        # Split extremely long paragraphs into sentences
        if len(p) > max_chars:
            sentences = re.split(r"(?<=[\.\?\!])\s+", p)
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                if buf_len + len(s) + 1 > max_chars and buf:
                    chunks.append("\n\n".join(buf).strip())
                    buf = buf[-overlap_paragraphs:] if overlap_paragraphs > 0 else []
                    buf_len = sum(len(x) for x in buf) + (2 * max(0, len(buf) - 1))
                buf.append(s)
                buf_len += len(s) + 1
            continue

        if buf_len + len(p) + 2 > max_chars and buf:
            chunks.append("\n\n".join(buf).strip())
            buf = buf[-overlap_paragraphs:] if overlap_paragraphs > 0 else []
            buf_len = sum(len(x) for x in buf) + (2 * max(0, len(buf) - 1))

        buf.append(p)
        buf_len += len(p) + 2

    if buf:
        chunks.append("\n\n".join(buf).strip())

    return chunks


def stable_id(source_file: str, page: int, chunk_idx: int, text: str) -> str:
    """
    Deterministic ID so rebuilding is stable.
    Includes a hash of text to avoid collisions if the doc changes.
    """
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    base = f"{source_file}|p{page}|c{chunk_idx}|{h}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()


def extract_pdf_pages(pdf_path: Path, min_chars: int) -> List[Tuple[int, str]]:
    """
    Returns list of (page_number_1_based, cleaned_text).
    Pages with very short/no text are skipped (MVP: no OCR).
    """
    pages: List[Tuple[int, str]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_text(raw)
            if len(cleaned) >= min_chars:
                pages.append((i, cleaned))
    return pages


def build_index(
    data_dir: Path,
    index_dir: Path,
    collection_name: str,
    model_name: str,
    chunk_size: int,
    overlap: int,
    min_page_chars: int,
    reset: bool,
) -> None:
    if reset and index_dir.exists():
        shutil.rmtree(index_dir)

    index_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDF files found in {data_dir.resolve()}")

    print(f"Found {len(pdf_files)} PDFs in {data_dir.resolve()}")

    # Chroma persistent client
    client = chromadb.PersistentClient(path=str(index_dir))
    # If reset is false and collection exists, we keep adding.
    # If you want clean rebuild without --reset, you can delete collection here.
    collection = client.get_or_create_collection(name=collection_name)

    # Embedding model
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    all_ids: List[str] = []
    all_texts: List[str] = []
    all_metas: List[Dict[str, Any]] = []

    skipped_pages = 0
    total_pages_with_text = 0

    seen_hashes = set()

    for pdf_path in pdf_files:
        source_file = pdf_path.name
        print(f"\nParsing: {source_file}")

        pages = extract_pdf_pages(pdf_path, min_chars=min_page_chars)
        if not pages:
            print("  - No extractable text (or all pages below threshold). Skipping.")
            continue

        total_pages_with_text += len(pages)

        for page_num, page_text in pages:
            chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
            if not chunks:
                skipped_pages += 1
                continue

            for chunk_idx, chunk in enumerate(chunks):
                norm = re.sub(r"\s+", " ", chunk).strip().lower()
                h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                doc_id = stable_id(source_file, page_num, chunk_idx, chunk)
                all_ids.append(doc_id)
                all_texts.append(chunk)
                all_metas.append(
                    {
                        "source_file": source_file,
                        "page": page_num,
                        "chunk": chunk_idx,
                    }
                )

        print(f"  - Pages with text: {len(pages)}")

    if not all_texts:
        raise SystemExit("No text chunks produced. Check PDF extraction / min_page_chars setting.")

    print(f"\nTotal pages with extractable text: {total_pages_with_text}")
    print(f"Total chunks to index: {len(all_texts)}")

    # Embed in batches for speed/memory
    batch_size = 64
    for start in range(0, len(all_texts), batch_size):
        end = min(start + batch_size, len(all_texts))
        batch_texts = all_texts[start:end]
        batch_ids = all_ids[start:end]
        batch_metas = all_metas[start:end]

        embeddings = model.encode(
            [f"passage: {t}" for t in batch_texts],
            normalize_embeddings=True
        ).tolist()
        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metas,
            embeddings=embeddings,
        )

        print(f"Embedded+stored {end}/{len(all_texts)}")

    print("\n✅ Index build complete.")
    print(f"Chroma persist dir: {index_dir.resolve()}")
    print(f"Collection: {collection_name}")
    if skipped_pages:
        print(f"Note: skipped {skipped_pages} pages that produced no chunks.")


def main():
    parser = argparse.ArgumentParser(description="Build a searchable index over PDFs in data/")
    parser.add_argument("--data_dir", type=str, default="data", help="Folder with PDF files")
    parser.add_argument("--index_dir", type=str, default="index", help="Folder to store the index (persistent)")
    parser.add_argument("--collection", type=str, default="contracts", help="Chroma collection name")
    parser.add_argument("--model", type=str, default="intfloat/multilingual-e5-small",
                        help="SentenceTransformer model for embeddings")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Chunk size (characters)")
    parser.add_argument("--overlap", type=int, default=150, help="Chunk overlap (characters)")
    parser.add_argument("--min_page_chars", type=int, default=80,
                        help="Skip pages with fewer characters (MVP: no OCR)")
    parser.add_argument("--reset", action="store_true", help="Delete index_dir and rebuild from scratch")
    args = parser.parse_args()

    build_index(
        data_dir=Path(args.data_dir),
        index_dir=Path(args.index_dir),
        collection_name=args.collection,
        model_name=args.model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        min_page_chars=args.min_page_chars,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()