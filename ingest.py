"""
Ingestion pipeline for Berkshire Hathaway annual reports.

Steps:
  1. Scan DATA_DIR for PDF files
  2. Extract text page-by-page with pdfplumber
  3. Split each page into overlapping chunks
  4. Embed chunks in batches with sentence-transformers (all-mpnet-base-v2)
  5. Upsert into PostgreSQL via pgvector / SQLAlchemy
"""

import os
import re
from pathlib import Path

import pdfplumber
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from tqdm import tqdm

from database import get_engine, setup_schema, upsert_chunks

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR         = Path(os.getenv("DATA_DIR", "Data"))
CHUNK_SIZE       = int(os.getenv("CHUNK_SIZE", 500))        # chars, ~tokens
CHUNK_OVERLAP    = int(os.getenv("CHUNK_OVERLAP", 50))
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
BATCH_SIZE       = int(os.getenv("EMBEDDING_BATCH_SIZE", 64))


# ── Text chunking ─────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character-window chunks."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap

    return [c for c in chunks if c]


# ── PDF extraction ────────────────────────────────────────────────────────────

def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return list of (page_number, text) tuples (1-indexed pages)."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            # Normalise whitespace
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = re.sub(r"[ \t]+", " ", text)
            pages.append((page_num, text.strip()))
    return pages


def year_from_filename(name: str) -> int | None:
    """Extract a 4-digit year from the filename, e.g. '1977.pdf' -> 1977."""
    match = re.search(r"(\d{4})", name)
    return int(match.group(1)) if match else None


# ── Main pipeline ─────────────────────────────────────────────────────────────

def ingest_pdfs():
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{DATA_DIR}'. Check DATA_DIR in .env.")
        return

    print(f"Found {len(pdf_files)} PDF(s) in '{DATA_DIR}'")

    # Load embedding model once (downloaded on first run)
    print(f"Loading embedding model '{EMBEDDING_MODEL}' ...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    engine = get_engine()
    setup_schema(engine)

    total_chunks = 0

    with Session(engine) as session:
        for pdf_path in tqdm(pdf_files, desc="PDFs", unit="file"):
            year = year_from_filename(pdf_path.name)
            pages = extract_pages(pdf_path)

            # Build all chunks for this document
            doc_rows = []
            for page_num, page_text in pages:
                for chunk_idx, chunk in enumerate(chunk_text(page_text)):
                    doc_rows.append({
                        "source_file": pdf_path.name,
                        "year":        year,
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                        "content":     chunk,
                        "embedding":   None,  # filled below
                    })

            if not doc_rows:
                tqdm.write(f"  [skip] {pdf_path.name} -- no text extracted")
                continue

            # Embed in batches
            texts = [r["content"] for r in doc_rows]
            embeddings = []
            for i in range(0, len(texts), BATCH_SIZE):
                batch = texts[i : i + BATCH_SIZE]
                vecs = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
                embeddings.extend(vecs.tolist())

            for row, emb in zip(doc_rows, embeddings):
                row["embedding"] = emb

            upsert_chunks(session, doc_rows)
            total_chunks += len(doc_rows)
            tqdm.write(f"  {pdf_path.name}: {len(pages)} pages -> {len(doc_rows)} chunks")

    print(f"\nDone. {total_chunks} chunks upserted into document_chunks.")


if __name__ == "__main__":
    ingest_pdfs()
