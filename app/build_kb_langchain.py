"""
Step 3: Build Knowledge Base (KB) from PDFs using LangChain (free & local)

- Reads metadata.csv and PDFs from /data
- Uses LangChain's PyMuPDFLoader to parse PDFs
- Splits text into chunks with RecursiveCharacterTextSplitter
- Saves structured JSONL file under /kb/<category>_langchain.jsonl

Requirements:
    pip install langchain-community langchain-text-splitters pymupdf pandas
"""

import os
import json
import pandas as pd
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ---------------- CONFIG ----------------
CATEGORY = "hep-th"
DATA_DIR = Path(f"data/arxiv/{CATEGORY}/since2005")
KB_DIR = Path("kb")
KB_DIR.mkdir(parents=True, exist_ok=True)
KB_FILE = KB_DIR / f"{CATEGORY}_langchain.jsonl"

CHUNK_SIZE = 2000   # characters per chunk
CHUNK_OVERLAP = 200 # overlap between chunks
# ----------------------------------------

# --- Load metadata ---
meta_path = DATA_DIR / "metadata.csv"
if not meta_path.exists():
    raise FileNotFoundError(f"❌ Metadata file not found at {meta_path}. Run step1_ingest_arxiv.py first.")

metadata = pd.read_csv(meta_path)

# --- Text splitter ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

# --- Build Knowledge Base ---
with open(KB_FILE, "w", encoding="utf-8") as kb_out:
    for _, row in metadata.iterrows():
        arxiv_id = row["id"]
        title = row["title"]
        authors = row["authors"]
        date = row["date"]
        url = row["url"]
        pdf_url = row["pdf_url"]

        pdf_file = DATA_DIR / f"{arxiv_id.replace('/', '_')}.pdf"
        if not pdf_file.exists():
            print(f"⚠️ Skipping {arxiv_id}, no PDF found.")
            continue

        print(f"📄 Parsing {pdf_file} with LangChain PyMuPDFLoader...")

        try:
            loader = PyMuPDFLoader(str(pdf_file))
            docs = loader.load()  # list of Documents (per page)
        except Exception as e:
            print(f"⚠️ Could not parse {arxiv_id}: {e}")
            continue

        # Split into chunks
        chunks = splitter.split_documents(docs)

        # Write chunks into KB JSONL
        for idx, chunk in enumerate(chunks, start=1):
            record = {
                "id": arxiv_id,
                "chunk_id": f"{arxiv_id}_{idx:02d}",
                "title": title,
                "authors": authors,
                "date": date,
                "source": "arxiv",
                "field": CATEGORY,
                "url": url,
                "pdf_url": pdf_url,
                "text": chunk.page_content
            }
            kb_out.write(json.dumps(record) + "\n")

print(f"\n✅ Knowledge base (LangChain-parsed PDFs) built: {KB_FILE}")
