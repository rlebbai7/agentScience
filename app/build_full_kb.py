import json
import re
import pandas as pd
from pathlib import Path
import fitz  # PyMuPDF

# ---------------- CONFIG ----------------
CATEGORY = "hep-th"
DATA_DIR = Path(f"data/arxiv/{CATEGORY}/since2005")
KB_DIR = Path("kb")
KB_DIR.mkdir(parents=True, exist_ok=True)
KB_FILE = KB_DIR / f"{CATEGORY}_full.jsonl"
# ----------------------------------------

def normalize_text(text: str) -> str:
    """Clean and normalize PDF text."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def chunk_text(text: str, max_chars: int = 2000):
    """Split text into chunks of ~2000 characters."""
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from a PDF using PyMuPDF."""
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text

# --- Load metadata ---
meta_path = DATA_DIR / "metadata.csv"
if not meta_path.exists():
    raise FileNotFoundError(f"❌ Metadata file not found at {meta_path}. Run step1_ingest_arxiv.py first.")

metadata = pd.read_csv(meta_path)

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

        try:
            full_text = extract_pdf_text(pdf_file)
        except Exception as e:
            print(f"⚠️ Could not extract {arxiv_id}: {e}")
            continue

        norm_text = normalize_text(full_text)
        chunks = chunk_text(norm_text)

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
                "text": chunk
            }
            kb_out.write(json.dumps(record) + "\n")

print(f"✅ Full-text knowledge base built: {KB_FILE}")
