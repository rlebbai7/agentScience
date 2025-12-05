import json
import re
import pandas as pd
from pathlib import Path

# ---------------- CONFIG ----------------
CATEGORY = "hep-th"
DATA_DIR = Path(f"data/arxiv/{CATEGORY}/since2005")
KB_DIR = Path("kb")
KB_DIR.mkdir(parents=True, exist_ok=True)
KB_FILE = KB_DIR / f"{CATEGORY}.jsonl"
# ----------------------------------------

# --- Utility functions ---
def normalize_text(text: str) -> str:
    """Clean and normalize abstract text."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def chunk_text(text: str, max_chars: int = 2000):
    """Split text into chunks of ~2000 characters."""
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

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

        # Load abstract from .txt file
        txt_file = DATA_DIR / f"{arxiv_id.replace('/', '_')}.txt"
        if not txt_file.exists():
            continue

        with open(txt_file, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Extract abstract only (everything after "ABSTRACT:")
        if "ABSTRACT:" in raw_text:
            abstract = raw_text.split("ABSTRACT:")[1].strip()
        else:
            abstract = raw_text

        # Normalize + chunk
        norm_text = normalize_text(abstract)
        chunks = chunk_text(norm_text)

        # Write to KB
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

print(f"✅ Knowledge base built: {KB_FILE}")
