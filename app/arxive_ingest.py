import os
import requests
import feedparser
from pathlib import Path
import pandas as pd
from datetime import datetime

# ---------------- CONFIG ----------------
CATEGORY = "hep-th"           # arXiv category
TOTAL_RESULTS = 50            # how many papers you want in total
BATCH_SIZE = 10               # fetch this many per request
SAVE_DIR = Path(f"data/arxiv/{CATEGORY}/since2005")
# ----------------------------------------

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Fixed date range: from 2005-01-01 until today
date_from = "20050101"
date_to = datetime.today().strftime("%Y%m%d")

# Build search query
SEARCH_QUERY = f"cat:{CATEGORY}+AND+submittedDate:[{date_from}+TO+{date_to}]"

print(f"🔎 Querying {CATEGORY} papers from {date_from} to {date_to} (latest first)")

metadata_entries = []
meta_path = SAVE_DIR / "metadata.csv"

# Load existing metadata to avoid duplicates
if meta_path.exists():
    old_meta = pd.read_csv(meta_path)
    seen_ids = set(old_meta["id"].tolist())
    metadata_entries.extend(old_meta.to_dict("records"))
else:
    seen_ids = set()

# Loop over batches
for start in range(0, TOTAL_RESULTS, BATCH_SIZE):
    url = (
        f"http://export.arxiv.org/api/query?"
        f"search_query={SEARCH_QUERY}"
        f"&start={start}&max_results={BATCH_SIZE}"
        f"&sortBy=submittedDate&sortOrder=descending"
    )
    print(f"Fetching {BATCH_SIZE} results starting at {start} ...")
    feed = feedparser.parse(url)

    for entry in feed.entries:
        arxiv_id = entry.id.split("/abs/")[-1]

        # Skip if already seen
        if arxiv_id in seen_ids:
            continue

        title = entry.title.replace("\n", " ").strip()
        authors = ", ".join(author.name for author in entry.authors)
        abstract = entry.summary.replace("\n", " ").strip()
        published = entry.published
        pdf_url = f"http://arxiv.org/pdf/{arxiv_id}.pdf"

        # Save abstract to text file
        fname_base = f"{arxiv_id.replace('/', '_')}"
        abstract_path = SAVE_DIR / f"{fname_base}.txt"
        with open(abstract_path, "w", encoding="utf-8") as f:
            f.write(f"TITLE: {title}\n")
            f.write(f"AUTHORS: {authors}\n")
            f.write(f"DATE: {published}\n")
            f.write(f"ID: {arxiv_id}\n")
            f.write(f"URL: {entry.id}\n\n")
            f.write("ABSTRACT:\n")
            f.write(abstract)

        # Download PDF
        try:
            pdf_path = SAVE_DIR / f"{fname_base}.pdf"
            pdf_resp = requests.get(pdf_url, timeout=10)
            if pdf_resp.status_code == 200:
                with open(pdf_path, "wb") as f:
                    f.write(pdf_resp.content)
        except Exception as e:
            print(f"⚠️ Could not download PDF for {arxiv_id}: {e}")

        # Add to metadata
        metadata_entries.append({
            "id": arxiv_id,
            "title": title,
            "authors": authors,
            "date": published,
            "url": entry.id,
            "pdf_url": pdf_url
        })
        seen_ids.add(arxiv_id)

# Save metadata
meta_df = pd.DataFrame(metadata_entries)
meta_df.to_csv(meta_path, index=False)

print(f"\n✅ Saved {len(metadata_entries)} unique papers (2005–today, latest first) to {SAVE_DIR}")
