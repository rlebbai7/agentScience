import json
from pathlib import Path
import os

# Reduce TensorFlow log noise (INFO/WARN)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Prevent transformers from importing torchvision (not needed for text models)
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

import chromadb
from chromadb.config import Settings

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import openai
except Exception:
    openai = None

from typing import List, Dict, Any, Optional

class ChromaKB:
    def __init__(self, persist_dir="chroma_kb", embedding_model="all-MiniLM-L6-v2", embedding_backend: str = "local", openai_embedding_model: str = "text-embedding-3-small", openai_api_key: Optional[str] = None):
        self.persist_dir = persist_dir
        self.collection_name = "arxiv_papers"
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_backend = embedding_backend
        self.openai_embedding_model = openai_embedding_model
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.collection = self.chroma_client.get_or_create_collection(name=self.collection_name)

        if self.embedding_backend == "local":
            if SentenceTransformer is None:
                raise RuntimeError(
                    "Local embedding backend selected but sentence_transformers is unavailable. Either install 'sentence-transformers transformers torch' or use embedding_backend='openai'."
                )
            self.emb_model = SentenceTransformer(embedding_model)
        elif self.embedding_backend == "openai":
            if openai is None:
                raise RuntimeError("OpenAI backend selected but 'openai' package is not installed. Run: pip install openai")
            if not self.openai_api_key:
                raise RuntimeError("OpenAI backend selected but OPENAI_API_KEY is not set.")
            openai.api_key = self.openai_api_key
            self.emb_model = None
        else:
            raise ValueError("embedding_backend must be 'local' or 'openai'")

    def _get_embeddings(self, input_texts: List[str]):
        if self.embedding_backend == "local":
            return self.emb_model.encode(input_texts, show_progress_bar=False, convert_to_numpy=True).tolist()
        else:
            # OpenAI embeddings
            resp = openai.Embedding.create(model=self.openai_embedding_model, input=input_texts)
            return [d["embedding"] for d in resp["data"]]

    def build_from_jsonl(self, jsonl_path: str):
        docs, metadatas, ids = [], [], []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                record = json.loads(line)
                tid = record.get("chunk_id") or f"doc_{i}"
                text = record.get("text") or ""
                title = record.get("title") or ""
                combined = title + "\n" + text
                if not combined.strip():
                    continue
                docs.append(combined)
                metadatas.append({
                    "id": record.get("id"),
                    "title": title,
                    "chunk_id": tid,
                    "authors": record.get("authors"),
                    "date": record.get("date"),
                    "url": record.get("url"),
                    "pdf_url": record.get("pdf_url"),
                })
                ids.append(str(tid))
                if len(docs) == 128:
                    self._add_to_chroma(docs, metadatas, ids)
                    docs, metadatas, ids = [], [], []
        if docs:
            self._add_to_chroma(docs, metadatas, ids)

    def _add_to_chroma(self, docs, metadatas, ids):
        embeddings = self._get_embeddings(docs)
        self.collection.add(documents=docs, metadatas=metadatas, ids=ids, embeddings=embeddings)

    def query(self, query: str, n_results=8) -> List[Dict[str, Any]]:
        emb = self._get_embeddings([query])[0]
        res = self.collection.query(query_embeddings=[emb], n_results=n_results)
        hits = []
        for i in range(len(res.get("documents", [[]])[0])):
            hits.append({
                "text": res["documents"][0][i],
                "score": res.get("distances", [[None]])[0][i],
                "meta": res["metadatas"][0][i]
            })
        return hits

    def reset_collection(self):
        self.chroma_client.delete_collection(name=self.collection_name)
        self.collection = self.chroma_client.get_or_create_collection(name=self.collection_name)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ChromaDB KB builder")
    parser.add_argument("build", nargs="?", help="Path to KB jsonl to ingest (e.g., kb/hep-th.jsonl)")
    parser.add_argument("--backend", choices=["local", "openai"], default="local", help="Embedding backend")
    parser.add_argument("--openai-embed-model", default="text-embedding-3-small", help="OpenAI embedding model")
    args = parser.parse_args()
    try:
        chroma_kb = ChromaKB(embedding_backend=args.backend, openai_embedding_model=args.openai_embed_model)
    except RuntimeError as e:
        print(f"Error: {e}")
        if "sentence_transformers" in str(e):
            print("Option A: pip install sentence-transformers transformers torch")
            print("Option B: use OpenAI backend: python vector_kb.py build kb/hep-th.jsonl --backend openai (requires OPENAI_API_KEY)")
        raise
    if args.build:
        chroma_kb.reset_collection()
        chroma_kb.build_from_jsonl(args.build)
        print(f"Indexed {args.build} into ChromaDB at {chroma_kb.persist_dir}")
    else:
        print("Usage: python vector_kb.py build kb/hep-th.jsonl [--backend local|openai]")
