import json
from pathlib import Path
import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
load_dotenv()
# Reduce TensorFlow log noise
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ["OPENAI_API_KEY"]=os.getenv("OPENAI_API_KEY")

import chromadb
from chromadb.config import Settings

from dataclasses import dataclass

# ✅ NEW OpenAI client API
from openai import OpenAI


class ChromaKB:
    def __init__(
        self,
        persist_dir: str = "chroma_kb2",
        collection_name: str = "arxiv_papers",
        openai_embedding_model: str = "text-embedding-3-small",
        openai_api_key: Optional[str] = None,
    ):
        """
        Build + query ChromaDB using OpenAI-based embeddings only.
        """

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.openai_embedding_model = openai_embedding_model
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")

        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")

        # ✅ New OpenAI client
        self.client = OpenAI(api_key=self.openai_api_key)

        # ✅ Create / connect Chroma
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name
        )

    # ----------------------------------------------------
    # OpenAI embedding helper
    # ----------------------------------------------------
    def _get_embeddings(self, input_texts: List[str]) -> List[List[float]]:
        """
        Get embeddings via OpenAI
        """
        resp = self.client.embeddings.create(
            model=self.openai_embedding_model,
            input=input_texts
        )
        return [d.embedding for d in resp.data]

    # ----------------------------------------------------
    # Bulk ingest
    # ----------------------------------------------------
    def build_from_jsonl(self, jsonl_path: str, batch_size: int = 128):
        docs, metadatas, ids = [], [], []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                record = json.loads(line)
                tid = str(record.get("chunk_id") or f"doc_{i}")
                text = record.get("text") or ""
                title = record.get("title") or ""

                combined = (title + "\n" + text).strip()
                if not combined:
                    continue

                docs.append(combined)
                metadatas.append({
                    "title": title,
                    "id": record.get("id"),
                    "chunk_id": tid,
                    "authors": record.get("authors"),
                    "date": record.get("date"),
                    "url": record.get("url"),
                    "pdf_url": record.get("pdf_url"),
                })
                ids.append(tid)

                # Batch insert
                if len(docs) >= batch_size:
                    self._add_to_chroma(docs, metadatas, ids)
                    docs, metadatas, ids = [], [], []

        # Final flush
        if docs:
            self._add_to_chroma(docs, metadatas, ids)

    # ----------------------------------------------------
    # Add batch to Chroma
    # ----------------------------------------------------
    def _add_to_chroma(self, docs, metadatas, ids):
        embeddings = self._get_embeddings(docs)
        self.collection.add(
            documents=docs,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings
        )

    # ----------------------------------------------------
    # Query + retrieve top-N matches
    # ----------------------------------------------------
    def query(self, query: str, n_results: int = 8) -> List[Dict[str, Any]]:
        query_emb = self._get_embeddings([query])[0]

        res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=n_results
        )

        hits = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for i in range(len(docs)):
            hits.append({
                "text": docs[i],
                "score": dists[i],
                "meta": metas[i]
            })

        return hits

    # ----------------------------------------------------
    # Delete + recreate
    # ----------------------------------------------------
    def reset_collection(self):
        self.chroma_client.delete_collection(name=self.collection_name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name
        )


# --------------------------------------------------------
# CLI
# --------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ChromaDB KB builder")
    parser.add_argument("build", nargs="?", help="Path to KB jsonl to ingest (e.g., kb/hep-th.jsonl)")
    parser.add_argument("--openai-embed-model", default="text-embedding-3-small", help="OpenAI embedding model")
    args = parser.parse_args()

    chroma_kb = ChromaKB(openai_embedding_model=args.openai_embed_model)

    if args.build:
        chroma_kb.reset_collection()
        chroma_kb.build_from_jsonl(args.build)
        print(f"✅ Indexed {args.build} into ChromaDB at {chroma_kb.persist_dir}")
    else:
        print("Usage: python vector_kb.py build kb/hep-th.jsonl")
