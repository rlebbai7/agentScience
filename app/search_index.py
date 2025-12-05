import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

def _tokenize(text: str) -> List[str]:
    tokens = []
    token = []
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        else:
            if token:
                tokens.append("".join(token))
                token = []
    if token:
        tokens.append("".join(token))
    return tokens

class TfidfIndex:
    def __init__(self):
        self.doc_id_to_text: Dict[int, str] = {}
        self.doc_id_to_meta: Dict[int, Dict] = {}
        self.term_to_df: Dict[str, int] = {}
        self.doc_id_to_tf: Dict[int, Dict[str, int]] = {}
        self.num_docs: int = 0

    def add_document(self, doc_id: int, text: str, meta: Dict) -> None:
        tokens = _tokenize(text)
        tf: Dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        for term in tf:
            self.term_to_df[term] = self.term_to_df.get(term, 0) + 1
        self.doc_id_to_tf[doc_id] = tf
        self.doc_id_to_text[doc_id] = text
        self.doc_id_to_meta[doc_id] = meta
        self.num_docs += 1

    def build_from_kb(self, kb_path: Path, text_fields: Tuple[str, ...] = ("title", "text")) -> None:
        doc_id = 0
        with open(kb_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                text_parts = []
                for field in text_fields:
                    value = record.get(field)
                    if isinstance(value, str) and value:
                        text_parts.append(value)
                if not text_parts:
                    continue
                combined = "\n".join(text_parts)
                meta = {
                    "id": record.get("id"),
                    "chunk_id": record.get("chunk_id"),
                    "title": record.get("title"),
                    "authors": record.get("authors"),
                    "date": record.get("date"),
                    "url": record.get("url"),
                    "pdf_url": record.get("pdf_url"),
                    "field": record.get("field"),
                }
                self.add_document(doc_id, combined, meta)
                doc_id += 1

    def _idf(self, term: str) -> float:
        df = self.term_to_df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log((1 + self.num_docs) / (1 + df)) + 1.0

    def _score(self, query_tokens: List[str], doc_tf: Dict[str, int]) -> float:
        score = 0.0
        for qt in query_tokens:
            tf = doc_tf.get(qt, 0)
            if tf == 0:
                continue
            idf = self._idf(qt)
            score += (1 + math.log(tf)) * idf
        return score

    def search(self, query: str, k: int = 10) -> List[Tuple[float, Dict]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scores: List[Tuple[float, int]] = []
        for doc_id, tf in self.doc_id_to_tf.items():
            s = self._score(q_tokens, tf)
            if s > 0:
                scores.append((s, doc_id))
        scores.sort(key=lambda x: x[0], reverse=True)
        results: List[Tuple[float, Dict]] = []
        for s, doc_id in scores[:k]:
            meta = self.doc_id_to_meta.get(doc_id, {})
            text = self.doc_id_to_text.get(doc_id, "")
            results.append((s, {"meta": meta, "text": text}))
        return results

def build_index(kb_path: str) -> TfidfIndex:
    index = TfidfIndex()
    index.build_from_kb(Path(kb_path))
    return index
