import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import os

from search_index import build_index, TfidfIndex
from vector_kb import ChromaKB
from llm_backend import get_llm_answer

# --- Tool-calling Orchestrator ---
import json as _json
from typing import Any
from agent_tools import TOOL_BY_NAME, TOOLS

class AgentOrchestrator:
    def __init__(self, agent: "PhysicsPaperAgent"):
        self.agent = agent

    def list_tools(self) -> List[Dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "schema": t.schema} for t in TOOLS]

    def _build_router_prompt(self, user_query: str) -> str:
        tool_descriptions = []
        for t in TOOLS:
            tool_descriptions.append(f"- {t.name}: {t.description} | schema: {t.schema}")
        return (
            "You are a routing agent. Choose exactly ONE tool that best answers the user's query. "
            "Return ONLY a compact JSON object with fields 'tool' and 'args'. No prose. "
            "If the question is a general research question, prefer answer_llm. For topic-level overviews, use overview_llm. "
            "For future directions, use recommend_llm. If the user explicitly asks for retrieval results only, use retrieve_vector.\n\n"
            f"Available tools:\n{chr(10).join(tool_descriptions)}\n\n"
            f"User query: {user_query}\n\n"
            "Response JSON example: {\"tool\": \"answer_llm\", \"args\": {\"question\": \"...\", \"k\": 8}}"
        )

    def decide_and_execute(self, user_query: str) -> Dict[str, Any]:
        prompt = self._build_router_prompt(user_query)
        # Use configured LLM backend to choose tool (short output)
        choice_text = get_llm_answer(
            question="Select the best tool and arguments as JSON.",
            retrieved=[prompt],
            mode=self.agent.llm_backend,
            model_name=self.agent.llm_model,
            api_key=self.agent.openai_api_key,
        )
        try:
            choice = _json.loads(choice_text)
            tool_name = choice.get("tool")
            args = choice.get("args", {})
        except Exception:
            # Fallback: default to answer_llm
            tool_name = "answer_llm"
            args = {"question": user_query, "k": 8}
        tool = TOOL_BY_NAME.get(tool_name)
        if tool is None:
            tool = TOOL_BY_NAME["answer_llm"]
            args = {"question": user_query, "k": 8}
        try:
            result = tool.func(self.agent, args)
            return {"tool": tool.name, "args": args, "result": result}
        except Exception as e:
            return {"tool": tool.name, "args": args, "error": str(e)}


def _year_from_date(date_str: str) -> int:
    try:
        if not date_str:
            return 0
        return int(date_str[:4])
    except Exception:
        return 0

def _summarize_snippets(snippets: List[str], max_sentences: int = 5) -> str:
    if not snippets:
        return ""
    text = "\n".join(snippets)
    sentences = []
    for raw in text.split("\n"):
        parts = [p.strip() for p in raw.split(". ")]
        for p in parts:
            s = p.strip()
            if s:
                sentences.append(s)
    if not sentences:
        return text[:500]
    word_counts = Counter()
    for s in sentences:
        for w in s.lower().split():
            word_counts[w] += 1
    scores = []
    for s in sentences:
        score = 0.0
        for w in s.lower().split():
            c = word_counts[w]
            if c > 0:
                score += 1.0 / c
        scores.append((score, s))
    scores.sort(key=lambda x: x[0], reverse=True)
    top = [s for _, s in scores[:max_sentences]]
    return ". ".join(top)

class PhysicsPaperAgent:
    def __init__(self, kb_path: str = "kb/hep-th.jsonl", mode: str = "tfidf",
                 llm_backend: str = "openai",llm_model: Optional[str]=None, openai_api_key: Optional[str]=None,
                 chroma_dir: Optional[str]=None):
        self.kb_path = kb_path
        self.mode = mode      # "tfidf" (classic), "vector" (Chroma+LLM) or "hybrid"
        self.llm_backend = llm_backend
        self.llm_model = llm_model
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.chroma_dir = chroma_dir or "chroma_kb"
        if mode == "tfidf":
            self.index: Optional[TfidfIndex] = build_index(kb_path)
            self.vecdb = None
        elif mode == "vector":
            self.vecdb = ChromaKB(persist_dir=self.chroma_dir)
            self.index = None
        else:  # hybrid
            self.index = build_index(kb_path)
            self.vecdb = ChromaKB(persist_dir=self.chroma_dir)

    def retrieve(self, query: str, k: int = 10, vec: bool=False) -> List[Dict]:
        # vec: force use vector DB
        if (self.mode == "vector") or vec:
            results = self.vecdb.query(query, n_results=k)
            output = []
            for h in results:
                meta = h.get("meta", {})
                output.append({
                    "score": h.get("score"),
                    "title": meta.get("title"),
                    "authors": meta.get("authors"),
                    "date": meta.get("date"),
                    "url": meta.get("url"),
                    "pdf_url": meta.get("pdf_url"),
                    "field": meta.get("field"),
                    "text": h.get("text", "")
                })
            return output
        elif self.index is not None:
            results = self.index.search(query, k=k)
            output = []
            for score, payload in results:
                meta = payload.get("meta", {})
                output.append({
                    "score": score,
                    "title": meta.get("title"),
                    "authors": meta.get("authors"),
                    "date": meta.get("date"),
                    "url": meta.get("url"),
                    "pdf_url": meta.get("pdf_url"),
                    "field": meta.get("field"),
                    "text": payload.get("text", "")
                })
            return output
        else:
            return []

    def answer_question(self, question: str, k: int = 8, use_llm: bool = False) -> Dict:
        if use_llm or self.mode == "vector":
            hits = self.retrieve(question, k=k, vec=True)
            contexts = [h["text"] for h in hits]
            answer = get_llm_answer(
                question, contexts, mode=self.llm_backend, model_name=self.llm_model, api_key=self.openai_api_key
            )
            return {
                "question": question,
                "answer": answer,
                "sources": [
                    {"title": h["title"], "url": h["url"], "date": h["date"]}
                    for h in hits[:5]
                ]
            }
        else:
            hits = self.retrieve(question, k=k, vec=False)
            snippets = [h["text"] for h in hits]
            answer = _summarize_snippets(snippets, max_sentences=6)
            return {
                "question": question,
                "answer": answer,
                "sources": [
                    {"title": h["title"], "url": h["url"], "date": h["date"]}
                    for h in hits[:5]
                ]
            }

    def research_overview(self, topic: str, k: int = 20, use_llm: bool=False) -> Dict:
        if use_llm or self.mode=="vector":
            hits = self.retrieve(topic, k=k, vec=True)
            contexts = [h["text"] for h in hits]
            summary = get_llm_answer(
                f"Give a state-of-the-art overview of research on: {topic}",
                contexts,
                mode=self.llm_backend,
                model_name=self.llm_model,
                api_key=self.openai_api_key
            )
        else:
            hits = self.retrieve(topic, k=k, vec=False)
            summary = _summarize_snippets([h["text"] for h in hits], max_sentences=7)
        # timeline/top papers as before
        by_year = Counter()
        for h in hits:
            y = _year_from_date(h.get("date", ""))
            if y:
                by_year[y] += 1
        years = sorted(by_year.keys())
        timeline = [{"year": y, "count": by_year[y]} for y in years]
        top_papers = []
        seen = set()
        for h in hits[:10]:
            t = h.get("title")
            if not t or t in seen:
                continue
            seen.add(t)
            top_papers.append({
                "title": h.get("title"),
                "authors": h.get("authors"),
                "date": h.get("date"),
                "url": h.get("url")
            })
        return {
            "topic": topic,
            "summary": summary,
            "timeline": timeline,
            "top_papers": top_papers
        }

    def recommend_future_research(self, topic: str, k: int = 30, use_llm: bool=False) -> Dict:
        if use_llm or self.mode=="vector":
            hits = self.retrieve(topic, k=k, vec=True)
            contexts = [h["text"] for h in hits]
            ideas = get_llm_answer(
                f"Suggest several under-explored or promising future research directions for the topic: {topic}. For each idea, give a brief rationale based on the given research context.",
                contexts,
                mode=self.llm_backend,
                model_name=self.llm_model,
                api_key=self.openai_api_key
            )
            rationale = "(see LLM analysis above)"
        else:
            hits = self.retrieve(topic, k=k, vec=False)
            # as before (heuristic)
            token_counts = Counter()
            per_paper_counts = []
            for h in hits:
                tokens = [t for t in h["text"].lower().split() if t.isalpha() and len(t) > 3]
                c = Counter(tokens)
                per_paper_counts.append(c)
                token_counts.update(c.keys())
            top_tokens = [t for t, _ in token_counts.most_common(200)]
            doc_freq = defaultdict(int)
            for t in top_tokens:
                for c in per_paper_counts:
                    if c.get(t, 0) > 0:
                        doc_freq[t] += 1
            candidates = []
            n_docs = max(1, len(hits))
            for t in top_tokens:
                df = doc_freq[t]
                if 1 <= df <= max(3, n_docs // 4):
                    candidates.append((df, t))
            candidates.sort(key=lambda x: x[0])
            selected = [t for _, t in candidates[:8]]
            ideas = []
            for t in selected:
                ideas.append(
                    f"Investigate under-explored aspect of '{topic}': deep analysis on '{t}' and its interactions."
                )
            rationale = _summarize_snippets([h["text"] for h in hits], max_sentences=5)
        return {
            "topic": topic,
            "ideas": ideas if isinstance(ideas, list) else [ideas],
            "rationale": rationale,
            "references": [
                {"title": h["title"], "url": h["url"], "date": h["date"]}
                for h in hits[:8]
            ]
        }
