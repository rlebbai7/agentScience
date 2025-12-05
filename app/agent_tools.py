from typing import Any, Dict, Callable, List
from agent import PhysicsPaperAgent

class Tool:
    def __init__(self, name: str, description: str, schema: Dict[str, Any], func: Callable[[PhysicsPaperAgent, Dict[str, Any]], Any]):
        self.name = name
        self.description = description
        self.schema = schema  # simple JSON schema-like dict for args
        self.func = func

# --- Tool implementations ---

def _t_retrieve_tfidf(agent: PhysicsPaperAgent, args: Dict[str, Any]):
    query = args.get("query", "")
    k = int(args.get("k", 10))
    return agent.retrieve(query, k=k, vec=False)

def _t_retrieve_vector(agent: PhysicsPaperAgent, args: Dict[str, Any]):
    query = args.get("query", "")
    k = int(args.get("k", 10))
    return agent.retrieve(query, k=k, vec=True)

def _t_answer_llm(agent: PhysicsPaperAgent, args: Dict[str, Any]):
    question = args.get("question", "")
    k = int(args.get("k", 8))
    return agent.answer_question(question, k=k, use_llm=True)

def _t_overview_llm(agent: PhysicsPaperAgent, args: Dict[str, Any]):
    topic = args.get("topic", "")
    k = int(args.get("k", 20))
    return agent.research_overview(topic, k=k, use_llm=True)

def _t_recommend_llm(agent: PhysicsPaperAgent, args: Dict[str, Any]):
    topic = args.get("topic", "")
    k = int(args.get("k", 30))
    return agent.recommend_future_research(topic, k=k, use_llm=True)

TOOLS: List[Tool] = [
    Tool(
        name="retrieve_tfidf",
        description="Retrieve relevant chunks using TF-IDF (fast, local). Args: query, k",
        schema={"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]},
        func=_t_retrieve_tfidf,
    ),
    Tool(
        name="retrieve_vector",
        description="Retrieve relevant chunks using ChromaDB vector search (semantic). Args: query, k",
        schema={"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]},
        func=_t_retrieve_vector,
    ),
    Tool(
        name="answer_llm",
        description="Answer a research question using vector retrieval + LLM synthesis. Args: question, k",
        schema={"type": "object", "properties": {"question": {"type": "string"}, "k": {"type": "integer"}}, "required": ["question"]},
        func=_t_answer_llm,
    ),
    Tool(
        name="overview_llm",
        description="Provide a state-of-the-art overview using vector retrieval + LLM synthesis. Args: topic, k",
        schema={"type": "object", "properties": {"topic": {"type": "string"}, "k": {"type": "integer"}}, "required": ["topic"]},
        func=_t_overview_llm,
    ),
    Tool(
        name="recommend_llm",
        description="Suggest future research directions using vector retrieval + LLM synthesis. Args: topic, k",
        schema={"type": "object", "properties": {"topic": {"type": "string"}, "k": {"type": "integer"}}, "required": ["topic"]},
        func=_t_recommend_llm,
    ),
]

# Simple registry for lookups
TOOL_BY_NAME: Dict[str, Tool] = {t.name: t for t in TOOLS}
