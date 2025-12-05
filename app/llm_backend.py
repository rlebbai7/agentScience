import os
import openai
from typing import List

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

def get_llm_answer(question: str, retrieved: List[str], mode: str = "openai", model_name: str = None, api_key: str = None) -> str:
    """
    Synthesize answer from question and retrieved contexts using specified LLM backend.
    mode: "openai" (default), "local" (HuggingFace pipeline)
    model_name: OpenAI (e.g., "gpt-3.5-turbo") or local (e.g., "meta-llama/Llama-2-7b-chat-hf")
    api_key: your OpenAI key if mode is openai
    """
    prompt = (
        "You are an expert in research-level theoretical physics. Given the question below and passages from papers, synthesize a clear, concise, and up-to-date answer using information from the sources. Cite relevant discoveries where needed. Do NOT make up facts.\n"
        f"\nQuestion: {question}\n\nPassages:\n"
        + "\n---\n".join(retrieved)
        + "\n\nAnswer:"
    )
    if mode == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("No OpenAI API key found. Set OPENAI_API_KEY.")
        openai.api_key = key
        engine = model_name or "gpt-3.5-turbo"
        # Chat API prompt
        resp = openai.ChatCompletion.create(
            model=engine,
            messages=[{"role": "system", "content": "You are a helpful scientific assistant."},
                      {"role": "user", "content": prompt}],
            temperature=0.2, max_tokens=512
        )
        return resp["choices"][0]["message"]["content"].strip()
    elif mode == "local":
        if pipeline is None:
            raise RuntimeError("transformers not installed!")
        model = model_name or "meta-llama/Llama-2-7b-chat-hf"
        pipe = pipeline("text-generation", model=model, max_new_tokens=512)
        result = pipe(prompt)[0]["generated_text"]
        # Return only answer after "Answer:"
        ans = result.split("Answer:")[-1].strip()
        return ans
    else:
        raise ValueError(f"Unknown mode: {mode}")
