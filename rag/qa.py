"""Retrieval-augmented question answering.

This is the only module that uses both the vector store and the language
model. It retrieves context, builds the prompt, and asks.
"""

from llm.openai_client import complete
from vectorstore.chroma_store import search

SYSTEM_PROMPT = """You are a financial analyst assistant.

Answer using ONLY the context provided by the user. Quote figures exactly as
they appear - do not calculate, estimate, or infer numbers.

If the context does not contain the answer, reply exactly:
"That is not stated in the provided context."
"""


def build_prompt(results, question):
    """Turn the retrieved chunks into a single prompt string."""
    blocks = []
    for cid, text, meta in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0]
    ):
        blocks.append(f"[{cid} | {meta['company']} {meta['year']}]\n{text}")

    context = "\n\n---\n\n".join(blocks)
    return f"Context:\n\n{context}\n\n---\n\nQuestion: {question}"


def ask(collection, llm_client, model, question, n_results=8):
    """Retrieve context, ask the model, return the answer and the chunks used."""
    results = search(collection, question, n_results=n_results)
    prompt = build_prompt(results, question)
    answer = complete(llm_client, model, SYSTEM_PROMPT, prompt)
    return answer, results["ids"][0]
