"""Milestone 5, step 1: the same program, reorganised into functions."""

import openai
import chromadb

from config import settings
from ingestion.pdf_to_markdown import load_markdown
from ingestion.chunker import chunk_markdown


openai_client = openai.OpenAI()

SYSTEM_PROMPT = """You are a financial analyst assistant.

Answer using ONLY the context provided by the user. Quote figures exactly as
they appear - do not calculate, estimate, or infer numbers.

If the context does not contain the answer, reply exactly:
"That is not stated in the provided context."
"""


# -------------------------------------------------------------- vectorstore

def get_collection(path, name):
    """Open (or create) the persistent Chroma collection."""
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(name=name)


def store_chunks(collection, docs, company, year):
    """Write the chunks into the collection, overwriting any earlier version."""
    collection.upsert(
        documents=[doc.page_content for doc in docs],
        metadatas=[doc.metadata for doc in docs],
        ids=[f"{company}-{year}-{i}".lower() for i in range(len(docs))],
    )
    print(f"Number of documents in the collection: {collection.count()}")


def retrieve(collection, question, n_results=8):
    """Find the chunks most similar to the question."""
    return collection.query(query_texts=[question], n_results=n_results)


# ---------------------------------------------------------------------- rag

def ask(collection, question, n_results=8):
    """Retrieve context, ask the model, return the answer and the chunks used."""
    results = retrieve(collection, question, n_results)

    blocks = []
    for cid, text, meta in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0]
    ):
        blocks.append(f"[{cid} | {meta['company']} {meta['year']}]\n{text}")

    context = "\n\n---\n\n".join(blocks)
    prompt = f"Context:\n\n{context}\n\n---\n\nQuestion: {question}"

    response = openai_client.responses.create(
        model=settings.MODEL,
        max_output_tokens=16000,
        instructions=SYSTEM_PROMPT,
        input=[{"role": "user", "content": prompt}],
    )

    return response.output_text, results["ids"][0]


# --------------------------------------------------------------------- main

def main():
    markdown = load_markdown(settings.PDF_PATH, settings.MD_PATH, settings.PAGES)
    docs = chunk_markdown(markdown, settings.COMPANY, settings.YEAR, settings.SOURCE, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    collection = get_collection(settings.CHROMA_PATH, settings.COLLECTION_NAME)
    store_chunks(collection, docs, settings.COMPANY, settings.YEAR)

    questions = [
        "What were Apple's total net sales in 2024?",
        "What is Apple's 2025 revenue forecast?",
        "What was Tesla's net income?",
    ]

    for question in questions:
        answer, ids = ask(collection, question)
        print(f"\nQ: {question}")
        print(f"   retrieved: {ids}")
        print(f"   A: {answer}")


if __name__ == "__main__":
    main()
