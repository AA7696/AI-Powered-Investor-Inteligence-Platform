"""Milestone 5, step 1: the same program, reorganised into functions."""

from pathlib import Path
import os

import openai
import pymupdf4llm
import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# ----------------------------------------------------------------- settings

PDF_PATH = "data/raw_pdfs/2024_Apple.pdf"
MD_PATH = "data/markdown/2024_Apple.md"
PAGES = list(range(13, 23))  # the financial statements section

COMPANY = "Apple"
YEAR = 2024
SOURCE = "2024_Apple.pdf"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "filings"

MODEL = "gpt-4o"

load_dotenv()

if "OPENAI_API_KEY" not in os.environ:
    raise ValueError(
        "OPENAI_API_KEY not found in environment variables. Please set it in your .env file."
    )

openai_client = openai.OpenAI()

SYSTEM_PROMPT = """You are a financial analyst assistant.

Answer using ONLY the context provided by the user. Quote figures exactly as
they appear - do not calculate, estimate, or infer numbers.

If the context does not contain the answer, reply exactly:
"That is not stated in the provided context."
"""


# ---------------------------------------------------------------- ingestion

def load_markdown(pdf_path, md_path, pages):
    """Convert the PDF to markdown, or read it back if we already did that."""
    md_file = Path(md_path)

    if md_file.exists():
        print("Loaded markdown from cache")
        return md_file.read_text(encoding="utf-8")

    markdown = pymupdf4llm.to_markdown(pdf_path, pages=pages)
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text(markdown, encoding="utf-8")
    print("Converted the PDF and saved the markdown")
    return markdown


def chunk_markdown(markdown, company, year, source):
    """Split the markdown into chunks, each with a context line and metadata."""
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "section")])
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    sections = header_splitter.split_text(markdown)
    docs = char_splitter.split_documents(sections)

    for doc in docs:
        # headings arrive as "**CONSOLIDATED STATEMENTS OF OPERATIONS**"
        section = doc.metadata.get("section", "").replace("*", "").strip()

        context_line = f"{company} Inc. {year} Form 10-K - {section}"
        doc.page_content = f"{context_line}\n\n{doc.page_content}"

        doc.metadata["company"] = company
        doc.metadata["year"] = year
        doc.metadata["source"] = source

    print(f"Section count: {len(sections)}")
    print(f"Document count: {len(docs)}")
    return docs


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
        model=MODEL,
        max_output_tokens=16000,
        instructions=SYSTEM_PROMPT,
        input=[{"role": "user", "content": prompt}],
    )

    return response.output_text, results["ids"][0]


# --------------------------------------------------------------------- main

def main():
    markdown = load_markdown(PDF_PATH, MD_PATH, PAGES)
    docs = chunk_markdown(markdown, COMPANY, YEAR, SOURCE)

    collection = get_collection(CHROMA_PATH, COLLECTION_NAME)
    store_chunks(collection, docs, COMPANY, YEAR)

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
