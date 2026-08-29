
from pathlib import Path
import os
import openai
from dotenv import load_dotenv
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter
import chromadb

PDF_PATH = "data/raw_pdfs/2024_Apple.pdf"
MD_PATH = "data/markdown/2024_Apple.md"
PAGES = list(range(13, 23))  # the financial statements section

load_dotenv()

if "OPENAI_API_KEY" not in os.environ:
    raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")

openai.api_key = os.getenv("OPENAI_API_KEY")

openai_client = openai.OpenAI(api_key=openai.api_key)
model = "gpt-4o"


md_file = Path(MD_PATH)

if md_file.exists():
    markdown = md_file.read_text(encoding="utf-8")
    print("Loaded markdown from cache")
else:
    markdown = pymupdf4llm.to_markdown(PDF_PATH, pages=PAGES)
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text(markdown, encoding="utf-8")
    print("Converted the PDF and saved the markdown")


splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "section")])

sections = header_splitter.split_text(markdown)

docs = splitter.split_documents(sections)

print(f"Section count: {len(sections)}")
print(f"Document count: {len(docs)}")

# Prepend context to each chunk so that the model has a better chance of answering questions correctly.
COMPANY = "Apple"
YEAR = 2024
SOURCE = "2024_Apple.pdf"

for doc in docs:
    # headings come through as "**CONSOLIDATED STATEMENTS OF OPERATIONS**"
    section = doc.metadata.get("section", "").replace("*", "").strip()

    context_line = f"{COMPANY} Inc. {YEAR} Form 10-K - {section}"
    doc.page_content = f"{context_line}\n\n{doc.page_content}"

    doc.metadata["company"] = COMPANY
    doc.metadata["year"] = YEAR
    doc.metadata["source"] = SOURCE

print(docs[10].page_content[:200])


client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_or_create_collection(name="filings")

# FIX 1: upsert() overwrites a row that already has this id, so re-running the
#        script updates it. add() would silently keep the old text instead.
# FIX 2: the id includes company and year, so Microsoft can never overwrite Apple.
collection.upsert(
    documents=[doc.page_content for doc in docs],
    metadatas=[doc.metadata for doc in docs],
    ids=[f"apple-2024-{i}" for i in range(len(docs))],
)

print(f"Number of documents in the collection: {collection.count()}")


SYSTEM_PROMPT = """You are a financial analyst assistant.

Answer using ONLY the context provided by the user. Quote figures exactly as
they appear - do not calculate, estimate, or infer numbers.

If the context does not contain the answer, reply exactly:
"That is not stated in the provided context."
"""

# Ask function


def ask(question, n_results=8):
    results = collection.query(query_texts=[question], n_results=n_results)

    blocks = []
    for cid, text, meta in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0]
    ):
        blocks.append(f"[{cid} | {meta['company']} {meta['year']}]\n{text}")

    context = "\n\n---\n\n".join(blocks)
    prompt = f"Context:\n\n{context}\n\n---\n\nQuestion: {question}"

    response = openai_client.responses.create(
    model=model,
    max_output_tokens=16000,
    instructions=SYSTEM_PROMPT,   # system prompt goes here
    input=[{"role": "user", "content": prompt}],
)

    answer = response.output_text
    return answer, results["ids"][0]


for q in [
    "What were Apple's total net sales in 2024?",
    "What is Apple's 2025 revenue forecast?",
    "What was Tesla's net income?",
]:
    answer, ids = ask(q)
    print(f"\nQ: {q}")
    print(f"   retrieved: {ids}")
    print(f"   A: {answer}")

