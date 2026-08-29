# Milestone 2: PDF -> markdown -> chunks with metadata

from pathlib import Path

import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "data/raw_pdfs/2024_Apple.pdf"
MD_PATH = "data/markdown/2024_Apple.md"
PAGES = list(range(13, 23))  # the financial statements section


# --- Step 2: convert once, then reuse the saved markdown ---
md_file = Path(MD_PATH)

if md_file.exists():
    markdown = md_file.read_text(encoding="utf-8")
    print("Loaded markdown from cache")
else:
    markdown = pymupdf4llm.to_markdown(PDF_PATH, pages=PAGES)
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text(markdown, encoding="utf-8")
    print("Converted the PDF and saved the markdown")


# --- Steps 3 and 5: split into chunks, each with its own metadata ---
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

docs = splitter.create_documents(
    [markdown],
    metadatas=[{"company": "Apple", "year": 2024, "source": "2024_Apple.pdf"}],
)

print(f"Number of chunks: {len(docs)}")
print(f"Metadata of chunk 5: {docs[5].metadata}")


# --- Step 6: what happened to the income statement table? ---
for i, doc in enumerate(docs):
    if "Total net sales" in doc.page_content:
        print(f"\n----- chunk {i} -----")
        print(doc.page_content)
        break
