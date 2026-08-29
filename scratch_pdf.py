
from pathlib import Path

import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

PDF_PATH = "data/raw_pdfs/2024_Apple.pdf"
MD_PATH = "data/markdown/2024_Apple.md"
PAGES = list(range(13, 23))  # the financial statements section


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

docs = splitter.create_documents(
    [markdown],
    metadatas=[{"company": "Apple", "year": 2024, "source": "2024_Apple.pdf"}],
)

print(f"Number of chunks: {len(docs)}")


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


# Search the collection
query = "What were Apple's total net sales in 2024?"
results = collection.query(query_texts=[query], n_results=3)

print(f"\nQuery: {query}")

for i, text in enumerate(results["documents"][0]):
    chunk_id = results["ids"][0][i]
    distance = results["distances"][0][i]

    # FIX 3: show the id and distance, not just the text.
    # distance is a distance, so lower means a better match.
    print(f"\nResult {i + 1}:  id={chunk_id}  distance={distance:.3f}")
    print(text[:300])
