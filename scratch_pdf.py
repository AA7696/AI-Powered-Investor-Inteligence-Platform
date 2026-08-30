
from config import settings
from ingestion.pdf_to_markdown import load_markdown
from ingestion.chunker import chunk_markdown
from vectorstore.chroma_store import get_collection, upsert_chunks
from llm.openai_client import get_client
from rag.qa import ask



# --------------------------------------------------------------------- main

def main():
    markdown = load_markdown(settings.PDF_PATH, settings.MD_PATH, settings.PAGES)
    docs = chunk_markdown(markdown, settings.COMPANY, settings.YEAR, settings.SOURCE, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    collection = get_collection(settings.CHROMA_PATH, settings.COLLECTION_NAME)
    upsert_chunks(collection, docs, settings.COMPANY, settings.YEAR)

    llm_client = get_client()

    questions = [
        "What were Apple's total net sales in 2024?",
        "What is Apple's 2025 revenue forecast?",
        "What was Tesla's net income?",
    ]

    for question in questions:
        answer, ids = ask(collection=collection, llm_client=llm_client, model=settings.MODEL, question=question)
        print(f"\nQ: {question}")
        print(f"   retrieved: {ids}")
        print(f"   A: {answer}")


if __name__ == "__main__":
    main()
