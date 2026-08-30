"""Entry point 1: put a document into the vector store. Run once per document."""

from config import settings
from ingestion.chunker import chunk_markdown
from ingestion.pdf_to_markdown import load_markdown
from vectorstore.chroma_store import get_collection, upsert_chunks


def main():
    markdown = load_markdown(settings.PDF_PATH, settings.MD_PATH, settings.PAGES)

    docs = chunk_markdown(
        markdown,
        settings.COMPANY,
        settings.YEAR,
        settings.SOURCE,
        settings.CHUNK_SIZE,
        settings.CHUNK_OVERLAP,
    )

    collection = get_collection(settings.CHROMA_PATH, settings.COLLECTION_NAME)
    upsert_chunks(collection, docs, settings.COMPANY, settings.YEAR)


if __name__ == "__main__":
    main()
