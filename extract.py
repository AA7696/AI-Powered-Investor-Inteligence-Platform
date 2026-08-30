"""Entry point 3: pull KPIs out of the indexed filing and store them."""

from config import settings
from database.metrics_db import (
    create_table,
    get_all_metrics,
    get_connection,
    save_metrics,
)
from llm.openai_client import get_client
from rag.extraction import extract_metrics
from vectorstore.chroma_store import get_collection


def main():
    collection = get_collection(settings.CHROMA_PATH, settings.COLLECTION_NAME)
    llm_client = get_client()

    metrics = extract_metrics(
        collection, llm_client, settings.MODEL, settings.COMPANY, settings.YEAR
    )
    print("Extracted:", metrics)

    conn = get_connection(settings.DB_PATH)
    create_table(conn)
    save_metrics(conn, settings.COMPANY, settings.YEAR, metrics)

    print("\nStored rows:")
    for row in get_all_metrics(conn):
        print(" ", row)

    conn.close()


if __name__ == "__main__":
    main()
