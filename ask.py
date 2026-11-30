"""Entry point 2: ask questions about what is already stored. Run any time."""

from config import settings
from llm.openai_client import get_client
from rag.qa import ask
from vectorstore.chroma_store import get_collection

QUESTIONS = [
    "What were Apple's total net sales in 2024?",
    "What is Apple's 2025 revenue forecast?",
    "What was Tesla's net income?",
]


def main():
    collection = get_collection(settings.CHROMA_PATH, settings.COLLECTION_NAME)
    llm_client = get_client()

    for question in QUESTIONS:
        answer, ids = ask(collection, llm_client, settings.MODEL, question)
        print(f"\nQuestion: {question}")
        print(f"   retrieved: {ids}")
        print(f"   A: {answer}")


if __name__ == "__main__":
    main()
