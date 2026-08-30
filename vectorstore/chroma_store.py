"""Everything that talks to the vector database.

At milestone 9 this file gets a sibling, azure_search_store.py, with the
same three function names. Nothing else in the project should need to change.
"""

import chromadb


def get_collection(path, name):
    """Open (or create) the persistent Chroma collection."""
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(name=name)


def upsert_chunks(collection, docs, company, year):
    """Write the chunks in, overwriting any earlier version of the same id."""
    collection.upsert(
        documents=[doc.page_content for doc in docs],
        metadatas=[doc.metadata for doc in docs],
        ids=[f"{company}-{year}-{i}".lower() for i in range(len(docs))],
    )
    print(f"Number of documents in the collection: {collection.count()}")


def search(collection, query, n_results=8, where=None):
    """Find the chunks most similar to the query.

    `where` filters by metadata, e.g. {"company": "Apple"}. Unused today,
    but you will need it as soon as a second company is loaded.
    """
    return collection.query(query_texts=[query], n_results=n_results, where=where)
