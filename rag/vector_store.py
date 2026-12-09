"""Store report chunks in a local ChromaDB database and search by similarity."""

import chromadb
import streamlit as st

COLLECTION_NAME = "medical_report"


@st.cache_resource
def get_chroma_client() -> chromadb.ClientAPI:
    """Create and cache a local in-memory ChromaDB client."""
    return chromadb.Client()


def _collection_exists(client: chromadb.ClientAPI, name: str) -> bool:
    """Check whether a collection exists across ChromaDB versions."""
    existing = [getattr(col, "name", col) for col in client.list_collections()]
    return name in existing


def store_chunks(chunks: list[str], embeddings: list[list[float]]) -> None:
    """Replace any previous report data and store new chunks with their embeddings."""
    client = get_chroma_client()

    # Delete the existing collection so each new report replaces the old one
    if _collection_exists(client, COLLECTION_NAME):
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(name=COLLECTION_NAME)

    # ChromaDB requires a unique string ID for every stored chunk
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
    )


def search_similar_chunks(query_embedding: list[float], top_k: int = 3) -> list[str]:
    """Return up to `top_k` chunks most similar to the embedded question."""
    client = get_chroma_client()
    if not _collection_exists(client, COLLECTION_NAME):
        return []

    collection = client.get_collection(name=COLLECTION_NAME)
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    # Avoid requesting more results than the number of chunks stored
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
    )

    documents = results.get("documents", [])
    return documents[0] if documents else []


def get_all_chunks() -> list[str]:
    """Return all stored chunks in order (used for whole-report summaries)."""
    client = get_chroma_client()
    if not _collection_exists(client, COLLECTION_NAME):
        return []

    collection = client.get_collection(name=COLLECTION_NAME)
    results = collection.get()
    ids = results.get("ids", [])
    documents = results.get("documents", [])

    # Sort by chunk index so the report reads in original page order
    paired = sorted(
        zip(ids, documents),
        key=lambda item: int(item[0].split("_")[1]),
    )
    return [doc for _, doc in paired]
