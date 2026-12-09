"""Load the local sentence-transformers model and create text embeddings."""

import streamlit as st
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load and cache the embedding model so it is initialized only once."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """Convert a list of text chunks into embedding vectors."""
    model = load_embedding_model()
    # Convert the NumPy array output to plain Python lists for ChromaDB
    embeddings = model.encode(texts)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Convert a user's question into a single embedding vector."""
    model = load_embedding_model()
    embedding = model.encode(query)
    return embedding.tolist()
