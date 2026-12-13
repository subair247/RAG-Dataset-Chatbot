import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

class EmbeddingModel:
    """Wrapper around SentenceTransformer to ensure consistent embeddings for docs and queries."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, documents: list[dict]) -> np.ndarray:
        """Generate normalized float32 embeddings for a list of prepared document dicts."""
        texts = [doc["text"] for doc in documents]
        if not texts:
            raise ValueError("No documents provided for embedding generation.")
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 embedding for a single user question."""
        query = query.strip()
        if not query:
            raise ValueError("Query text cannot be empty.")
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype=np.float32)

if __name__ == "__main__":
    from data_loader import load_dataset
    from preprocessing import prepare_documents

    df, _ = load_dataset("data/intents.json")
    docs = prepare_documents(df)

    embedder = EmbeddingModel()
    doc_embeddings = embedder.embed_documents(docs)
    query_embedding = embedder.embed_query("What courses are offered?")

    print(f"Model loaded: {embedder.model_name}")
    print(f"Document embeddings shape: {doc_embeddings.shape}")
    print(f"Query embedding shape: {query_embedding.shape}")