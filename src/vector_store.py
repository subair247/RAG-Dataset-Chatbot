import json
from pathlib import Path
import faiss
import numpy as np

class FAISSVectorStore:
    """FAISS vector store using normalized inner-product (cosine) similarity."""

    def __init__(self):
        self.index = None
        self.documents: list[dict] = []
        self.dimension: int | None = None

    def build(self, embeddings: np.ndarray, documents: list[dict]) -> None:
        """Build the FAISS index from document embeddings and store document metadata."""
        if len(embeddings) != len(documents):
            raise ValueError("Number of embeddings must match number of documents.")
        if len(documents) == 0:
            raise ValueError("Cannot build vector store with zero documents.")

        embeddings = np.asarray(embeddings, dtype=np.float32)
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self.documents = documents

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        """Return top-k most similar documents along with their cosine similarity scores."""
        if self.index is None:
            raise RuntimeError("Vector store index has not been built or loaded.")

        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError(
                f"Query dimension ({query_embedding.shape[1]}) does not match index dimension ({self.dimension})."
            )

        k = min(top_k, len(self.documents))
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = self.documents[idx]
            results.append({
                "doc_id": doc["doc_id"],
                "record_id": doc["record_id"],
                "row_index": doc["row_index"],
                "text": doc["text"],
                "source_row": doc["source_row"],
                "similarity_score": round(float(score), 4),
            })
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and document metadata to disk."""
        if self.index is None:
            raise RuntimeError("No index to save.")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "faiss.index"))
        with open(path / "documents.json", "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

    def load(self, directory: str | Path) -> None:
        """Load a previously saved FAISS index and document metadata from disk."""
        path = Path(directory)
        index_path = path / "faiss.index"
        docs_path = path / "documents.json"
        if not index_path.exists() or not docs_path.exists():
            raise FileNotFoundError(f"Saved vector store not found in {path}")

        self.index = faiss.read_index(str(index_path))
        self.dimension = self.index.d
        with open(docs_path, "r", encoding="utf-8") as f:
            self.documents = json.load(f)

if __name__ == "__main__":
    from data_loader import load_dataset
    from preprocessing import prepare_documents
    from embeddings import EmbeddingModel

    df, _ = load_dataset("data/intents.json")
    docs = prepare_documents(df)

    embedder = EmbeddingModel()
    doc_embeddings = embedder.embed_documents(docs)

    store = FAISSVectorStore()
    store.build(doc_embeddings, docs)

    query = "What courses are available in this college?"
    q_emb = embedder.embed_query(query)
    hits = store.search(q_emb, top_k=3)

    print(f"Index built with {store.index.ntotal} vectors (dim={store.dimension}).")
    print(f"\nTop-3 matches for: '{query}'")
    for h in hits:
        print(f"  - {h['doc_id']} | Topic: {h['source_row'].get('Topic')} | Score: {h['similarity_score']}")