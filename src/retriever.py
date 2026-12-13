from embeddings import EmbeddingModel
from vector_store import FAISSVectorStore

class Retriever:
    """Retrieves top-k semantically relevant dataset records and applies a similarity threshold."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FAISSVectorStore,
        top_k: int = 3,
        similarity_threshold: float = 0.35,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> dict:
        """
        Embed the query, search FAISS for top-k records, and filter by similarity threshold.
        Returns a dict with 'relevant_results', 'all_results', and 'has_relevant_context'.
        """
        k = top_k if top_k is not None else self.top_k
        threshold = similarity_threshold if similarity_threshold is not None else self.similarity_threshold

        query_embedding = self.embedding_model.embed_query(query)
        all_results = self.vector_store.search(query_embedding, top_k=k)
        relevant_results = [
            item for item in all_results if item["similarity_score"] >= threshold
        ]

        return {
            "query": query,
            "top_k": k,
            "similarity_threshold": threshold,
            "relevant_results": relevant_results,
            "all_results": all_results,
            "has_relevant_context": len(relevant_results) > 0,
        }

if __name__ == "__main__":
    from data_loader import load_dataset
    from preprocessing import prepare_documents

    df, _ = load_dataset("data/intents.json")
    docs = prepare_documents(df)

    embedder = EmbeddingModel()
    doc_embeddings = embedder.embed_documents(docs)

    store = FAISSVectorStore()
    store.build(doc_embeddings, docs)

    retriever = Retriever(embedder, store, top_k=3, similarity_threshold=0.35)

    test_queries = [
        ("Factual", "What courses are available in this college?"),
        ("Paraphrased", "Which engineering degrees can I study here?"),
        ("Out-of-Dataset", "What is the weather near the college today?"),
    ]

    for label, q in test_queries:
        output = retriever.retrieve(q)
        print(f"\n[{label}] Query: {q}")
        print(f"  Relevant context found: {output['has_relevant_context']}")
        for item in output["all_results"]:
            status = "PASS" if item["similarity_score"] >= output["similarity_threshold"] else "REJECTED"
            print(
                f"  - {item['doc_id']} | Topic: {item['source_row'].get('Topic')} "
                f"| Score: {item['similarity_score']} [{status}]"
            )