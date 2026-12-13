import re
from data_loader import load_dataset
from preprocessing import prepare_documents
from embeddings import EmbeddingModel
from vector_store import FAISSVectorStore
from retriever import Retriever
from llm import LLMClient, FALLBACK_RESPONSE

class RAGChatbot:
    """End-to-end RAG chatbot orchestrating dataset loading, FAISS retrieval, and grounded LLM generation."""

    def __init__(
        self,
        dataset_source="data/intents.json",
        file_name: str | None = None,
        provider: str = "Groq",
        model_name: str | None = None,
        top_k: int = 3,
        similarity_threshold: float = 0.35,
        embedding_model: EmbeddingModel | None = None,
    ):
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.embedding_model = embedding_model or EmbeddingModel()
        self.llm = LLMClient(provider=provider, model_name=model_name)

        self.df, self.cleaning_report = load_dataset(dataset_source, file_name=file_name)
        self.documents = prepare_documents(self.df)

        doc_embeddings = self.embedding_model.embed_documents(self.documents)
        self.vector_store = FAISSVectorStore()
        self.vector_store.build(doc_embeddings, self.documents)

        self.retriever = Retriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            top_k=self.top_k,
            similarity_threshold=self.similarity_threshold,
        )

    def set_llm(self, provider: str, model_name: str | None = None) -> None:
        """Switch LLM provider/model without rebuilding embeddings or the FAISS index."""
        self.llm = LLMClient(provider=provider, model_name=model_name)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> dict:
        """Retrieve relevant dataset records and generate a strictly grounded answer."""
        retrieval = self.retriever.retrieve(
            query=question,
            top_k=top_k if top_k is not None else self.top_k,
            similarity_threshold=(
                similarity_threshold
                if similarity_threshold is not None
                else self.similarity_threshold
            ),
        )

        if not retrieval["has_relevant_context"]:
            return {
                "question": question,
                "answer": FALLBACK_RESPONSE,
                "used_fallback": True,
                "citations": [],
                "sources": [],
                "all_retrieved": retrieval["all_results"],
                "provider": self.llm.provider,
                "model_name": self.llm.model_name,
            }

        relevant_docs = retrieval["relevant_results"]
        answer = self.llm.generate_answer(question, relevant_docs)
        used_fallback = FALLBACK_RESPONSE.lower() in answer.lower()

        citations = []
        if not used_fallback:
            found = re.findall(r"[\[【]\s*(Record\s+\d+)\s*[\]】]", answer)
            for c in found:
                normalized = re.sub(r"\s+", " ", c)
                if normalized not in citations:
                    citations.append(normalized)

        return {
            "question": question,
            "answer": answer,
            "used_fallback": used_fallback,
            "citations": citations,
            "sources": relevant_docs,
            "all_retrieved": retrieval["all_results"],
            "provider": self.llm.provider,
            "model_name": self.llm.model_name,
        }

if __name__ == "__main__":
    bot = RAGChatbot(dataset_source="data/intents.json", provider="Groq")

    test_questions = [
        ("Factual", "What courses are available in this college?"),
        ("Paraphrased", "Does the college provide accommodation for students?"),
        ("Out-of-Dataset", "What is the weather near the college today?"),
    ]

    for label, q in test_questions:
        res = bot.ask(q)
        print(f"\n[{label}] Q: {q}")
        print(f"Answer: {res['answer']}")
        print(f"Fallback triggered: {res['used_fallback']} | Citations: {res['citations']}")
        if res["sources"]:
            print("Top retrieved sources:")
            for s in res["sources"]:
                print(f"  - {s['doc_id']} (Topic: {s['source_row'].get('Topic')}, Score: {s['similarity_score']})")