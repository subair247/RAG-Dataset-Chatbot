import os
import requests
from dotenv import load_dotenv
from groq import Groq
from huggingface_hub import InferenceClient

load_dotenv()

FALLBACK_RESPONSE = "I could not find this information in the provided dataset."

SUPPORTED_PROVIDERS = {
    "Groq": "openai/gpt-oss-20b",
    "Ollama": "llama3.2",
    "Hugging Face": "meta-llama/Llama-3.1-8B-Instruct",
}

SYSTEM_PROMPT = (
    "You are a strict dataset-grounded assistant.\n"
    "Answer using only the retrieved context. "
    f'If the context does not contain the answer, say: "{FALLBACK_RESPONSE}" '
    "Do not invent facts.\n"
    "Rules:\n"
    "1. Do not use general knowledge or outside assumptions.\n"
    "2. Do not invent missing details.\n"
    "3. When answering from the context, cite the supporting record ID(s) in square brackets, "
    "for example [Record 12].\n"
    "4. Keep the answer clear, accurate, and concise."
)

def format_context(retrieved_docs: list[dict]) -> str:
    """Format retrieved dataset records with their record IDs for the LLM prompt."""
    blocks = []
    for doc in retrieved_docs:
        blocks.append(f"[{doc['record_id']}] {doc['text']}")
    return "\n\n".join(blocks)

def build_user_prompt(question: str, retrieved_docs: list[dict]) -> str:
    """Build the grounded user prompt containing only retrieved context and the question."""
    context_text = format_context(retrieved_docs)
    return (
        f"Retrieved Context:\n{context_text}\n\n"
        f"User Question:\n{question}\n\n"
        "Answer strictly from the Retrieved Context above."
    )

class LLMClient:
    """Unified LLM wrapper supporting Groq, Ollama, and Hugging Face."""

    def __init__(self, provider: str = "Groq", model_name: str | None = None):
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{provider}'. Choose from: {list(SUPPORTED_PROVIDERS.keys())}"
            )
        self.provider = provider
        self.model_name = model_name or SUPPORTED_PROVIDERS[provider]

    def generate_answer(self, question: str, retrieved_docs: list[dict]) -> str:
        """Send only retrieved context + question to the selected LLM provider."""
        if not retrieved_docs:
            return FALLBACK_RESPONSE

        user_prompt = build_user_prompt(question, retrieved_docs)

        if self.provider == "Groq":
            return self._call_groq(user_prompt)
        if self.provider == "Ollama":
            return self._call_ollama(user_prompt)
        if self.provider == "Hugging Face":
            return self._call_huggingface(user_prompt)

        raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_groq(self, user_prompt: str) -> str:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

        try:
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            raise RuntimeError(f"Groq API error: {exc}") from exc

    def _call_ollama(self, user_prompt: str) -> str:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        try:
            resp = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Ollama error (is Ollama running at {base_url} with model '{self.model_name}'?): {exc}"
            ) from exc

    def _call_huggingface(self, user_prompt: str) -> str:
        token = os.getenv("HF_TOKEN", "").strip()
        if not token or token == "your_huggingface_token_optional":
            raise RuntimeError("HF_TOKEN is not set. Add it to your .env file.")

        try:
            client = InferenceClient(model=self.model_name, token=token)
            response = client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            raise RuntimeError(f"Hugging Face API error: {exc}") from exc

if __name__ == "__main__":
    sample_docs = [
        {
            "record_id": "Record 12",
            "text": "Topic: course Question: What courses are available? Answer: The college offers B.E in Computer, Electrical, E&TC, IT, Mechanical, AI, plus MBA and ME.",
        }
    ]

    llm = LLMClient(provider="Groq")
    print("Supported Q:", llm.generate_answer("Which courses does the college offer?", sample_docs))
    print("Unsupported Q:", llm.generate_answer("What is the hostel fee for international students?", sample_docs))