import sys
from pathlib import Path
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from embeddings import EmbeddingModel
from chatbot import RAGChatbot
from llm import SUPPORTED_PROVIDERS

DEFAULT_DATASET_PATH = "data/intents.json"

st.set_page_config(
    page_title="RAG-Based Dataset Chatbot",
    page_icon="🤖",
    layout="wide",
)

@st.cache_resource
def get_embedding_model() -> EmbeddingModel:
    """Load the SentenceTransformer model once and reuse across sessions."""
    return EmbeddingModel()

def build_chatbot(
    dataset_source,
    file_name: str | None,
    provider: str,
    model_name: str,
    top_k: int,
    similarity_threshold: float,
) -> RAGChatbot:
    embedder = get_embedding_model()
    return RAGChatbot(
        dataset_source=dataset_source,
        file_name=file_name,
        provider=provider,
        model_name=model_name,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        embedding_model=embedder,
    )

def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "dataset_key" not in st.session_state:
        st.session_state.dataset_key = "default::data/intents.json"
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = build_chatbot(
            dataset_source=DEFAULT_DATASET_PATH,
            file_name="intents.json",
            provider="Groq",
            model_name=SUPPORTED_PROVIDERS["Groq"],
            top_k=3,
            similarity_threshold=0.35,
        )
    if "eval_results" not in st.session_state:
        st.session_state.eval_results = None

init_session_state()

with st.sidebar:
    st.header("Configuration")

    #Bonus 5: Upload your own CSV or JSON dataset
    uploaded_file = st.file_uploader(
        "Upload Dataset (CSV or JSON)",
        type=["csv", "json"],
        help="Leave empty to use the default College FAQ dataset (data/intents.json).",
    )

    #Bonus 6: Multiple LLM Options
    provider = st.selectbox(
        "LLM Provider",
        options=list(SUPPORTED_PROVIDERS.keys()),
        index=0,
    )
    model_name = st.text_input(
        "Model Name",
        value=SUPPORTED_PROVIDERS[provider],
        help="Default open-weight model for the selected provider.",
    )

    top_k = st.slider("Top-K Retrieved Records", min_value=1, max_value=5, value=3)
    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.10,
        max_value=0.80,
        value=0.35,
        step=0.05,
        help="Queries scoring below this threshold trigger the out-of-dataset fallback.",
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if uploaded_file is not None:
    current_dataset_key = f"upload::{uploaded_file.name}::{uploaded_file.size}"
else:
    current_dataset_key = f"default::{DEFAULT_DATASET_PATH}"

try:
    if st.session_state.dataset_key != current_dataset_key:
        with st.spinner("Loading dataset and building FAISS index..."):
            if uploaded_file is not None:
                uploaded_file.seek(0)
                st.session_state.chatbot = build_chatbot(
                    dataset_source=uploaded_file,
                    file_name=uploaded_file.name,
                    provider=provider,
                    model_name=model_name,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                )
            else:
                st.session_state.chatbot = build_chatbot(
                    dataset_source=DEFAULT_DATASET_PATH,
                    file_name="intents.json",
                    provider=provider,
                    model_name=model_name,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                )
            st.session_state.dataset_key = current_dataset_key
            st.session_state.messages = []
            st.session_state.eval_results = None
    else:
        bot = st.session_state.chatbot
        bot.set_llm(provider=provider, model_name=model_name)
        bot.top_k = top_k
        bot.similarity_threshold = similarity_threshold
        bot.retriever.top_k = top_k
        bot.retriever.similarity_threshold = similarity_threshold
except Exception as exc:
    st.error(f"Failed to load dataset or initialize chatbot: {exc}")
    st.stop()

bot: RAGChatbot = st.session_state.chatbot

with st.sidebar:
    st.divider()
    st.subheader("Active Dataset Summary")
    report = bot.cleaning_report
    st.caption(
        f"Rows: **{report['final_rows']}** | Chunks: **{len(bot.documents)}** | "
        f"Missing removed: **{report['missing_rows_removed']}** | "
        f"Duplicates removed: **{report['duplicates_removed']}**"
    )

st.title("RAG-Based Dataset Chatbot")
st.write(
    "Ask questions strictly grounded in the loaded CSV/JSON dataset. "
    "If the answer is not present in the dataset, the chatbot refuses to invent facts."
)

tab_chat, tab_eval = st.tabs(["Chatbot", "Evaluation Dashboard"])

with tab_chat:
    #Bonus 3: Conversation History display
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "meta" in msg:
                meta = msg["meta"]

                #Source Citations
                if meta.get("citations"):
                    st.caption(f"Source Citations: {', '.join(meta['citations'])}")

                #Bonus 1 & 2: Retrieved Source Rows + Similarity Scores
                sources_to_show = meta.get("sources") or meta.get("all_retrieved", [])
                if sources_to_show:
                    with st.expander("Retrieved Source Records & Similarity Scores"):
                        for src in sources_to_show:
                            passed = src["similarity_score"] >= meta.get("threshold", 0.35)
                            badge = "PASS" if passed else "BELOW THRESHOLD"
                            st.markdown(
                                f"**{src['doc_id']}** — Similarity Score: `{src['similarity_score']:.4f}` ({badge})"
                            )
                            st.json(src["source_row"])

    user_question = st.chat_input("Ask a question about the dataset...")

    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant records and generating grounded answer..."):
                try:
                    result = bot.ask(user_question)
                    answer_text = result["answer"]
                    st.markdown(answer_text)

                    if result["citations"]:
                        st.caption(f"Source Citations: {', '.join(result['citations'])}")

                    sources_to_show = result["sources"] or result["all_retrieved"]
                    if sources_to_show:
                        with st.expander("Retrieved Source Records & Similarity Scores"):
                            for src in sources_to_show:
                                passed = src["similarity_score"] >= similarity_threshold
                                badge = "PASS" if passed else "BELOW THRESHOLD"
                                st.markdown(
                                    f"**{src['doc_id']}** — Similarity Score: `{src['similarity_score']:.4f}` ({badge})"
                                )
                                st.json(src["source_row"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer_text,
                        "meta": {
                            "citations": result["citations"],
                            "sources": result["sources"],
                            "all_retrieved": result["all_retrieved"],
                            "threshold": similarity_threshold,
                        },
                    })
                except Exception as exc:
                    error_msg = f"Error generating response: {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })
# Evaluation dashboard
with tab_eval:
    st.subheader("Retrieval Accuracy & Answer Quality Evaluation")
    st.write(
        "Run automated test cases (factual, paraphrased, and out-of-dataset) against the active dataset "
        "to measure retrieval accuracy, similarity scores, and grounded fallback behavior."
    )

    default_eval_cases = [
        {"Question": "What courses are available in this college?", "Type": "Factual", "Should_Answer": True},
        {"Question": "What is the admission process?", "Type": "Factual", "Should_Answer": True},
        {"Question": "Does the college provide hostel facilities?", "Type": "Factual", "Should_Answer": True},
        {"Question": "Which engineering degrees can students study?", "Type": "Paraphrased", "Should_Answer": True},
        {"Question": "Does the institution help students find jobs?", "Type": "Paraphrased", "Should_Answer": True},
        {"Question": "Where is the campus located?", "Type": "Paraphrased", "Should_Answer": True},
        {"Question": "What is the weather near the college today?", "Type": "Out-of-Dataset", "Should_Answer": False},
        {"Question": "What is the hostel fee for international students?", "Type": "Out-of-Dataset", "Should_Answer": False},
        {"Question": "Who won the cricket match yesterday?", "Type": "Out-of-Dataset", "Should_Answer": False},
        {"Question": "What scholarships are offered for PhD students?", "Type": "Out-of-Dataset", "Should_Answer": False},
    ]

    if st.button("Run Evaluation Suite", type="primary"):
        rows = []
        progress = st.progress(0)
        for idx, case in enumerate(default_eval_cases):
            try:
                res = bot.ask(case["Question"])
                top_score = (
                    res["all_retrieved"][0]["similarity_score"]
                    if res["all_retrieved"]
                    else 0.0
                )
                top_record = (
                    res["all_retrieved"][0]["record_id"]
                    if res["all_retrieved"]
                    else "None"
                )
                answered = not res["used_fallback"]
                passed = answered == case["Should_Answer"]
                rows.append({
                    "Type": case["Type"],
                    "Question": case["Question"],
                    "Expected": "Grounded Answer" if case["Should_Answer"] else "Fallback Refusal",
                    "Top Record": top_record,
                    "Top Similarity": top_score,
                    "Citations": ", ".join(res["citations"]) if res["citations"] else "-",
                    "Actual Answer": res["answer"],
                    "Status": "Pass" if passed else "Fail",
                })
            except Exception as exc:
                rows.append({
                    "Type": case["Type"],
                    "Question": case["Question"],
                    "Expected": "Grounded Answer" if case["Should_Answer"] else "Fallback Refusal",
                    "Top Record": "Error",
                    "Top Similarity": 0.0,
                    "Citations": "-",
                    "Actual Answer": str(exc),
                    "Status": "Fail",
                })
            progress.progress((idx + 1) / len(default_eval_cases))

        st.session_state.eval_results = pd.DataFrame(rows)

    if st.session_state.eval_results is not None:
        eval_df = st.session_state.eval_results
        total = len(eval_df)
        passed_count = int((eval_df["Status"] == "Pass").sum())
        accuracy_pct = round((passed_count / total) * 100, 1) if total else 0.0

        supported_df = eval_df[eval_df["Expected"] == "Grounded Answer"]
        unsupported_df = eval_df[eval_df["Expected"] == "Fallback Refusal"]

        avg_supported_sim = round(float(supported_df["Top Similarity"].mean()), 4) if len(supported_df) else 0.0
        avg_unsupported_sim = round(float(unsupported_df["Top Similarity"].mean()), 4) if len(unsupported_df) else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall Pass Rate", f"{accuracy_pct}% ({passed_count}/{total})")
        c2.metric("Avg Similarity (In-Dataset)", f"{avg_supported_sim:.4f}")
        c3.metric("Avg Similarity (Out-of-Dataset)", f"{avg_unsupported_sim:.4f}")
        c4.metric("Provider", f"{bot.llm.provider}")

        st.dataframe(eval_df, use_container_width=True)