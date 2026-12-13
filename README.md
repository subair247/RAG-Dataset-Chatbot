# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, Sentence Transformers, FAISS, Groq/Ollama/Hugging Face, and Streamlit. The chatbot answers user questions strictly from a supplied CSV or JSON dataset and refuses to invent facts when information is unavailable.

---

## Architecture Diagram

```mermaid
flowchart TB
    subgraph L1["1. User Interface Layer (Streamlit)"]
        UI["Streamlit Chat & Evaluation Dashboard (app.py)"]
        UP["CSV / JSON Dataset Uploader"]
        LLM_SEL["LLM Provider & Model Switcher"]
    end

    subgraph L2["2. Data & Embedding Pipeline"]
        DL["Data Loader & Cleaner (src/data_loader.py)"]
        PP["Document Chunker & Record Mapper (src/preprocessing.py)"]
        EMB["Sentence Transformer: all-MiniLM-L6-v2 (src/embeddings.py)"]
    end

    subgraph L3["3. Vector Storage & Retrieval Layer"]
        FAISS[("FAISS IndexFlatIP Vector Store (src/vector_store.py)")]
        RET["Top-K Retriever + Similarity Threshold Filter (src/retriever.py)"]
    end

    subgraph L4["4. Grounding & Generation Layer"]
        CHECK{"Relevant Context >= Threshold?"}
        FALLBACK["Return: 'I could not find this information in the provided dataset.'"]
        LLM["LLM Client: Groq / Ollama / Hugging Face (src/llm.py)"]
        GROUND["Strict Context-Only Prompt + Record Citations"]
    end

    UP --> DL --> PP --> EMB --> FAISS
    UI --> EMB --> RET
    FAISS --> RET --> CHECK
    CHECK -- "No" --> FALLBACK --> UI
    CHECK -- "Yes" --> LLM --> GROUND --> UI
    LLM_SEL --> LLM
```

---

## Key Features

### Core RAG Pipeline
- **Dataset Loading & Cleaning (`src/data_loader.py`):** Reads CSV and JSON datasets (including nested `intents.json` format) using Pandas, strips whitespace, removes missing/empty rows, and drops duplicate records.
- **Document Chunking & Metadata Tracking (`src/preprocessing.py`):** Combines columns into searchable text units, chunks long records with overlap, and preserves original `Record N` identifiers.
- **Semantic Embeddings & FAISS Index (`src/embeddings.py`, `src/vector_store.py`):** Generates normalized `384`-dimensional embeddings with `all-MiniLM-L6-v2` and performs cosine similarity search via FAISS `IndexFlatIP`.
- **Two-Layer Hallucination Prevention (`src/retriever.py`, `src/llm.py`, `src/chatbot.py`):**
  1. Rejects queries below the configurable `similarity_threshold` before calling the LLM.
  2. Prompts the LLM with `temperature=0.0` to answer strictly from the retrieved context or return `"I could not find this information in the provided dataset."`

### Bonus Features Implemented
1. **Retrieved Source Display:** Expandable view under each answer showing the exact dataset rows retrieved.
2. **Similarity Scores:** Displays the cosine similarity score and `PASS` / `BELOW THRESHOLD` status for each retrieved record.
3. **Conversation History:** Maintains full session chat history with a **Clear Chat History** button.
4. **Source Citations:** Extracts and displays `[Record N]` citations supporting each grounded answer.
5. **Custom Dataset Upload:** Supports uploading custom `.csv` or `.json` files directly from the sidebar.
6. **Multiple LLM Options:** Switch between **Groq**, **Ollama**, and **Hugging Face** (plus custom model names) in the sidebar.
7. **Evaluation Dashboard:** Built-in evaluation tab running factual, paraphrased, and out-of-dataset test cases to report pass rate, average similarity scores, and grounding behavior.

---

## Technology Stack

| Component | Technology |
| :--- | :--- |
| **Programming Language** | Python 3.10+ |
| **Dataset Processing** | Pandas |
| **Text Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Vector Database** | FAISS (`faiss-cpu`) |
| **LLM Providers** | Groq (`openai/gpt-oss-20b`), Ollama, Hugging Face |
| **Web Interface** | Streamlit |
| **Environment & Version Control** | `python-dotenv`, Git & GitHub |

---

## Problems Faced & How We Solved Them

| Problem Faced | Root Cause | Solution Implemented |
| :--- | :--- | :--- |
| **Groq `404 model_not_found` for `llama-3.3-70b-versatile`** | Groq restricted `llama-3.3-70b-versatile` to Enterprise access on standard API keys. | Updated the default Groq model in `src/llm.py` to Groq's active open-weight production model `openai/gpt-oss-20b`. |
| **Empty `Source Citations` list despite citations in text** | The LLM occasionally formatted citations with fullwidth brackets (`【Record 12】`) or non-breaking spaces (`[Record\u202f15]`). | Updated the citation regex in `src/chatbot.py` to match both ASCII and fullwidth brackets with flexible whitespace normalization. |
| **Out-of-dataset questions passing similarity threshold** | Queries like *"What is the hostel fee for international students?"* matched `Record 13` (`fees`, score `0.5597`) above the `0.35` threshold. | Enforced Layer 2 strict system prompting so the LLM checks the retrieved facts and still returns the exact fallback refusal when the specific detail is missing. |
| **Paraphrased query missing location in `Top-K = 3`** | *"Where is the campus located?"* matched `Record 30` (`0.4524`) ahead of `Record 14` (`location`). | Exposed a **Top-K Retrieved Records** slider (`1–5`) in the sidebar so users can widen context retrieval when needed. |
| **`uv trampoline failed to canonicalize script path`** | Running `streamlit run app.py` via the `.exe` wrapper failed on Windows OneDrive paths. | Launched Streamlit directly through the virtual environment Python interpreter: `python -m streamlit run app.py`. |
| **Hugging Face `402 Payment Required` when switching providers** | Free-tier Hugging Face Inference credits were exhausted on the account. | Handled API errors gracefully in `src/llm.py` and `app.py` with clear UI error messages while keeping Groq and Ollama available. |

---

## Project Structure

```text
rag-dataset-chatbot/
├── data/
│   └── intents.json
├── screenshots/
│   ├── home.png
│   ├── answered.png
│   ├── paraphrased.png
│   ├── fallback.png
│   ├── sources.png
│   └── evaluation_dashboard.png
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── chatbot.py
├── app.py
├── requirements.txt
├── README.md
├── test_report.md
└── .gitignore
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone (https://github.com/subair247/RAG-Dataset-Chatbot.git)
   cd rag-dataset-chatbot
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Environment Variable Configuration

Create a `.env` file in the project root (never commit this file to GitHub):

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_optional
OLLAMA_BASE_URL=http://localhost:11434
```

> **Note:** **Groq** is configured as the active cloud LLM provider on the live deployment. **Ollama** (local) and **Hugging Face** (requires active Inference credits) can be used when configured in `.env`.

---

## Steps to Run the Application

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## Sample Questions & Expected Behavior

| Type | Question | Expected Behavior |
| :--- | :--- | :--- |
| **Factual** | `What courses are available in this college?` | Retrieves `Record 12` and lists B.E. and postgraduate programmes with `[Record 12]` citation. |
| **Paraphrased** | `Does the institution help students find jobs?` | Retrieves `Record 24` (`placement`) and summarizes placement support and recruiters with `[Record 24]` citation. |
| **Out-of-Dataset** | `What is the weather near the college today?` | Rejected by similarity threshold (`0.3238 < 0.35`); returns `"I could not find this information in the provided dataset."` |

For the full 10-case evaluation results, see [`test_report.md`](test_report.md).

---

## Screenshots

[screenshots/home.png]
[screenshots/answered.png]
[screenshots/paraphrased.png]
[screenshots/fallback.png]
[screenshots/sources.png]
[screenshots/evaluation_dashboard.png]