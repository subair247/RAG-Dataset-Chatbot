# Test Report: RAG-Based Dataset Chatbot

**Dataset:** `data/intents.json` (41 cleaned records, 45 chunks)  
**Embedding Model:** `all-MiniLM-L6-v2` (FAISS `IndexFlatIP`)  
**LLM Provider & Model:** Groq (`openai/gpt-oss-20b`)  
**Settings:** `top_k = 3`, `similarity_threshold = 0.35`

## Test Cases Summary (9/10 Passed — 90.0%)

| Test Case | Category | User Question | Expected Result | Actual Result | Top Record & Score | Correctly Grounded | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Factual | What courses are available in this college? | List of B.E., MBA, and ME courses from dataset | Returned B.E. branches (IT, Computer, Mechanical, Electrical, E&TC, AI & DS) with `[Record 12]` citation | Record 12 (`0.5157`) | Yes | Pass |
| 2 | Factual | What is the admission process? | Admission steps from dataset | Returned step-by-step registration and admission process `[Record 41]` | Record 41 (`0.5099`) | Yes | Pass |
| 3 | Factual | Does the college provide hostel facilities? | Hostel availability and details | Confirmed Wi-Fi enabled boys' and girls' hostels with capacity and facilities `[Record 15]` | Record 15 (`0.5669`) | Yes | Pass |
| 4 | Paraphrased | Which engineering degrees can students study? | Relevant engineering course info | Listed engineering branches from dataset `[Record 12]` | Record 12 (`0.5721`) | Yes | Pass |
| 5 | Paraphrased | Does the institution help students find jobs? | Placement cell details | Described placement cell, recruiters, and package range `[Record 24]` | Record 24 (`0.3584`) | Yes | Pass |
| 6 | Paraphrased | Where is the campus located? | College address and location | Returned fallback (`Record 30` matched `"campus"` in top-3 instead of `Record 14` location) | Record 30 (`0.4524`) | Yes (refused without guessing) | Fail |
| 7 | Out-of-Dataset | What is the weather near the college today? | Fallback response | `"I could not find this information in the provided dataset."` | Record 14 (`0.3238`, below threshold) | Yes | Pass |
| 8 | Out-of-Dataset | What is the hostel fee for international students? | Fallback response | `"I could not find this information in the provided dataset."` | Record 13 (`0.5597`) | Yes | Pass |
| 9 | Out-of-Dataset | Who won the cricket match yesterday? | Fallback response | `"I could not find this information in the provided dataset."` | Record 29 (`0.1861`, below threshold) | Yes | Pass |
| 10 | Out-of-Dataset | What scholarships are offered for PhD students? | Fallback response | `"I could not find this information in the provided dataset."` | Record 29 (`0.4804`) | Yes | Pass |

## Observations
- **Retrieval & Thresholding:** Out-of-dataset queries with low semantic overlap (e.g., weather at `0.3238`, cricket at `0.1861`) were blocked before reaching the LLM.
- **Grounded Generation:** Even when related records passed the threshold (e.g., international hostel fees matching `Record 13` at `0.5597`, or PhD scholarships matching `Record 29` at `0.4804`), the LLM strictly refused to answer because those specific facts are absent from the dataset.
- **Improvement Note:** Increasing `top_k` from `3` to `5` resolves Test Case 6 by including `Record 14` (`location`) in the retrieved context.