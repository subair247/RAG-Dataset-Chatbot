import pandas as pd

def _chunk_text(text: str, max_words: int = 150, overlap_words: int = 25) -> list[str]:
    """Split long text into smaller word-based chunks; keep short text as a single chunk."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + max_words])
        chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks

def prepare_documents(
    df: pd.DataFrame,
    max_words: int = 150,
    overlap_words: int = 25,
) -> list[dict]:
    """
    Convert each DataFrame row into one or more searchable document dicts.
    Each document preserves its original record reference for source display & citations.
    """
    documents = []

    for idx, row in df.iterrows():
        record_id = f"Record {idx + 1}"

        parts = []
        row_dict = {}
        for col in df.columns:
            val = str(row[col]).strip()
            if val:
                parts.append(f"{col}: {val}")
                row_dict[col] = val

        if not parts:
            continue

        full_text = " ".join(parts)
        chunks = _chunk_text(full_text, max_words=max_words, overlap_words=overlap_words)

        for chunk_idx, chunk_text in enumerate(chunks):
            documents.append({
                "doc_id": f"{record_id}" if len(chunks) == 1 else f"{record_id} (Chunk {chunk_idx + 1})",
                "record_id": record_id,
                "row_index": int(idx),
                "chunk_index": chunk_idx,
                "text": chunk_text,
                "source_row": row_dict,
            })

    return documents

if __name__ == "__main__":
    from data_loader import load_dataset

    df, _ = load_dataset("data/intents.json")
    docs = prepare_documents(df)
    print(f"Total searchable documents/chunks created: {len(docs)}")
    print("\nSample document (Record 5):")
    for k, v in docs[4].items():
        print(f"  {k}: {v}")