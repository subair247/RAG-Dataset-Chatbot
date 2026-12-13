import json
from pathlib import Path
import pandas as pd

def _parse_json_data(raw_data):
    """Convert raw JSON (intents format or standard list/dict) into a DataFrame."""
    records = raw_data["intents"] if isinstance(raw_data, dict) and "intents" in raw_data else raw_data

    if isinstance(records, list) and len(records) > 0 and isinstance(records[0], dict):
        if "patterns" in records[0] and "responses" in records[0]:
            rows = []
            for item in records:
                tag = str(item.get("tag", "")).strip()
                patterns = [str(p).strip() for p in item.get("patterns", []) if str(p).strip()]
                responses = [str(r).strip() for r in item.get("responses", []) if str(r).strip()]

                if patterns and responses:
                    rows.append({
                        "Topic": tag,
                        "Question": " | ".join(patterns),
                        "Answer": " ".join(responses),
                    })
            return pd.DataFrame(rows)

        return pd.json_normalize(records)

    if isinstance(raw_data, dict):
        return pd.DataFrame([raw_data])

    raise ValueError("Unsupported JSON structure. Expected a list of records or intents JSON.")

def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean missing/empty values and duplicate records while preserving original data."""
    original_rows = len(df)
    cleaned = df.copy()

    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    for col in cleaned.columns:
        cleaned[col] = cleaned[col].apply(
            lambda x: x.strip() if isinstance(x, str) else x
        )
        cleaned[col] = cleaned[col].replace("", pd.NA)

    cleaned = cleaned.dropna(how="all")

    qa_cols = [c for c in cleaned.columns if c.lower() in {"question", "questions", "answer", "answers"}]
    if qa_cols:
        cleaned = cleaned.dropna(subset=qa_cols)

    cleaned = cleaned.fillna("")
    after_missing = len(cleaned)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    final_rows = len(cleaned)

    report = {
        "original_rows": original_rows,
        "missing_rows_removed": original_rows - after_missing,
        "duplicates_removed": after_missing - final_rows,
        "final_rows": final_rows,
        "columns": list(cleaned.columns),
    }
    return cleaned, report

def load_dataset(file_source, file_name: str | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Load and clean a CSV or JSON dataset.
    `file_source` can be a file path (str/Path) or a Streamlit UploadedFile object.
    """
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        ext = path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(path)
        elif ext == ".json":
            with open(path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            df = _parse_json_data(raw_data)
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Please provide a CSV or JSON file.")
    else:
        name = (file_name or getattr(file_source, "name", "")).lower()
        if name.endswith(".csv"):
            df = pd.read_csv(file_source)
        elif name.endswith(".json"):
            raw_data = json.load(file_source)
            df = _parse_json_data(raw_data)
        else:
            raise ValueError("Unsupported uploaded file. Please upload a .csv or .json file.")

    return clean_dataframe(df)

if __name__ == "__main__":
    df, stats = load_dataset("data/intents.json")
    print("Cleaning Report:", stats)
    print("\nFirst 5 cleaned records:")
    print(df.head())