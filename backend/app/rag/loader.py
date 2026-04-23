# ============================================================
# Loader — reads the ticket dataset and converts rows into
# retrieval-ready plain text documents
# ============================================================
# DESIGN CHOICE:
#   Our RAG corpus is a ticket dataset, not long PDFs or docs.
#   So each row becomes one plain-text document.
#
# WHY?
#   - keeps retrieval simple
#   - matches the dataset structure
#   - easy to explain in review
#
# SUPPORTED FORMATS:
#   .csv
#   .json
#   .jsonl
#   .parquet
# ============================================================

import json
import os
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from app.config import get_settings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "tickets_rag_30k.csv"

TEXT_COLUMN_CANDIDATES = (
    "document",
    "text",
    "question_clean",
    "question",
    "ticket_text",
    "message",
    "description",
    "body",
)

ID_COLUMN_CANDIDATES = (
    "tweet_id",
    "id",
    "ticket_id",
    "ticketId",
)
class TicketDocument(TypedDict):
    text: str
    metadata: dict[str, Any]


def resolve_dataset_path(dataset_path: str | Path | None = None) -> Path:
    """Resolve the dataset path from argument, config, env, or default."""
    if dataset_path is not None:
        return Path(dataset_path).expanduser().resolve()

    settings = get_settings()
    if settings.rag_dataset_path:
        return Path(settings.rag_dataset_path).expanduser().resolve()

    env_path = os.getenv("RAG_DATASET_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    return DEFAULT_DATASET_PATH.resolve()


def load_ticket_documents(
    dataset_path: str | Path | None = None,
    text_column: str | None = None,
    id_column: str | None = None,
) -> list[TicketDocument]:
    """
    Load the dataset and convert each row into one retrieval document.
    """
    path = resolve_dataset_path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Ticket dataset not found at: {path}. "
            "Pass dataset_path explicitly or configure RAG_DATASET_PATH."
        )

    dataframe = _read_dataset(path)
    return build_ticket_documents(
        dataframe=dataframe,
        source_path=path,
        text_column=text_column,
        id_column=id_column,
    )


def build_ticket_documents(
    dataframe: pd.DataFrame,
    source_path: str | Path,
    text_column: str | None = None,
    id_column: str | None = None,
) -> list[TicketDocument]:
    """
    Convert each dataset row into:
      - text: plain ticket text
      - metadata: row details for traceability
    """
    if dataframe.empty:
        return []

    text_col = _resolve_text_column(dataframe, text_column)
    id_col = _resolve_id_column(dataframe, id_column)

    documents: list[TicketDocument] = []

    for row_index, row in dataframe.iterrows():
        ticket_text = _safe_text(row.get(text_col))
        if not ticket_text:
            continue

        metadata: dict[str, Any] = {
            "id": _resolve_document_id(row, row_index, id_col),
            "row_index": int(row_index) if isinstance(row_index, (int, float)) else str(row_index),
            "source": Path(source_path).name,
            "text_column": text_col,
        }

        for column_name, value in row.items():
            if column_name == text_col or pd.isna(value):
                continue
            metadata[column_name] = _to_jsonable(value)

        documents.append({
            "text": ticket_text,
            "metadata": metadata,
        })

    return documents


def _read_dataset(path: Path) -> pd.DataFrame:
    """Read supported dataset formats into a DataFrame."""
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)

    raise ValueError(
        f"Unsupported dataset extension: {suffix}. "
        "Supported formats: .csv, .jsonl, .json, .parquet."
    )


def _resolve_text_column(dataframe: pd.DataFrame, requested: str | None) -> str:
    """Find the text column explicitly or infer it from common names."""
    if requested:
        if requested not in dataframe.columns:
            raise ValueError(f"text_column='{requested}' not found in dataset.")
        return requested

    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in dataframe.columns:
            return candidate

    object_columns = list(dataframe.select_dtypes(include=["object", "string"]).columns)
    if object_columns:
        return object_columns[0]

    raise ValueError("Could not infer a text column from the dataset.")


def _resolve_id_column(dataframe: pd.DataFrame, requested: str | None) -> str | None:
    """Find the ID column explicitly or infer it from common names."""
    if requested:
        if requested not in dataframe.columns:
            raise ValueError(f"id_column='{requested}' not found in dataset.")
        return requested

    for candidate in ID_COLUMN_CANDIDATES:
        if candidate in dataframe.columns:
            return candidate

    return None


def _resolve_document_id(row: pd.Series, row_index: Any, id_column: str | None) -> str:
    """Use the dataset ID if available, otherwise fall back to row index."""
    if id_column is None:
        return str(row_index)

    raw_id = row.get(id_column)
    if pd.isna(raw_id):
        return str(row_index)

    return str(raw_id)


def _safe_text(value: Any) -> str:
    """Convert a value to safe plain text."""
    if value is None:
        return ""

    if isinstance(value, float) and pd.isna(value):
        return ""

    text = str(value).strip()
    if text.lower() == "nan":
        return ""

    return text


def _to_jsonable(value: Any) -> Any:
    """Convert metadata values into JSON-safe values."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value

    if isinstance(value, (list, dict)):
        return value

    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)