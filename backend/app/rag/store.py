import json
import os
from pathlib import Path
from typing import Any

import chromadb

from app.config import get_settings
from app.rag.chunker import chunk_ticket_documents
from app.rag.embedder import embed_texts
from app.rag.loader import TicketDocument, load_ticket_documents


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "tickets_rag"
DEFAULT_UPSERT_BATCH_SIZE = 5000


def resolve_chroma_dir(chroma_dir: str | Path | None = None) -> Path:
    """Resolve the Chroma storage directory."""
    if chroma_dir is not None:
        return Path(chroma_dir).expanduser().resolve()

    settings = get_settings()
    if settings.rag_chroma_dir:
        return Path(settings.rag_chroma_dir).expanduser().resolve()

    env_dir = os.getenv("RAG_CHROMA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    return DEFAULT_CHROMA_DIR.resolve()


def resolve_collection_name(collection_name: str | None = None) -> str:
    """Resolve the Chroma collection name."""
    if collection_name:
        return collection_name

    settings = get_settings()
    if settings.rag_collection_name:
        return settings.rag_collection_name

    env_name = os.getenv("RAG_COLLECTION_NAME")
    if env_name:
        return env_name

    return DEFAULT_COLLECTION_NAME


def get_client(chroma_dir: str | Path | None = None) -> chromadb.ClientAPI:
    """Create a persistent ChromaDB client."""
    resolved_dir = resolve_chroma_dir(chroma_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(resolved_dir))


def get_collection(
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
    create_if_missing: bool = True,
):
    """
    Get or create the ticket collection using cosine distance.
    """
    client = get_client(chroma_dir)
    resolved_collection_name = resolve_collection_name(collection_name)

    if create_if_missing:
        return client.get_or_create_collection(
            name=resolved_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    try:
        return client.get_collection(name=resolved_collection_name)
    except Exception as exc:
        raise FileNotFoundError(
            f"Chroma collection '{resolved_collection_name}' was not found. "
            "Build the store first."
        ) from exc


def build_and_save_ticket_store(
    dataset_path: str | Path | None = None,
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
    model_name: str | None = None,
    text_column: str | None = None,
    id_column: str | None = None,
    reset_collection: bool = True,
) -> tuple[Path, str, int]:
    """
    Load tickets, chunk them, embed them, and store them in ChromaDB.
    """
    documents = load_ticket_documents(
        dataset_path=dataset_path,
        text_column=text_column,
        id_column=id_column,
    )

    chunks = chunk_ticket_documents(documents)
    if not chunks:
        raise ValueError("No ticket documents found to index.")

    embeddings = embed_texts([chunk["text"] for chunk in chunks], model_name=model_name)

    added_count = add_chunks(
        chunks=chunks,
        embeddings=embeddings.tolist(),
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        reset_collection=reset_collection,
    )

    return resolve_chroma_dir(chroma_dir), resolve_collection_name(collection_name), added_count


def add_chunks(
    chunks: list[TicketDocument],
    embeddings: list[list[float]],
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
    reset_collection: bool = False,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
) -> int:
    """
    Store chunks with their embeddings in ChromaDB.
    Uses batching because Chroma has a maximum upsert batch size.
    """
    collection = get_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        create_if_missing=True,
    )

    if reset_collection:
        clear(chroma_dir=chroma_dir, collection_name=collection_name)
        collection = get_collection(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            create_if_missing=True,
        )

    ids = _build_document_ids(chunks)
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [_sanitize_metadata(chunk["metadata"]) for chunk in chunks]

    total = len(chunks)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)

        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    return total


def load_ticket_store(
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
):
    """Load the existing ticket collection."""
    return get_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        create_if_missing=False,
    )


def count(
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> int:
    """Count how many chunks are stored."""
    return get_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        create_if_missing=True,
    ).count()


def clear(
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> None:
    """Delete all chunks by deleting the collection."""
    client = get_client(chroma_dir)
    resolved_collection_name = resolve_collection_name(collection_name)

    try:
        client.delete_collection(name=resolved_collection_name)
    except Exception:
        pass


def _build_document_ids(documents: list[TicketDocument]) -> list[str]:
    """Build unique IDs for stored ticket chunks."""
    ids: list[str] = []
    used_ids: set[str] = set()

    for position, document in enumerate(documents):
        metadata = document.get("metadata", {})
        base_id = str(metadata.get("id", position))
        chunk_index = metadata.get("chunk_index", 0)

        candidate = f"{base_id}_{chunk_index}"
        unique_id = candidate

        suffix = 1
        while unique_id in used_ids:
            unique_id = f"{candidate}_{suffix}"
            suffix += 1

        used_ids.add(unique_id)
        ids.append(unique_id)

    return ids


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert metadata values into Chroma-safe primitive types."""
    cleaned: dict[str, str | int | float | bool] = {}

    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        elif value is None:
            cleaned[key] = ""
        else:
            try:
                cleaned[key] = json.dumps(value, ensure_ascii=False)
            except TypeError:
                cleaned[key] = str(value)

    return cleaned