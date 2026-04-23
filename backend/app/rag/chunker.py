# ============================================================
# Chunker — prepares ticket documents for retrieval
# ============================================================
# DESIGN CHOICE:
# Each support example is already short.
# One row = one chunk.
#
# Works with:
# - text
# - document
# ============================================================

from copy import deepcopy
from typing import Sequence

from app.rag.loader import TicketDocument


def chunk_text(text: str) -> list[str]:
    """
    Normalize text and return one chunk.
    """
    normalized = " ".join(str(text).split()).strip()

    if not normalized:
        return []

    return [normalized]


def chunk_ticket_documents(
    documents: Sequence[TicketDocument],
) -> list[TicketDocument]:
    """
    Convert documents into chunked documents.

    Each returned item contains:
    - text
    - metadata
    """
    chunked_documents: list[TicketDocument] = []

    for document in documents:
        # support both old and new loaders
        source_text = document.get("text") or document.get("document") or ""

        chunks = chunk_text(source_text)

        for chunk_index, chunk in enumerate(chunks):
            metadata = deepcopy(document["metadata"])
            metadata["chunk_index"] = chunk_index

            chunked_documents.append({
                "text": chunk,
                "metadata": metadata,
            })

    return chunked_documents