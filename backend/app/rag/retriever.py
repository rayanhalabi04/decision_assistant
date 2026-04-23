from pathlib import Path
from typing import Any

from app.rag.embedder import embed_query
from app.rag.store import load_ticket_store


def retrieve_similar_tickets(
    query: str,
    top_k: int = 5,
    collection: Any | None = None,
    chroma_dir: str | Path | None = None,
    collection_name: str | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    if collection is None:
        collection = load_ticket_store(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        )

    if collection.count() == 0:
        return []

    query_vector = embed_query(query, model_name=model_name).tolist()
    n_results = min(top_k, collection.count())

    result = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    outputs: list[dict[str, Any]] = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        distance_value = float(distance)
        similarity_score = float(max(0.0, 1.0 - distance_value))
        outputs.append(
            {
                "text": text or "",
                "metadata": metadata or {},
                "distance": distance_value,
                "similarity_score": similarity_score,
            }
        )

    return outputs
