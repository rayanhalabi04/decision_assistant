import os
from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import get_settings


DEFAULT_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """
    Load and cache the embedding model.
    Reuse the same model across calls for speed.
    """
    if model_name is None:
        settings = get_settings()
        model_name = getattr(settings, "rag_embedding_model_name", None)

    if not model_name:
        model_name = os.getenv(
            "RAG_EMBEDDING_MODEL_NAME",
            DEFAULT_EMBEDDING_MODEL_NAME,
        )

    return SentenceTransformer(model_name)


def embed_texts(
    texts: Sequence[str],
    model_name: str | None = None,
) -> np.ndarray:
    """
    Embed multiple texts into normalized vectors.
    Used when indexing ticket documents.
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model(model_name)

    vectors = model.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return vectors.astype(np.float32)


def embed_query(
    query: str,
    model_name: str | None = None,
) -> np.ndarray:
    """
    Embed one query into a single vector.
    Used at search time.
    """
    query = query.strip()

    if not query:
        raise ValueError("Query must not be empty.")

    return embed_texts([query], model_name=model_name)[0]