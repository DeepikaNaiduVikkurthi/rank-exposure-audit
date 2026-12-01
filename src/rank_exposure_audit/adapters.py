"""Optional BERT, Sentence-Transformers, and PyTorch two-tower scoring adapters.

Every adapter validates all input contracts BEFORE importing optional heavy
libraries so no-extras CI jobs fail fast on invalid inputs instead of raising
ModuleNotFoundError before validation runs.
"""

from __future__ import annotations

from typing import Any


class AdapterValidationError(ValueError):
    """Raised when an optional model adapter receives invalid inputs."""


def score_pairs_with_bert_reranker(
    query_text: str,
    item_texts: list[str],
    *,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> list[float]:
    """Validate query/item texts BEFORE importing optional transformers/torch."""
    if not query_text.strip():
        raise AdapterValidationError("query_text must be non-empty")
    if not item_texts:
        raise AdapterValidationError("item_texts must contain at least one item")
    if any(not isinstance(t, str) or not t.strip() for t in item_texts):
        raise AdapterValidationError("every item_text must be a non-empty string")
    if not model_name.strip():
        raise AdapterValidationError("model_name must be non-empty")

    import torch  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    encoded = tokenizer(
        [query_text] * len(item_texts),
        item_texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**encoded).logits
    return [float(x) for x in logits.squeeze(-1).tolist()]


def encode_items_with_sentence_transformers(
    item_texts: list[str],
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[tuple[float, ...]]:
    """Validate item texts BEFORE importing optional sentence_transformers."""
    if not item_texts:
        raise AdapterValidationError("item_texts must be non-empty")
    if any(not isinstance(t, str) or not t.strip() for t in item_texts):
        raise AdapterValidationError("every item_text must be a non-empty string")
    if not model_name.strip():
        raise AdapterValidationError("model_name must be non-empty")

    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    model = SentenceTransformer(model_name)
    vecs = model.encode(item_texts, normalize_embeddings=True)
    return [tuple(float(v) for v in row) for row in vecs]


def score_two_tower_pytorch(
    user_vec: list[float],
    item_matrix: list[list[float]],
) -> list[float]:
    """Validate embedding shapes BEFORE importing optional torch."""
    if not user_vec:
        raise AdapterValidationError("user_vec must be non-empty")
    if not item_matrix:
        raise AdapterValidationError("item_matrix must be non-empty")
    dim = len(user_vec)
    if any(len(row) != dim for row in item_matrix):
        raise AdapterValidationError("all item vectors must match user_vec dimension")

    import torch  # type: ignore[import-not-found]

    u: Any = torch.tensor(user_vec, dtype=torch.float32)
    m: Any = torch.tensor(item_matrix, dtype=torch.float32)
    scores = torch.matmul(m, u)
    return [float(x) for x in scores.tolist()]
