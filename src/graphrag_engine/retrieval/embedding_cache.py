"""Opt-in persistent embeddings keyed by content and explicitly pinned model identity."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


def _valid_vector(value):
    return (isinstance(value, list) and bool(value)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value))


def embed_catalog(chunks, provider, settings):
    revision = settings.embedding_cache_revision.strip()
    if not revision:
        return {key: provider.embed_text(chunk.text) for key, chunk in chunks.items()}
    # Provider description is hashed rather than persisted; it may contain private endpoint details.
    identity = {"format": 1, "revision": revision, "provider": provider.describe(),
                "dimension_setting": settings.vector_dimension}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    root = settings.cache_data_path / "embeddings" / identity_hash
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    for chunk_id, chunk in chunks.items():
        key = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        path = root / (key + ".json")
        vector = None
        try:
            vector = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if not _valid_vector(vector):
            vector = provider.embed_text(chunk.text)
            if not _valid_vector(vector):
                raise ValueError("Embedding provider returned an invalid vector")
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as out:
                    temp_path = Path(out.name)
                    json.dump(vector, out, allow_nan=False)
                os.replace(temp_path, path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        result[chunk_id] = vector
    return result
