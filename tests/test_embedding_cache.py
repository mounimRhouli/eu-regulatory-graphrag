import tempfile
import unittest
from types import SimpleNamespace

from graphrag_engine.common.settings import Settings
from graphrag_engine.retrieval.embedding_cache import embed_catalog


class Provider:
    def __init__(self): self.calls = []
    def describe(self): return {"provider": "test", "model": "v1"}
    def embed_text(self, text):
        self.calls.append(text)
        return [float(len(text)), 1.0]


class EmbeddingCacheTests(unittest.TestCase):
    def test_opt_in_cache_invalidation_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = Settings(data_dir=temp, embedding_cache_revision="model-sha-1")
            provider = Provider()
            chunks = {"a": SimpleNamespace(text="first")}
            original = embed_catalog(chunks, provider, settings)
            self.assertEqual(original, embed_catalog(chunks, provider, settings))
            self.assertEqual(provider.calls, ["first"])
            chunks["a"].text = "changed"
            embed_catalog(chunks, provider, settings)
            settings.embedding_cache_revision = "model-sha-2"
            embed_catalog(chunks, provider, settings)
            self.assertEqual(provider.calls, ["first", "changed", "changed"])
            for path in settings.cache_data_path.rglob("*.json"): path.write_text("invalid")
            embed_catalog(chunks, provider, settings)
            self.assertEqual(len(provider.calls), 4)

    def test_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = Settings(data_dir=temp)
            provider = Provider()
            chunks = {"a": SimpleNamespace(text="x")}
            embed_catalog(chunks, provider, settings)
            embed_catalog(chunks, provider, settings)
            self.assertEqual(len(provider.calls), 2)


if __name__ == "__main__": unittest.main()
