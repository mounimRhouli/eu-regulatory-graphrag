import tempfile
import unittest
from unittest.mock import patch

from graphrag_engine.common.settings import Settings
from graphrag_engine.runtime import GraphRAGRuntime


class RuntimeCacheTests(unittest.TestCase):
    def test_retriever_is_reused_and_reloaded_when_catalog_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = GraphRAGRuntime(Settings(data_dir=temp, model_backend="heuristic"))
            catalog = runtime.settings.processed_data_path / "graph" / "graph_catalog.json"
            catalog.parent.mkdir(parents=True, exist_ok=True)
            with patch("graphrag_engine.runtime.HybridRetriever") as constructor:
                first = runtime.build_retriever()
                self.assertIs(first, runtime.build_retriever())
                self.assertEqual(constructor.call_count, 1)
                catalog.write_text("{}", encoding="utf-8")
                runtime.build_retriever()
                self.assertEqual(constructor.call_count, 2)
                catalog.write_text('{"changed": true}', encoding="utf-8")
                runtime.build_retriever()
                self.assertEqual(constructor.call_count, 3)


if __name__ == "__main__":
    unittest.main()
