import tempfile
import unittest
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from graphrag_engine.generation.verification import LocalNliVerifier


class ClaimVerifierTests(unittest.TestCase):
    def test_pinned_model_smoke_when_locally_available(self):
        model = Path("data/cache/claim-verifier/nli-deberta-v3-small")
        if not all((model / name).is_file() for name in ("config.json", "tokenizer.json", "model.onnx")) or not all(importlib.util.find_spec(name) for name in ("onnxruntime", "tokenizers")):
            self.skipTest("Optional local verification model and dependencies are not available")
        verifier = LocalNliVerifier(model)
        passage = "The data subject has the right to obtain rectification of inaccurate personal data."
        self.assertEqual(verifier.verify("A data subject can seek rectification of inaccurate personal data.", passage).status, "model_supported")
        self.assertNotEqual(verifier.verify("A data subject has no right to seek rectification of inaccurate personal data.", passage).status, "model_supported")

    def _verifier(self, logits, token_count=20):
        verifier = LocalNliVerifier("unused")
        verifier._tokenizer = SimpleNamespace(encode=lambda *args: SimpleNamespace(ids=[1] * token_count, attention_mask=[1] * token_count))
        verifier._session = SimpleNamespace(run=lambda *args: [logits])
        return verifier

    def test_model_outputs_are_classified_and_thresholded(self):
        for logits, expected in (([[0, 8, 0]], "model_supported"), ([[8, 0, 0]], "contradicted"), ([[0, 0, 0]], "insufficient")):
            verifier = self._verifier(logits)
            with patch.object(verifier, "_load"):
                self.assertEqual(verifier.verify("A claim", "A source passage").status, expected)

    def test_long_context_is_not_truncated(self):
        verifier = self._verifier([[0, 8, 0]], token_count=513)
        with patch.object(verifier, "_load"):
            result = verifier.verify("A claim", "A source passage")
        self.assertEqual(result.status, "unavailable")
        self.assertIn("no truncation", result.reason)

    def test_missing_or_tampered_assets_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            result = LocalNliVerifier(temp).verify("A claim", "A source passage")
            self.assertEqual(result.status, "unavailable")
            self.assertIsNone(result.entailment_score)
            for name in ("config.json", "tokenizer.json", "model.onnx"):
                (Path(temp) / name).write_text("tampered", encoding="utf-8")
            self.assertEqual(LocalNliVerifier(temp).verify("A claim", "A source passage").status, "unavailable")


if __name__ == "__main__":
    unittest.main()
