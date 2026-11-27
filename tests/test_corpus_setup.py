import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.setup_original_corpus import acquire


class CorpusSetupTests(unittest.TestCase):
    def test_download_hash_and_existing_files(self):
        content = b"original PDF bytes"
        digest = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch("scripts.setup_original_corpus.urlopen", return_value=io.BytesIO(content)):
                self.assertEqual(acquire(directory, "source.pdf", "https://example.test", digest), "downloaded and verified")
            self.assertEqual(acquire(directory, "source.pdf", "unused", digest), "verified existing")
            (directory / "source.pdf").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "Existing file"):
                acquire(directory, "source.pdf", "unused", digest)
            self.assertEqual((directory / "source.pdf").read_bytes(), b"different")

    def test_hash_mismatch_never_creates_target(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch("scripts.setup_original_corpus.urlopen", return_value=io.BytesIO(b"wrong")):
                with self.assertRaisesRegex(ValueError, "unexpected hash"):
                    acquire(Path(temp), "source.pdf", "https://example.test", "0" * 64)
            self.assertEqual(list(Path(temp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
