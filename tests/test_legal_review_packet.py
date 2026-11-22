import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_legal_review import create_packet


class ReviewPacketTests(unittest.TestCase):
    def test_packet_is_bound_to_source_and_contains_no_fabricated_reviews(self):
        data = [{"case_id": "case1", "question": "A question?", "metadata": {
            "split": "dev", "answerability": "answerable", "expected_answer": "Draft", "references": []}}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dataset.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            packet = create_packet(path)
        self.assertEqual(packet["dataset_sha256"], hashlib.sha256(json.dumps(data).encode()).hexdigest())
        self.assertEqual(packet["independent_review_status"], "not_started")
        self.assertEqual(packet["reviewer"]["name"], "")
        self.assertEqual(packet["cases"][0]["review"]["verdict"], "pending")


if __name__ == "__main__":
    unittest.main()
