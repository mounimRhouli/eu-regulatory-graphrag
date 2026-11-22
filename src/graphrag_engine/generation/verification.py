"""Conservative, optional local NLI screening of claims against cited passages."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from threading import Lock


MODEL_ID = "cross-encoder/nli-deberta-v3-small"
MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
EXPECTED_HASHES = {
    "config.json": "885d0dceae8fa5c136da9209121ec9eb11160488e840de3bc1f29353674e5712",
    "tokenizer.json": "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    "model.onnx": "03c2221313dc0c3eac9cec1f746d1319d33f2c2901fcce1c0f08f4daac9b6dae",
}


@dataclass(frozen=True)
class VerificationResult:
    status: str  # model_supported, contradicted, insufficient, unavailable
    entailment_score: float | None = None
    reason: str = ""
    verifier: str = ""


class LocalNliVerifier:
    """Fail closed on missing assets, invalid output, or context beyond the model limit.

    A positive prediction is a model estimate, not proof or legal review.
    """

    def __init__(self, model_dir: str | Path, threshold: float = 0.9) -> None:
        if not 0.5 < threshold <= 1:
            raise ValueError("Verifier threshold must be greater than 0.5 and at most 1")
        self.model_dir = Path(model_dir)
        self.threshold = threshold
        self._session = None
        self._tokenizer = None
        self._lock = Lock()

    def _load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            for name, expected in EXPECTED_HASHES.items():
                with (self.model_dir / name).open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                        raise ValueError("Verifier asset checksum mismatch")
            config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
            if config.get("id2label") != {"0": "contradiction", "1": "entailment", "2": "neutral"} or config.get("max_position_embeddings") != 512:
                raise ValueError("Unexpected verifier model configuration")
            import onnxruntime as ort
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            tokenizer.no_truncation()
            tokenizer.no_padding()
            session = ort.InferenceSession(str(self.model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
            if {item.name for item in session.get_inputs()} != {"input_ids", "attention_mask"}:
                raise ValueError("Unexpected verifier model inputs")
            self._tokenizer, self._session = tokenizer, session

    def verify(self, claim: str, passage: str) -> VerificationResult:
        verifier = f"{MODEL_ID}@{MODEL_REVISION}"
        if not claim.strip() or not passage.strip():
            return VerificationResult("unavailable", reason="empty claim or passage", verifier=verifier)
        try:
            self._load()
            import numpy as np
            encoded = self._tokenizer.encode(passage, claim)
            if len(encoded.ids) > 512:
                return VerificationResult("unavailable", reason="passage and claim exceed 512 tokens; no truncation performed", verifier=verifier)
            inputs = {"input_ids": np.asarray([encoded.ids], dtype=np.int64),
                      "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64)}
            logits = np.asarray(self._session.run(None, inputs)[0], dtype=float)
            if logits.shape != (1, 3) or not np.isfinite(logits).all():
                raise ValueError("Invalid verifier output")
            logits = logits[0] - logits[0].max()
            probs = np.exp(logits) / np.exp(logits).sum()
            entailment = float(probs[1])
            if entailment >= self.threshold and int(np.argmax(probs)) == 1:
                return VerificationResult("model_supported", entailment, "model estimate; not independently verified", verifier)
            if int(np.argmax(probs)) == 0 and float(probs[0]) >= self.threshold:
                return VerificationResult("contradicted", entailment, "model estimated a contradiction", verifier)
            return VerificationResult("insufficient", entailment, "model did not reach the support threshold", verifier)
        except Exception:
            # Do not expose file paths, provider credentials or runtime errors in responses.
            return VerificationResult("unavailable", reason="verifier unavailable or model integrity check failed", verifier=verifier)
