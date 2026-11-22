"""Download and verify the pinned local NLI model assets; never runs remote code."""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from graphrag_engine.generation.verification import EXPECTED_HASHES, MODEL_ID, MODEL_REVISION


FILES = {"config.json": "config.json", "tokenizer.json": "tokenizer.json", "model.onnx": "onnx/model_quint8_avx2.onnx"}


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/cache/claim-verifier/nli-deberta-v3-small"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        path = args.output / name
        if path.exists():
            if digest(path) != EXPECTED_HASHES[name]:
                raise SystemExit(f"Refusing to overwrite an existing file with an unexpected hash: {path}")
            print(f"Verified existing {name}")
            continue
        temp = args.output / (name + ".download")
        if temp.exists():
            raise SystemExit(f"Remove or inspect the incomplete download before retrying: {temp}")
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{remote}"
        try:
            with urllib.request.urlopen(url, timeout=120) as response, temp.open("xb") as target:
                while data := response.read(1024 * 1024):
                    target.write(data)
            if digest(temp) != EXPECTED_HASHES[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            temp.replace(path)
            print(f"Downloaded and verified {name}")
        except Exception:
            if temp.exists():
                temp.unlink()
            raise


if __name__ == "__main__":
    main()
