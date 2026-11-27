"""Download and verify the three pinned original Official Journal PDFs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "CELEX_32016R0679_EN_TXT.pdf": ("https://op.europa.eu/o/opportal-service/download-handler?format=pdfa1a&identifier=3e485e15-11bd-11e6-ba9a-01aa75ed71a1&language=en&productionSystem=cellar", "bd84e63f5b622b739a83389afc3b30d240f792bb88d8eb03a816c9a82b0c2499"),
    "CELEX_32022R2065_EN_TXT.pdf": ("https://op.europa.eu/o/opportal-service/download-handler?format=pdfa1a&identifier=3ff67256-55c4-11ed-92ed-01aa75ed71a1&language=en&productionSystem=cellar", "04b688f2ea13fc0f0e0f615b6835608405ee848b17892d26a1b69dcf1bae71a0"),
    "OJ_L_202401689_EN_TXT.pdf": ("https://op.europa.eu/o/opportal-service/download-handler?format=pdfa2a&identifier=dc8116a1-3fe6-11ef-865a-01aa75ed71a1&language=en&productionSystem=cellar", "bba630444b3278e881066774002a1d7824308934f49ccfa203e65be43692f55e"),
}
MAX_BYTES = 20 * 1024 * 1024


def verify(path: Path, digest: str) -> bool:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == digest


def acquire(directory: Path, filename: str, url: str, digest: str) -> str:
    if Path(filename).name != filename:
        raise ValueError("Filename must not contain a path")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.exists():
        if not verify(target, digest):
            raise ValueError(f"Existing file has an unexpected hash: {target}")
        return "verified existing"
    # A fixed exclusive temporary name prevents concurrent setup runs from overwriting each other.
    temporary = directory / (filename + ".download")
    with temporary.open("xb") as output:
        try:
            total = 0
            with urlopen(url, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > MAX_BYTES:
                        raise ValueError("Download exceeded the size limit")
                    output.write(block)
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if not verify(temporary, digest):
            raise ValueError(f"Downloaded file has an unexpected hash: {filename}")
        # Use exclusive creation so an existing file is never replaced.
        with target.open("xb") as output, temporary.open("rb") as source:
            try:
                while block := source.read(1024 * 1024):
                    output.write(block)
            except BaseException:
                output.close()
                target.unlink(missing_ok=True)
                raise
    finally:
        temporary.unlink(missing_ok=True)
    return "downloaded and verified"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    for filename, (url, digest) in SOURCES.items():
        print(f"{filename}: {acquire(args.directory, filename, url, digest)}")
    print("Original editions only: applicability and amendments have not been verified.")


if __name__ == "__main__":
    main()
