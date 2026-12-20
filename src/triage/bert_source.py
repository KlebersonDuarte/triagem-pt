"""Fetch only the pinned BERTimbau files and verify them before use."""

from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

MODEL = "neuralmind/bert-base-portuguese-cased"
REVISION = "94d69c95f98f7d5b2a8700c420230ae10def0baa"
BASE = Path("checkpoints/bertimbau-base")
FILES = {
    "config.json": "5d8e34a2272a548e9c346133253ac20453b0d1ad8d3190d6ba89252c7c544357",
    "vocab.txt": "69c28584c67a0e5018f85ca734aa272cc38e26b5dd0d33fffa28059299f21707",
    "pytorch_model.bin": (
        "cb1693767adef60abf23d9fde3996f0c1e6310afad103a2db94ad44854568955"
    ),
}


def checkpoint_digest(folder: Path) -> str:
    digest = sha256()
    for path in sorted(folder.iterdir()):
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def prediction_digest(labels) -> str:
    return sha256("\n".join(labels).encode()).hexdigest()


def verify(path: Path) -> None:
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"Unexpected BERTimbau checksum for {path.name}.")


def prepare(folder: Path, *, download: bool = False) -> None:
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = folder / name
        if download and not path.exists():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / name
                with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
                    r.raise_for_status()
                    with staged.open("wb") as stream:
                        for block in r.iter_bytes():
                            stream.write(block)
                verify(staged)
                staged.replace(path)
        else:
            verify(path)


if __name__ == "__main__":
    prepare(BASE, download=True)
    print(f"Verified {MODEL} at {REVISION}.")
