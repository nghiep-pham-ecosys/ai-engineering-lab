"""Fetch the pinned CLIMATE-FEVER file: `python3 -m data.climate_fever`. Its row is in data/manifest.yaml.

The file stays out of git (docs/adr/0002). No message here holds any of its text.
"""

import hashlib
import http.client
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent
TIMEOUT_S = 30


class DatasetError(Exception):
    """The file is missing, could not be fetched, or is not the pinned one."""


@dataclass(frozen=True)
class PinnedFile:
    url: str
    sha256: str
    size: int
    path: Path

    def check(self, content: bytes, origin: str) -> None:
        actual = hashlib.sha256(content).hexdigest()
        if len(content) != self.size or actual != self.sha256:
            raise DatasetError(
                f"{origin} is not the pinned file: expected {self.size} bytes with SHA-256 {self.sha256}, "
                f"got {len(content)} bytes with SHA-256 {actual}"
            )


CLIMATE_FEVER = PinnedFile(
    url="https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/"
    "03de61617b10a5c1935f8e08bb0e8ac1ee775356/dataset/climate-fever.jsonl",
    sha256="8a4b9032d861be482ffb49dddfd283ffa6089e654f1e968040011882c5eb6e0b",
    size=3_152_039,
    path=DATA / "downloads/climate-fever.jsonl",
)


def read(file: PinnedFile = CLIMATE_FEVER) -> bytes:
    """The content of the local file, checked on every read."""
    try:
        content = file.path.read_bytes()
    except FileNotFoundError:
        raise DatasetError(f"{file.path} is missing; fetch it with: python3 -m data.climate_fever") from None
    file.check(content, str(file.path))
    return content


def fetch(file: PinnedFile = CLIMATE_FEVER) -> bool:
    """Download the file unless a good copy is there. True if it was downloaded.

    A local file with other content is an error and is left alone. The final name only ever holds checked content.
    """
    if file.path.exists():
        try:
            read(file)
        except DatasetError as error:
            raise DatasetError(f"{error}. Delete it and run the command again") from None
        return False
    try:
        with urllib.request.urlopen(file.url, timeout=TIMEOUT_S) as response:
            content = response.read(file.size + 1)  # one byte more shows a larger file without reading all of it
    except (OSError, http.client.HTTPException) as error:
        raise DatasetError(f"cannot download {file.url}: {error}") from None
    if len(content) > file.size:
        raise DatasetError(f"{file.url} is not the pinned file: it is larger than {file.size} bytes")
    file.check(content, file.url)
    file.path.parent.mkdir(parents=True, exist_ok=True)
    handle, part = tempfile.mkstemp(dir=file.path.parent, suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(content)
        os.replace(part, file.path)
    except BaseException:
        os.unlink(part)
        raise
    return True


def main() -> int:
    try:
        downloaded = fetch()
    except DatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{'downloaded' if downloaded else 'already there'}, SHA-256 ok: {CLIMATE_FEVER.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
