"""Check data/manifest.yaml against the files in git: `python3 checks/check_manifest.py`. Rules: data/README.md."""

import datetime
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "data/manifest.yaml"
TEXT = r"\S.*"
FIELDS = {
    "name": TEXT,
    "source": r"https://\S+",
    "commit": r"[0-9a-f]{40}",
    "url": r"https://\S+",
    "sha256": r"[0-9a-f]{64}",
    "size": int,
    "path": r"data/\S+",
    "licence_texts": TEXT,
    "licence_labels": TEXT,
    "committed": bool,
    "read": datetime.date,
}
ALLOWED_LICENCE = re.compile(r"(CC0|CC BY|CC BY-SA)( [0-9]\.[0-9])?")
NOT_DATA = re.compile(r"data/(README\.md|manifest\.yaml|[^/]+\.py)")


def tracked_files(root: Path) -> list[str]:
    """Every path in the git index of `root`."""
    done = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True, text=True)
    return [name for name in done.stdout.split("\0") if name]


def row_problems(row: object) -> list[str]:
    """Missing, unknown or badly formed fields of one row."""
    if not isinstance(row, dict):
        return ["the row is not a mapping"]
    out = [f"unknown field {key}" for key in row if key not in FIELDS]
    for field, rule in FIELDS.items():
        value = row.get(field)
        if value is None:
            out.append(f"{field} is missing")
        elif isinstance(rule, str):
            if not (isinstance(value, str) and re.fullmatch(rule, value)):
                out.append(f"{field} is not valid")
        elif type(value) is not rule:  # not isinstance: True is an int
            out.append(f"{field} is not valid")
    if not out and row["commit"] not in row["url"]:
        out.append("url does not contain the commit")
    return out


def problems(root: Path, tracked: list[str]) -> list[str]:
    """What is wrong with the manifest under `root` and the `tracked` files, one line each."""
    manifest = yaml.safe_load((root / MANIFEST).read_text(encoding="utf-8"))
    rows = manifest.get("datasets") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        return [f"{MANIFEST}: no list named datasets"]
    out = []
    good = []
    for number, row in enumerate(rows, 1):
        found = row_problems(row)
        label = row.get("name", f"row {number}") if isinstance(row, dict) else f"row {number}"
        out += [f"{MANIFEST}: {label}: {problem}" for problem in found]
        if not found:
            good.append(row)
    for field in ("name", "path"):
        values = [row[field] for row in good]
        out += [
            f"{MANIFEST}: {field} {value} is used twice" for value in sorted({v for v in values if values.count(v) > 1})
        ]

    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in tracked if (root / name).is_file()
    }
    for row in good:
        if row["committed"]:
            for field in ("licence_texts", "licence_labels"):
                if not ALLOWED_LICENCE.fullmatch(row[field]):
                    out.append(f"{row['path']}: {field} {row[field]!r} does not allow a commit")
            if row["path"] not in hashes:
                out.append(f"{row['path']}: the manifest says committed, but the file is not in git")
            elif hashes[row["path"]] != row["sha256"] or (root / row["path"]).stat().st_size != row["size"]:
                out.append(f"{row['path']}: the file does not match sha256 and size in the manifest")
        else:  # by content too, so a copy under another name is found
            copies = [name for name, digest in hashes.items() if name == row["path"] or digest == row["sha256"]]
            out += [f"{name}: {row['name']} must stay out of git" for name in copies]
    committed = {row["path"] for row in good if row["committed"]}
    fetched = {row["path"] for row in good if not row["committed"]}
    for name in tracked:
        if name.startswith("data/") and not NOT_DATA.fullmatch(name) and name not in committed | fetched:
            out.append(f"{name}: no row in {MANIFEST}")
    return out


def main() -> int:
    found = problems(ROOT, tracked_files(ROOT))
    print("\n".join(found) or "data manifest: ok")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
