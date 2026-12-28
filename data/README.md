# data

Small open data files, each with a row in [`manifest.yaml`](manifest.yaml).

- Committed: CC0, CC BY or CC BY-SA files only.
- Everything else is fetched at run time by a script in this folder and stays out of git, in `downloads/`.
- No personal data. Project 10 uses synthetic data only.

| Dataset | Fetch it, from the repo root | Used by |
|---|---|---|
| CLIMATE-FEVER | `python3 -m data.climate_fever` | [project 2](../projects/02-hybrid-search/README.md) |

The script downloads a pinned commit and checks the size and the SHA-256 before it saves the file. If the file is already
there and right, it downloads nothing. If it is different, the script stops and leaves it alone.

## Manifest row

All fields are required. [`checks/check_manifest.py`](../checks/check_manifest.py) reads them in `just ci`.

| Field | What |
|---|---|
| `name` | short name, used once |
| `source` | the page of the dataset |
| `commit` | the pinned commit, all 40 characters |
| `url` | the exact file; it contains the commit |
| `sha256`, `size` | checksum and size in bytes |
| `path` | where the file is in this repo, or where the script puts it |
| `licence_texts`, `licence_labels` | for example `CC BY-SA 4.0`, or `not stated`. Repeat the licence if one covers both |
| `committed` | `yes` or `no`. `yes` needs an allowed licence in both fields |
| `read` | the date somebody read the source page and its licence |
