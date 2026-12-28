"""Write run files, for rows B and C. The format is in eval/README.md (Run files). Stdlib only."""

import json
from collections.abc import Iterable, Iterator, Mapping

from data import climate_fever

from .bm25 import refuse_final


def lines(
    row: str,
    set_name: str,
    date: str,
    commit: str,
    models: Mapping[str, str],
    depth: int,
    results: Iterable[tuple[str, list[tuple[str, float]]]],
) -> Iterator[str]:
    """The lines of a run file from pairs of claim id and results. The final set is refused before the first claim."""
    refuse_final(set_name)
    yield json.dumps(
        {
            "row": row,
            "set": set_name,
            "date": date,
            "commit": commit,
            "dataset_sha256": climate_fever.CLIMATE_FEVER.sha256,
            "models": dict(models),
            "depth": depth,
        }
    )
    for claim_id, found in results:
        yield json.dumps({"claim_id": claim_id, "results": found})
