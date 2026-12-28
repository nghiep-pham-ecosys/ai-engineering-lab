"""Check that Postgres with pgvector returns the same top 10 as the exact scan of vectors.py.

`python3 -m projects.02-hybrid-search.pgvector_check` loads the vectors into the local database of infra/pgvector and
searches every tuning claim in both. There is no vector index, so Postgres reads every row too. Nothing is scored here.
"""

import itertools
import sys

import numpy as np
import psycopg

from data import climate_fever

from . import corpus as corpus_module
from . import row_b
from .embedding import Embedder, ModelError
from .score import K
from .vectors import Index, load_index

DSN = "host=127.0.0.1 port=55442 dbname=lab user=lab connect_timeout=5"
TABLE = "hybrid_search_vectors"
# Collation "C" compares the bytes, as Python compares text. The default of the image follows the rules of English.
SEARCH = f'SELECT id, -(embedding <#> %s::vector) FROM {TABLE} ORDER BY embedding <#> %s::vector, id COLLATE "C" LIMIT %s'


def literal(vector: np.ndarray) -> str:
    """The text form of a vector. It keeps all 32 bits of every number."""
    return "[" + ",".join(map(repr, vector.tolist())) + "]"


def load(connection: psycopg.Connection, index: Index) -> None:
    """Replace the table with the vectors of the index, and check that they come back unchanged."""
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    connection.execute(f"DROP TABLE IF EXISTS {TABLE}")
    connection.execute(f"CREATE TABLE {TABLE} (id text PRIMARY KEY, embedding vector({row_b.DIMENSIONS}) NOT NULL)")
    with connection.cursor() as cursor, cursor.copy(f"COPY {TABLE} (id, embedding) FROM STDIN") as copy:
        for sentence, vector in zip(index.ids, index.vectors, strict=True):
            copy.write_row((sentence, literal(vector)))
    rows = connection.execute(f'SELECT id, embedding::real[] FROM {TABLE} ORDER BY id COLLATE "C"').fetchall()
    stored = np.array([vector for _, vector in rows], dtype=np.float32)
    if [sentence for sentence, _ in rows] != index.ids or not np.array_equal(stored, index.vectors):
        raise ValueError("the stored vectors are not the vectors of the index")


def search(connection: psycopg.Connection, query: np.ndarray, depth: int = K) -> list[tuple[str, float]]:
    text = literal(query)
    return connection.execute(SEARCH, (text, text, depth)).fetchall()


def largest_gap(index: Index, query: np.ndarray, exact: list[str], other: list[str]) -> float:
    """Where two lists differ, the largest difference between the exact scores of the two sentences at one rank."""
    score = dict(zip(index.ids, index.scores(query).tolist(), strict=True))
    return max((abs(score[a] - score[b]) for a, b in zip(exact, other, strict=True) if a != b), default=0.0)


def main() -> int:
    try:
        corpus = corpus_module.load()
        embedder = Embedder.load()
        index, _, _ = load_index(corpus, embedder)
        claims = corpus.claims_in("tuning")
        different, steps = [], []
        with psycopg.connect(DSN) as connection:
            load(connection, index)
            for claim in claims:
                query = embedder.claim(claim.text)
                best = index.search(query, K + 1)  # one more, so a tie at the cut is seen too
                steps += [high - low for (_, high), (_, low) in itertools.pairwise(best)]
                exact = [sentence for sentence, _ in best[:K]]
                found = [sentence for sentence, _ in search(connection, query)]
                if found != exact:
                    different.append((claim.id, set(found) == set(exact), largest_gap(index, query, exact, found)))
    except (ModelError, OSError, ValueError, climate_fever.DatasetError, psycopg.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for claim_id, same_set, gap in different:
        kind = "another order" if same_set else "other sentences"
        print(f"claim {claim_id}: {kind}, exact scores at most {gap:.1e} apart")
    print(f"smallest step between neighbours in the exact top {K + 1}: {min(steps):.1e}")
    print(f"same top {K} in the same order: {len(claims) - len(different)} of {len(claims)} tuning claims")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
