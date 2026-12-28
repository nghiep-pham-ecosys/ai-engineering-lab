"""The claims, sentences and split of the evaluation, as eval/README.md defines them.

`python3 -m projects.02-hybrid-search.corpus` checks the local dataset file, the split and eval/tasks.jsonl.
It prints counts and hashes, never text. The text fields are left out of every repr for the same reason.
"""

import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from data import climate_fever

from . import sources

TASKS = Path(__file__).resolve().parent / "eval/tasks.jsonl"
SOURCE = "https://github.com/tdiggelm/climate-fever-dataset"  # as in data/manifest.yaml
TASK_SOURCE = "climate-fever@03de616"
RELEVANT_LABELS = ("SUPPORTS", "REFUTES")


@dataclass(frozen=True)
class Sentence:
    id: str
    article: str
    text: str = field(repr=False)


@dataclass(frozen=True)
class Claim:
    id: str
    text: str = field(repr=False)
    labels: Mapping[str, str]  # sentence id -> label, for the judged sentences only

    @property
    def relevant(self) -> frozenset[str]:
        """The sentences that support or refute the claim. Empty means that recall and nDCG are undefined."""
        return frozenset(sentence for sentence, label in self.labels.items() if label in RELEVANT_LABELS)


@dataclass(frozen=True)
class Corpus:
    claims: Mapping[str, Claim] = field(repr=False)
    sentences: Mapping[str, Sentence] = field(repr=False)

    def claims_in(self, set_name: str) -> list[Claim]:
        """The claims of "tuning" or "final", in the order of their ids as numbers."""
        if set_name not in SPLIT:
            raise ValueError(f"no set named {set_name!r}")
        return sorted((c for c in self.claims.values() if side(c.id) == set_name), key=lambda c: int(c.id))


@dataclass(frozen=True)
class SetFacts:
    claims: int
    with_evidence: int
    without: int
    ids_sha256: str


# The split table and the source table of eval/README.md.
SPLIT = {
    "tuning": SetFacts(498, 347, 151, "3c7249140cb7b4df19e53cc80f3dea1570e5d012fc959f52e00d303d00a11cb7"),
    "final": SetFacts(1037, 714, 323, "2118ac3dee168f9140c11277736116cea3c13c4109bca1f8a7004a4a6a6a19a2"),
}
SENTENCES, ARTICLES, JUDGED_PER_CLAIM = 5240, 1344, 5


def parse(content: bytes) -> Corpus:
    """The claims and the different sentences of a CLIMATE-FEVER file."""
    claims, sentences = {}, {}
    for line in content.decode("utf-8").splitlines():
        row = json.loads(line)
        labels = {}
        for evidence in row["evidences"]:
            sentence_id = evidence["evidence_id"]
            sentences[sentence_id] = Sentence(sentence_id, evidence["article"], evidence["evidence"])
            labels[sentence_id] = evidence["evidence_label"]
        claims[row["claim_id"]] = Claim(row["claim_id"], row["claim"], labels)
    return Corpus(claims, sentences)


def load(added: Iterable[sources.Document] = ()) -> Corpus:
    """The corpus from the local file, and from `added` files. Every index is built from this.

    A file that data/manifest.yaml does not know is refused and named in the log (sources.py). An added file brings
    sentences and never claims, because the two sets are fixed. Raises `DatasetError` if the dataset is missing or not the
    pinned one.
    """
    dataset = sources.Document("climate-fever", SOURCE, climate_fever.read())
    kept = sources.accepted([dataset, *added])
    if dataset not in kept:
        raise climate_fever.DatasetError("data/manifest.yaml has no row with the source and the SHA-256 of the dataset")
    corpus = parse(dataset.content)
    sentences = dict(corpus.sentences)
    for document in kept[1:]:
        new = parse(document.content).sentences
        if clash := new.keys() & sentences.keys():
            raise climate_fever.DatasetError(f"{document.name} has {len(clash)} sentence ids that are already there")
        sentences.update(new)
    return Corpus(corpus.claims, sentences)


def split_hash(claim_id: str) -> int:
    return int(hashlib.sha256(f"hybrid-search/v1/{claim_id}".encode()).hexdigest(), 16)


def side(claim_id: str) -> str:
    return "tuning" if split_hash(claim_id) % 3 == 0 else "final"


def set_facts(claims: Iterable[Claim]) -> SetFacts:
    claims = list(claims)
    ids = "\n".join(sorted((c.id for c in claims), key=int))
    found = sum(1 for c in claims if c.relevant)
    return SetFacts(len(claims), found, len(claims) - found, hashlib.sha256(ids.encode()).hexdigest())


def claim_tasks(corpus: Corpus) -> list[dict[str, str]]:
    """The 40 tasks from the dataset: the first claims of the final set in the order of the split hash."""
    ordered = sorted(corpus.claims_in("final"), key=lambda c: split_hash(c.id))
    chosen = [
        ("evidence", [c for c in ordered if c.relevant][:30]),
        ("no-evidence", [c for c in ordered if not c.relevant][:10]),
    ]
    return [
        {"id": f"cf-{c.id}", "set": "final", "kind": kind, "claim_id": c.id, "source": TASK_SOURCE}
        for kind, claims in chosen
        for c in sorted(claims, key=lambda c: int(c.id))
    ]


def read_tasks(path: Path = TASKS) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def problems(corpus: Corpus, tasks: list[dict[str, str]]) -> list[str]:
    """Where the dataset, the split or the tasks differ from eval/README.md, one line each."""
    out = []
    for name, expected in SPLIT.items():
        found = set_facts(corpus.claims_in(name))
        if found != expected:
            out.append(f"{name} set: expected {expected}, got {found}")
    shape = (len(corpus.sentences), len({s.article for s in corpus.sentences.values()}))
    if shape != (SENTENCES, ARTICLES):
        out.append(f"corpus: expected {SENTENCES} sentences from {ARTICLES} articles, got {shape[0]} from {shape[1]}")
    odd = sum(1 for c in corpus.claims.values() if len(c.labels) != JUDGED_PER_CLAIM)
    if odd:
        out.append(f"corpus: {odd} claims do not have {JUDGED_PER_CLAIM} judged sentences")
    if [task for task in tasks if task["kind"] != "off-topic"] != claim_tasks(corpus):
        out.append("eval/tasks.jsonl: the tasks from the dataset are not the first claims of the final set")
    return out


def main() -> int:
    try:
        corpus = load()
    except climate_fever.DatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    tasks = read_tasks()
    found = problems(corpus, tasks)
    if found:
        print("\n".join(f"error: {problem}" for problem in found), file=sys.stderr)
        return 1
    for name in SPLIT:
        facts = set_facts(corpus.claims_in(name))
        print(f"{name}: {facts.claims} claims, {facts.with_evidence} with evidence, {facts.without} without")
        print(f"  SHA-256 of the ids {facts.ids_sha256}")
    print(f"corpus: {len(corpus.sentences)} sentences; tasks: {len(tasks)}; all as in eval/README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
