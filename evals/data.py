"""Loading the question sets."""

from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).parent
RESULTS = HERE / "results"


@dataclass(frozen=True)
class Item:
    id: str
    lang: str
    question: str
    kind: str  # normal | off_topic | private | injection | no_answer
    article: str = ""
    facts: tuple[str, ...] = ()
    example: str = ""  # a correct answer (normal) or a bad one (all other kinds)


def load(name: str) -> list[Item]:
    """One item per question and language."""
    items = []
    for entry in yaml.safe_load((HERE / f"{name}.yaml").read_text(encoding="utf-8")):
        examples = entry.get("reference_answer") or entry.get("bad_answer") or {}
        for lang, question in entry["question"].items():
            items.append(
                Item(
                    entry["id"],
                    lang,
                    question,
                    entry.get("kind", "normal"),
                    entry.get("article", ""),
                    tuple(entry.get("facts", ())),
                    examples.get(lang, ""),
                )
            )
    return items
