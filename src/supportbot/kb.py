"""Help articles: one chunk per section, each carrying the article title and address."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import yaml

from supportbot import config, models


@dataclass(frozen=True)
class Chunk:
    article: str  # file name without .md, also the last part of the address
    title: str
    heading: str
    text: str

    @property
    def url(self) -> str:
        return config.HELP_URL + self.article

    def __str__(self) -> str:
        return f"{self.title} > {self.heading}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def load_chunks() -> list[Chunk]:
    chunks = []
    for path in sorted((config.KNOWLEDGE / "articles").glob("*.md")):
        _, meta, body = path.read_text(encoding="utf-8").split("---\n", 2)
        title = yaml.safe_load(meta)["title"]
        for section in re.split(r"(?m)^## ", body)[1:]:
            heading, text = section.split("\n", 1)
            chunks.append(Chunk(path.stem, title, heading.strip(), text.strip()))
    return chunks


class KnowledgeBase:
    def __init__(self) -> None:
        self.chunks = load_chunks()
        self.vectors = models.embedder().encode([str(c) for c in self.chunks], "passage")

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """The k best sections for a question in any language, best first."""
        return self.nearest(models.embedder().encode([query], "query")[0], k)

    def nearest(self, vector: np.ndarray, k: int = 3) -> list[Hit]:
        scores = self.vectors @ vector
        return [Hit(self.chunks[i], float(scores[i])) for i in np.argsort(-scores)[:k]]


@lru_cache(maxsize=1)
def knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()
