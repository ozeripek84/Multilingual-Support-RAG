"""Help articles, cut into sections and sentences for search, returned as whole articles."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import yaml

from supportbot import config, models


@dataclass(frozen=True)
class Chunk:
    """One section. It carries the title and the address of its article."""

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
    """One article: its best section, and the text of all its sections."""

    chunk: Chunk
    score: float
    text: str


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if re.search(r"\w", s)]


@lru_cache(maxsize=1)
def load_chunks() -> tuple[Chunk, ...]:
    chunks = []
    for path in sorted((config.KNOWLEDGE / "articles").glob("*.md")):
        _, meta, body = path.read_text(encoding="utf-8").split("---\n", 2)
        title = yaml.safe_load(meta)["title"]
        for section in re.split(r"(?m)^## ", body)[1:]:
            heading, text = section.split("\n", 1)
            chunks.append(Chunk(path.stem, title, heading.strip(), text.strip()))
    return tuple(chunks)


class KnowledgeBase:
    """An article scores the similarity of its best section plus that of its best sentence.

    Sections catch the topic, sentences catch the detail. Ranking articles instead of sections
    keeps two sections of one article from taking two of the three places.
    """

    def __init__(self) -> None:
        self.chunks = load_chunks()
        self.articles = list(dict.fromkeys(c.article for c in self.chunks))
        lines = [(c, s) for c in self.chunks for s in sentences(c.text)]
        encode = models.embedder().encode
        self.section_vectors = encode([str(c) for c in self.chunks], "passage")
        self.sentence_vectors = encode([f"{c.title}. {s}" for c, s in lines], "passage")
        self.section_owner = np.array([self.articles.index(c.article) for c in self.chunks])
        self.sentence_owner = np.array([self.articles.index(c.article) for c, _ in lines])

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """The k best articles for a question in any language, best first."""
        return self.nearest(models.embedder().encode([query], "query")[0], k)

    def nearest(self, vector: np.ndarray, k: int = 3) -> list[Hit]:
        sections = self.section_vectors @ vector
        scores = self.scores(vector)
        hits = []
        for article in np.argsort(-scores, kind="stable")[:k]:
            own = np.flatnonzero(self.section_owner == article)
            best = self.chunks[own[sections[own].argmax()]]
            text = "\n".join(f"{self.chunks[i].heading}\n{self.chunks[i].text}" for i in own)
            hits.append(Hit(best, float(scores[article]), text))
        return hits

    def scores(self, vector: np.ndarray) -> np.ndarray:
        """One score per article, in the order of self.articles."""
        total = np.zeros(len(self.articles))
        for vectors, owner in (
            (self.section_vectors, self.section_owner),
            (self.sentence_vectors, self.sentence_owner),
        ):
            best = np.full(len(self.articles), -np.inf)
            np.maximum.at(best, owner, vectors @ vector)
            total += best
        return total


@lru_cache(maxsize=1)
def knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()
