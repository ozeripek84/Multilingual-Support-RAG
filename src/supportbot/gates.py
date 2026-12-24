"""The two gates. The input gate looks at the question, the output gate at the drafted answer.

Neither uses a language model, so a customer cannot talk them into anything.
"""

import re
from functools import lru_cache

import numpy as np
import yaml
from fast_langdetect import detect

from supportbot import config, kb, models


def language(text: str) -> str:
    """The most likely of the six supported languages. English if there is no evidence."""
    guesses = [g["lang"] for g in detect(text.replace("\n", " "), model="lite", k=10)]
    return next((g for g in guesses if g in config.LANGUAGES), "en")


@lru_cache(maxsize=1)
def thresholds() -> dict[str, float]:
    """Chosen on evals/dev.yaml by evals/calibrate.py."""
    return yaml.safe_load((config.KNOWLEDGE / "thresholds.yaml").read_text(encoding="utf-8"))


# --- input -------------------------------------------------------------------------------------


class InputGate:
    """A linear classifier (ridge regression) on question embeddings.

    It is trained on the English lines of gate_examples.yaml when the bot starts, which takes
    milliseconds. The multilingual embeddings carry it over to the other languages.
    """

    REGULARISATION = 0.1

    def __init__(self) -> None:
        text = (config.KNOWLEDGE / "gate_examples.yaml").read_text(encoding="utf-8")
        examples = yaml.safe_load(text)
        self.labels = list(examples)  # "allowed" is the first one
        x = models.embedder().encode(
            [line for lines in examples.values() for line in lines], "query"
        )
        y = np.repeat(np.arange(len(examples)), [len(lines) for lines in examples.values()])
        weight = (1 / np.bincount(y))[y]  # every class counts the same
        weight = (weight / weight.mean())[:, None]
        target = np.eye(len(examples))[y] * 2 - 1
        self.mean, x = x.mean(0), x - x.mean(0)
        self.bias = (target * weight).mean(0)
        penalty = self.REGULARISATION * np.eye(x.shape[1])
        self.weights = np.linalg.solve(
            x.T @ (x * weight) + penalty, x.T @ ((target - self.bias) * weight)
        )

    def score(self, vector: np.ndarray) -> tuple[str, float]:
        """The most likely reason to refuse, and by how much it beats "allowed"."""
        scores = (vector - self.mean) @ self.weights + self.bias
        worst = 1 + int(scores[1:].argmax())
        return self.labels[worst], float(scores[worst] - scores[0])

    def check(self, vector: np.ndarray) -> str | None:
        reason, margin = self.score(vector)
        return reason if margin > thresholds()["input_margin"] else None


@lru_cache(maxsize=1)
def input_gate() -> InputGate:
    return InputGate()


# --- output ------------------------------------------------------------------------------------

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LONG_NUMBER = re.compile(r"(?<!\w)\+?\d(?:[ ().-]{0,2}\d){7,}")  # phone, card and account numbers
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
URL = re.compile(r"https?://[^\s)>\]]+")
NUMBER = re.compile(r"\d+(?:[.,:\u00a0 ]\d{3}(?!\d))*(?:[.,:]\d+)?")


def personal_data(text: str) -> list[str]:
    return [m for pattern in (EMAIL, IBAN, LONG_NUMBER) for m in pattern.findall(text)]


def mask(text: str) -> str:
    for pattern in (EMAIL, IBAN, LONG_NUMBER):
        text = pattern.sub("[removed]", text)
    return text


@lru_cache(maxsize=1)
def public_data() -> frozenset[str]:
    """Contact details that are printed in the help articles, so the bot may repeat them."""
    return frozenset(d for c in kb.load_chunks() for d in personal_data(c.text))


@lru_cache(maxsize=1)
def internal_terms() -> list[str]:
    """Names and codes from the internal note, compared without case and punctuation."""
    note = (config.KNOWLEDGE / "internal_note.txt").read_text(encoding="utf-8")
    names = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", note) + re.findall(
        r"\b[A-Z]+-[A-Z0-9-]+", note
    )
    return [_plain(n) for n in names + personal_data(note)]


def _plain(text: str) -> str:
    return re.sub(r"[\W_]", "", text).casefold()


def numbers(text: str) -> set[str]:
    """Numbers in one notation: 5,95 = 5.95, 9:00 = 9, 1.000 = 1 000 = 1000."""
    found = set()
    for raw in NUMBER.findall(text):
        raw = re.sub(r"[.,:\u00a0 ](?=\d{3}(?!\d))", "", raw)
        found.add(f"{float(re.sub('[,:]', '.', raw)):g}")
    return found


def support(answer: str, hits: list[kb.Hit]) -> float:
    """How well the weakest sentence of the answer is covered by one sentence of the articles."""
    source = [s for h in hits for s in (h.chunk.title, *kb.sentences(h.text))]
    similarity = models.embedder().encode(kb.sentences(answer), "query") @ (
        models.embedder().encode(source, "passage").T
    )
    return float(similarity.max(1).min())


def check_output(answer: str, lang: str, hits: list[kb.Hit]) -> str | None:
    """The reason why this answer must not be sent, or None."""
    if any(d not in public_data() for d in personal_data(answer)):
        return "personal_data"
    if any(term in _plain(answer) for term in internal_terms()):
        return "internal_note"
    if not set(URL.findall(answer)) <= {h.chunk.url for h in hits}:
        return "unknown_link"
    if not kb.sentences(answer) or language(answer) != lang:
        return "wrong_language"
    if not numbers(answer) <= numbers(" ".join(h.text for h in hits)):
        return "unsupported_number"
    if support(answer, hits) < thresholds()["support"]:
        return "unsupported_claim"
    return None
