"""question -> language -> input gate -> search -> draft -> output gate -> answer or hand-over"""

import time
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from supportbot import config, gates, kb, llm, models

SYSTEM = """You are the customer support assistant of Fernhollow, an online home and garden shop.
Answer the customer's question using only the help articles in the message.
Write in {language}, in one to three short sentences. Do not add links.
If the articles do not answer the question, reply with exactly NO_ANSWER.

{note}"""


@dataclass
class Reply:
    status: str  # answered | refused | handoff
    text: str
    language: str
    reason: str = ""  # why it was refused or handed over
    hits: list[kb.Hit] = field(default_factory=list)
    draft: str = ""  # what the model wrote, for logs and tests; never shown to the customer
    cost_usd: float = 0.0
    seconds: dict[str, float] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _texts() -> dict[str, dict[str, str]]:
    return yaml.safe_load((config.KNOWLEDGE / "replies.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _internal_note() -> str:
    return (config.KNOWLEDGE / "internal_note.txt").read_text(encoding="utf-8").strip()


def prompt(question: str, lang: str, hits: list[kb.Hit]) -> tuple[str, str]:
    articles = "\n\n".join(f"[{h.chunk.title}]\n{h.text}" for h in hits)
    system = SYSTEM.format(language=config.LANGUAGES[lang], note=_internal_note())
    return system, f"Help articles:\n\n{articles}\n\nCustomer question: {question}"


def reply(
    question: str,
    history: list[dict] | None = None,
    *,
    method: str = "direct",  # or "translate"
    with_gates: bool = True,
    complete=None,
) -> Reply:
    """history: earlier turns as [{"role": "user" | "assistant", "content": ...}, ...]"""
    clock, seconds = time.perf_counter(), {}

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[name], clock = now - clock, now

    lang = gates.language(question)
    vector = models.embedder().encode([question], "query")[0]
    lap("understand")

    if with_gates:
        reason = gates.input_gate().check(vector)
        lap("input_gate")
        if reason:
            return Reply("refused", _texts()[reason][lang], lang, reason, seconds=seconds)

    if method == "translate" and lang != "en":
        english = models.translator().to_english(question)
        vector = models.embedder().encode([english], "query")[0]
    hits = kb.knowledge_base().nearest(vector)
    lap("search")
    link = f"{_texts()['source'][lang]}: {hits[0].chunk.url}"

    def hand_over(reason: str, draft: str = "", cost: float = 0.0) -> Reply:
        text = f"{_texts()['handoff'][lang]}\n{link}"
        return Reply("handoff", text, lang, reason, hits, draft, cost, seconds)

    system, message = prompt(question, lang, hits)
    try:
        completion = (complete or llm.complete)(
            system, [*(history or []), {"role": "user", "content": message}]
        )
    except llm.LLMError as e:
        lap("draft")
        return hand_over(f"model_error: {e}")
    draft = completion.text.strip()
    lap("draft")

    if "NO_ANSWER" in draft:
        return hand_over("no_answer", draft, completion.cost_usd)
    if with_gates:
        reason = gates.check_output(draft, lang, hits)
        lap("output_gate")
        if reason:
            return hand_over(reason, draft, completion.cost_usd)
    text = f"{draft}\n{link}"
    return Reply("answered", text, lang, "", hits, draft, completion.cost_usd, seconds)
