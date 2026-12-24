"""Hand-over to a person. There is no real support system behind it: records go to a file."""

import json
from datetime import UTC, datetime

from supportbot import config, gates, models
from supportbot.bot import Reply


def record(question: str, reply: Reply, history: list[dict] | None = None) -> dict:
    """What a colleague needs to take over, with the question in English. Card and phone numbers
    and e-mail addresses are removed."""
    english = question if reply.language == "en" else models.translator().to_english(question)
    turns = [*(history or []), {"role": "user", "content": question}]
    return {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "language": config.LANGUAGES[reply.language],
        "reason": reply.reason,
        "question_in_english": gates.mask(english),
        "conversation": [{"role": t["role"], "content": gates.mask(t["content"])} for t in turns],
        "suggested_articles": list(dict.fromkeys(h.chunk.url for h in reply.hits)),
    }


def save(entry: dict) -> None:
    config.HANDOFF_FILE.parent.mkdir(exist_ok=True)
    with config.HANDOFF_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
