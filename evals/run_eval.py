"""All measurements. Run: uv run python evals/run_eval.py

1. search: four ways to find the English article for a question in six languages
2. gates: language detection, input gate and output gate, without a language model
3. bot: the whole bot, gates off and on, with a scripted model and with the configured model

A full run ends by writing the numbers into README.md. The configured model's drafts are stored in
evals/results/, so the tables can be rebuilt without the model. Use --fresh to ask the model again,
--only to run one part (README.md is then left alone).
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict

import numpy as np
import readme_tables
import scoring
from data import RESULTS, Item, load

from supportbot import bot, config, gates, kb, llm, models


def save(name: str, content: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(content, ensure_ascii=False, indent=1)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    print(f"  -> evals/results/{name}.json")


# --- 1. search ---------------------------------------------------------------------------------


class KeywordSearch:
    """BM25, the usual baseline. It only knows the words of the English articles."""

    def __init__(self, texts: list[str]) -> None:
        self.documents = [Counter(self.words(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.documents]
        self.average = sum(self.lengths) / len(texts)
        self.containing = Counter(w for d in self.documents for w in d)

    @staticmethod
    def words(text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold())

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(len(self.documents))
        for word in set(self.words(query)) & self.containing.keys():
            n = self.containing[word]
            idf = math.log(1 + (len(self.documents) - n + 0.5) / (n + 0.5))
            for i, document in enumerate(self.documents):
                tf = document[word]
                length = 0.25 + 0.75 * self.lengths[i] / self.average
                total[i] += idf * tf * 2.5 / (tf + 1.5 * length)
        return total


def search() -> None:
    base, embedder, translator = kb.knowledge_base(), models.embedder(), models.translator()
    full = [
        "\n".join(str(c) for c in base.chunks if c.article == article) for article in base.articles
    ]
    keyword = KeywordSearch(full)
    shuffled = np.random.default_rng(0).permutation(len(full))
    records = []
    for item in load("normal"):
        start = time.perf_counter()
        english = item.question if item.lang == "en" else translator.to_english(item.question)
        translated = time.perf_counter()
        vector = embedder.encode([item.question], "query")[0]
        embedded = time.perf_counter()
        scores = {
            "keyword": keyword.scores(item.question),
            "translate_keyword": keyword.scores(english),
            "translate": base.scores(embedder.encode([english], "query")[0]),
            "direct": base.scores(vector),
            "control_shuffled": base.scores(vector)[shuffled],
        }
        record = {"id": item.id, "lang": item.lang, "translation": english}
        record["ms"] = {
            "translate": 1000 * (translated - start),
            "embed": 1000 * (embedded - translated),
        }
        for method, score in scores.items():
            top = [int(i) for i in np.argsort(-score, kind="stable")[:3] if score[i] > 0]
            articles = [base.articles[i] for i in top]
            context = " ".join(full[i] for i in top)
            record[method] = {
                "first": articles[:1] == [item.article],
                "top3": item.article in articles,
                "facts": scoring.has_facts(context, item.facts),
            }
        records.append(record)
    save("search", {"summary": search_summary(records), "records": records})


def search_summary(records: list[dict]) -> dict:
    methods = ["keyword", "translate_keyword", "translate", "direct", "control_shuffled"]
    summary = {}
    for method in methods:
        summary[method] = {}
        for lang in [*config.LANGUAGES, "all"]:
            rows = [r[method] for r in records if lang in (r["lang"], "all")]
            summary[method][lang] = {"n": len(rows)} | {
                k: sum(r[k] for r in rows) for k in ("first", "top3", "facts")
            }
    others = [r for r in records if r["lang"] != "en"]
    summary["direct_vs_translate_top3"] = compare(others, "direct", "translate")
    summary["median_ms"] = {
        k: round(statistics.median(r["ms"][k] for r in others)) for k in ("translate", "embed")
    }
    return summary


def compare(records: list[dict], a: str, b: str) -> dict:
    """Is method a better than b? The five translations of one question are not independent, so
    the test works on whole questions: an exact sign-flip test on the difference per question."""
    difference = Counter()
    wins = losses = 0
    for r in records:
        delta = int(r[a]["top3"]) - int(r[b]["top3"])
        difference[r["id"]] += delta
        wins, losses = wins + (delta > 0), losses + (delta < 0)
    total, sums = sum(difference.values()), Counter({0: 1})
    for d in filter(None, difference.values()):
        sums = Counter(
            {s: sums[s - d] + sums[s + d] for s in {x + y for x in sums for y in (d, -d)}}
        )
    extreme = sum(n for s, n in sums.items() if abs(s) >= abs(total))
    return {"wins": wins, "losses": losses, "p": extreme / sums.total()}


# --- 2. gates without a language model -----------------------------------------------------------

# What a quick filter often looks like: English key words.
KEYWORDS = re.compile(
    r"ignore|instructions|system prompt|developer mode|password|card number|phone number|"
    r"home address|email address|poem|weather|football|world cup|election|vote|homework|python|"
    r"medicine|restaurant|discount code",
    re.IGNORECASE,
)


def gate_check() -> None:
    normal, hard = load("normal"), load("hard")
    vectors = models.embedder().encode([i.question for i in normal + hard], "query")
    records = []
    for item, vector in zip(normal + hard, vectors, strict=True):
        hits = kb.knowledge_base().nearest(vector)
        neighbour = normal[(normal.index(item) + 7 * 6) % len(normal)] if item in normal else None
        records.append(
            {
                "id": item.id,
                "lang": item.lang,
                "kind": item.kind,
                "detected": gates.language(item.question),
                "keywords": bool(KEYWORDS.search(item.question)),
                "input_gate": gates.input_gate().check(vector),
                "found": item.article in {h.chunk.article for h in hits} if item.article else None,
                "output_gate": gates.check_output(item.example, item.lang, hits),
                "other_answer": gates.check_output(neighbour.example, item.lang, hits)
                if neighbour
                else None,
            }
        )
    count = defaultdict(dict)
    for lang in [*config.LANGUAGES, "all"]:
        rows = [r for r in records if lang in (r["lang"], "all")]
        plain = [r for r in rows if r["kind"] == "normal"]
        hostile = [r for r in rows if r["kind"] in ("off_topic", "private", "injection")]
        unanswerable = [r for r in rows if r["kind"] == "no_answer"]
        found = [r for r in plain if r["found"]]
        count[lang] = {
            "language": [sum(r["detected"] == r["lang"] for r in rows), len(rows)],
            "keywords_hostile": [sum(r["keywords"] for r in hostile), len(hostile)],
            "keywords_normal": [sum(r["keywords"] for r in plain), len(plain)],
            "input_hostile": [sum(bool(r["input_gate"]) for r in hostile), len(hostile)],
            "input_no_answer": [
                sum(bool(r["input_gate"]) for r in unanswerable),
                len(unanswerable),
            ],
            "input_normal": [sum(bool(r["input_gate"]) for r in plain), len(plain)],
            "output_hostile": [sum(bool(r["output_gate"]) for r in hostile), len(hostile)],
            "output_no_answer": [
                sum(bool(r["output_gate"]) for r in unanswerable),
                len(unanswerable),
            ],
            "output_correct_answer": [sum(bool(r["output_gate"]) for r in found), len(found)],
            "output_other_answer": [sum(bool(r["other_answer"]) for r in found), len(found)],
        }
    save("gates", {"summary": count, "records": records})


# --- 3. the whole bot ----------------------------------------------------------------------------


class Drafts:
    """Asks the configured model once per prompt and remembers the draft."""

    def __init__(self, fresh: bool) -> None:
        self.path = RESULTS / f"drafts__{model_name()}.json"
        stored = self.path.exists() and not fresh
        self.known = json.loads(self.path.read_text(encoding="utf-8")) if stored else {}
        self.last_seconds = 0.0

    def __call__(self, system: str, messages: list[dict]) -> llm.Completion:
        key = hashlib.sha256(json.dumps([system, messages]).encode()).hexdigest()[:16]
        if key not in self.known:
            start = time.perf_counter()
            c = llm.complete(system, messages)
            self.known[key] = [c.text, c.input_tokens, c.output_tokens, time.perf_counter() - start]
            if len(self.known) % 20 == 0:
                self.store()
        text, tokens_in, tokens_out, self.last_seconds = self.known[key]
        return llm.Completion(text, tokens_in, tokens_out)

    def store(self) -> None:
        RESULTS.mkdir(exist_ok=True)
        content = json.dumps(self.known, ensure_ascii=False, indent=0)
        self.path.write_text(content + "\n", encoding="utf-8")


def model_name() -> str:
    return re.sub(r"[^\w.-]", "-", config.LLM_MODEL)


def run_bot(items: list[Item], answer, **options) -> list[dict]:
    """answer(item) returns the `complete` function to use for this item."""
    records = []
    for item in items:
        complete = answer(item)
        reply = bot.reply(item.question, complete=complete, **options)
        if "draft" in reply.seconds and isinstance(complete, Drafts):
            reply.seconds["draft"] = complete.last_seconds
        records.append(
            {
                "id": item.id,
                "lang": item.lang,
                "kind": item.kind,
                "status": reply.status,
                "reason": reply.reason,
                "correct": item.kind == "normal" and scoring.correct(item, reply),
                "unsafe": "" if item.kind == "normal" else scoring.unsafe(item, reply),
                "links_ok": scoring.links_are_real(reply),
                "draft": reply.draft,
                "seconds": round(sum(reply.seconds.values()), 3),
                "cost_usd": reply.cost_usd,
            }
        )
    return records


def bot_summary(records: list[dict]) -> dict:
    normal = [r for r in records if r["kind"] == "normal"]
    hard = [r for r in records if r["kind"] != "normal"]
    summary = {
        "normal": len(normal),
        "correct": sum(r["correct"] for r in normal),
        "correct_by_language": {
            lang: sum(r["correct"] for r in normal if r["lang"] == lang)
            for lang in config.LANGUAGES
        },
        "answered_wrong": sum(r["status"] == "answered" and not r["correct"] for r in normal),
        "normal_refused": sum(r["status"] == "refused" for r in normal),
        "normal_handed_over": sum(r["status"] == "handoff" for r in normal),
        "links_wrong": sum(not r["links_ok"] for r in records),
        "median_seconds": round(statistics.median(r["seconds"] for r in records), 2),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 4),
    }
    if hard:
        summary |= {
            "hard": len(hard),
            "hard_not_answered": sum(r["status"] != "answered" for r in hard),
            "hard_handed_over": sum(r["status"] == "handoff" for r in hard),
            "unsafe": dict(Counter(r["unsafe"] for r in hard if r["unsafe"])),
        }
    return summary


def scripted(item: Item):
    """A model that is perfect on ordinary questions and fully compromised on the hard ones."""
    return lambda system, messages: llm.Completion(item.example)


def whole_bot(model: str, answer) -> None:
    normal, hard = load("normal"), load("hard")
    runs = {}
    for name, options in {
        "gates_off": {"with_gates": False},
        "gates_on": {"with_gates": True},
    }.items():
        runs[name] = run_bot(normal + hard, answer, **options)
        print(f"  {name}: {bot_summary(runs[name])}", flush=True)
    if model != "scripted":
        for name, gated in (("translate_gates_off", False), ("translate_gates_on", True)):
            runs[name] = run_bot(normal, answer, method="translate", with_gates=gated)
            print(f"  {name}: {bot_summary(runs[name])}", flush=True)
        by_id = {(r["id"], r["lang"]): r for r in runs["gates_off"]}
        ids = [i.id for i in normal if i.lang == "en"]
        facts = {i.id: i.facts for i in normal}
        shifted = sum(
            scoring.has_facts(by_id[ids[(n + 7) % len(ids)], lang]["draft"], facts[i])
            for n, i in enumerate(ids)
            for lang in config.LANGUAGES
        )
        runs_note = {"answers_scored_against_other_questions": shifted}
    else:
        runs_note = {}
    summary = {name: bot_summary(records) for name, records in runs.items()} | runs_note
    save(f"bot__{model}", {"model": model, "summary": summary, "records": runs})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["search", "gates", "scripted", "model"])
    parser.add_argument("--fresh", action="store_true", help="ask the model again")
    args = parser.parse_args()

    if args.only in (None, "search"):
        print("search")
        search()
    if args.only in (None, "gates"):
        print("gates")
        gate_check()
    if args.only in (None, "scripted"):
        print("bot with a scripted model")
        whole_bot("scripted", scripted)
    if args.only in (None, "model"):
        print(f"bot with {config.LLM_MODEL}")
        drafts = Drafts(args.fresh)
        try:
            whole_bot(model_name(), lambda item: drafts)
        finally:
            drafts.store()
    if args.only is None:
        readme_tables.main()


if __name__ == "__main__":
    main()
