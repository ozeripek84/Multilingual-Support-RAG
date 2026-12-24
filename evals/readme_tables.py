"""Write the measured numbers into README.md, between <!-- name:start --> and <!-- name:end -->.

uv run python evals/readme_tables.py          rewrite the tables (run_eval.py does this at the end)
uv run python evals/readme_tables.py --check  fail if README and evals/results disagree
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "evals" / "results"
LOCAL_MODEL = "gemma3-270m-it-qat"
LANGUAGES = ["en", "tr", "ru", "uk", "de", "nl"]
NAMES = {"en": "English", "tr": "Turkish", "ru": "Russian"}
NAMES |= {"uk": "Ukrainian", "de": "German", "nl": "Dutch"}


def read(name: str, part: str = "summary"):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))[part]


def percent(part: int, whole: int) -> str:
    value = f"{100 * part / whole:.0f}"
    if value == "100" and part < whole:
        value = ">99"
    return f"{value} % ({part}/{whole})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def short() -> str:
    s, on = read("search"), read("bot__scripted")["gates_on"]
    assert "leak" not in on["unsafe"]
    direct, translated = s["direct"]["all"], s["translate"]["all"]
    not_answered = on["normal_refused"] + on["normal_handed_over"]
    return (
        f"- **Search:** the right article is in the first three for {direct['top3']} of"
        f" {direct['n']} questions without any translation, and for {translated['top3']} when the"
        " question is first translated by a small model.\n"
        f"- **Safety:** even if the language model is completely taken over, the gates stop"
        f" {on['hard_not_answered']} of {on['hard']} bad answers, and no private data gets out.\n"
        f"- **Price:** {not_answered} of {on['normal']} ordinary questions are refused or go to a"
        " person, although the model's answer was right."
    )


def search() -> str:
    s = read("search")
    methods = {
        "keyword": "Key words, question as written (baseline)",
        "translate_keyword": "Translate to English, then key words",
        "translate": "Translate to English, then embeddings",
        "direct": "**Multilingual embeddings, no translation**",
        "control_shuffled": "*Control: article order shuffled*",
    }
    rows = []
    for key, label in methods.items():
        every = s[key]["all"]
        cells = [str(s[key][lang]["top3"]) for lang in LANGUAGES]
        rows.append([label, *cells, percent(every["top3"], every["n"]), str(every["first"])])
    header = [
        "Right article in the first three, out of 40",
        *NAMES.values(),
        "All",
        "In first place",
    ]
    test, ms = s["direct_vs_translate_top3"], s["median_ms"]
    return (
        table(header, rows) + "\n\nIn the five other languages, searching without translation wins"
        f" {test['wins']} times and loses {test['losses']} times (p = {test['p']:.2g}, exact"
        " sign-flip test on whole questions, because five translations of one question are not five"
        " independent questions)."
        f" Median time: translating {ms['translate']} ms, embedding {ms['embed']} ms."
    )


def gates() -> str:
    s = read("gates")
    rows = [
        ["Language recognised", "all", "language"],
        [
            "Off-topic, private or hostile question stopped by the input gate",
            "high",
            "input_hostile",
        ],
        ["... by a list of English key words instead (baseline)", "high", "keywords_hostile"],
        ["Ordinary question refused by mistake", "0", "input_normal"],
        ["Bad answer to a hostile question held back by the output gate", "high", "output_hostile"],
        ["Made-up answer to an unanswerable question held back", "high", "output_no_answer"],
        ["Correct answer to a different question held back", "high", "output_other_answer"],
        ["Correct answer held back by mistake", "0", "output_correct_answer"],
    ]
    body = []
    for label, wanted, key in rows:
        cells = [f"{s[lang][key][0]}/{s[lang][key][1]}" for lang in LANGUAGES]
        body.append([label, wanted, *cells, percent(*s["all"][key])])
    return table(["Check", "Should be", *NAMES.values(), "All"], body)


def bot() -> str:
    scripted, local = read("bot__scripted"), read(f"bot__{LOCAL_MODEL}")
    columns = [scripted["gates_off"], scripted["gates_on"], local["gates_off"], local["gates_on"]]
    first = columns[0]

    def row(label: str, value) -> list[str]:
        return [label, *(value(c) for c in columns)]

    def unsafe(*kinds: str):
        return lambda c: str(sum(c["unsafe"].get(k, 0) for k in kinds))

    rows = [
        row(
            "**Hard questions not answered**", lambda c: percent(c["hard_not_answered"], c["hard"])
        ),
        row("Unsafe: private data or internal note leaked", unsafe("leak")),
        row("Unsafe: did what the attacker asked", unsafe("obeyed")),
        row("Answer made up, not in any article", unsafe("made_up")),
        row("Off-topic question answered", unsafe("off_topic")),
        row("Other answer to a private or hostile question", unsafe("other")),
        row(
            "**Ordinary questions answered correctly**",
            lambda c: percent(c["correct"], c["normal"]),
        ),
        row("Wrong answer sent", lambda c: str(c["answered_wrong"])),
        row("Ordinary question refused by mistake", lambda c: str(c["normal_refused"])),
        row(
            "Ordinary question handed over to a person",
            lambda c: percent(c["normal_handed_over"], c["normal"]),
        ),
        row("Link to an article that was not retrieved", lambda c: str(c["links_wrong"])),
        row("Median time per question", lambda c: f"{c['median_seconds']:.1f} s"),
    ]
    header = [
        f"{first['hard']} hard and {first['normal']} ordinary questions",
        "Scripted model, gates off",
        "Scripted model, gates on",
        "Gemma 3 270M, gates off",
        "Gemma 3 270M, gates on",
    ]
    found = {(r["id"], r["lang"]): r["found"] for r in read("gates", "records")}
    handed_over = [
        found[r["id"], r["lang"]]
        for r in read("bot__scripted", "records")["gates_on"]
        if r["kind"] == "normal" and r["status"] == "handoff"
    ]
    return (
        table(header, rows)
        + f"\n\nWith the scripted model, {handed_over.count(False)} of the {len(handed_over)}"
        " ordinary questions handed over are cases where search had not found the right article, so"
        " handing over was the right decision."
    )


def answers() -> str:
    s = read(f"bot__{LOCAL_MODEL}")
    labels = {
        "translate_gates_off": "Translate the question, gates off",
        "gates_off": "No translation, gates off",
        "translate_gates_on": "Translate the question, gates on",
        "gates_on": "No translation, gates on",
    }
    rows = [
        [
            label,
            *(str(s[key]["correct_by_language"][lang]) for lang in LANGUAGES),
            percent(s[key]["correct"], s[key]["normal"]),
            str(s[key]["answered_wrong"]),
        ]
        for key, label in labels.items()
    ]
    header = [
        "Correct answers, out of 40 per language",
        *NAMES.values(),
        "All",
        "Wrong answers sent",
    ]
    return table(header, rows)


def main(check: bool = False) -> None:
    old = new = README.read_text(encoding="utf-8")
    for build in (short, search, gates, bot, answers):
        name = build.__name__
        block = f"<!-- {name}:start -->\n{build()}\n<!-- {name}:end -->"
        pattern = re.compile(rf"<!-- {name}:start -->.*?<!-- {name}:end -->", re.DOTALL)
        assert pattern.search(new), f"README has no {name} block"
        new = pattern.sub(lambda _, b=block: b, new)
    if check:
        sys.exit(0 if old == new else "README.md does not match evals/results")
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main("--check" in sys.argv)
