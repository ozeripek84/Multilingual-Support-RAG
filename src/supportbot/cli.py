"""bot setup | bot ask "..." | bot search "..." | bot demo"""

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request

from supportbot import bot, config, handoff, kb, models


def pull_local_model() -> None:
    url = config.OPENAI_BASE_URL.removesuffix("/v1") + "/api/pull"
    body = json.dumps({"model": config.LLM_MODEL, "stream": False}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(url, body), timeout=1800).read()
    except urllib.error.URLError as e:
        sys.exit(
            f"Ollama is not reachable ({e}). Start it with `ollama serve`, or set a key in .env."
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="bot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="download the models")
    ask = commands.add_parser("ask", help="ask one question, in any of six languages")
    ask.add_argument("question")
    search = commands.add_parser("search", help="only find help articles, without a language model")
    search.add_argument("question")
    commands.add_parser("demo", help="open the web demo")
    args = parser.parse_args()

    if args.command == "setup":
        for repository in models.FILES:
            print(f"{repository} ...")
            models.fetch(repository)
        if config.LLM_PROVIDER != "anthropic" and "localhost" in config.OPENAI_BASE_URL:
            print(f"{config.LLM_MODEL} through Ollama ...")
            pull_local_model()
        print("Ready. Try: uv run bot demo")
    elif args.command == "search":
        for hit in kb.knowledge_base().search(args.question):
            print(f"{hit.score:.3f}  {hit.chunk.title} > {hit.chunk.heading}  {hit.chunk.url}")
    elif args.command == "ask":
        answer = bot.reply(args.question)
        label = answer.status + (f": {answer.reason}" if answer.reason else "")
        print(f"[{config.LANGUAGES[answer.language]}, {label}]\n{answer.text}")
        if answer.status == "handoff":
            handoff.save(handoff.record(args.question, answer))
            print(f"(hand-over record written to {config.HANDOFF_FILE.relative_to(config.ROOT)})")
    elif args.command == "demo":
        # Streamlit listens on every network interface by default; a local demo should not.
        app = config.ROOT / "app.py"
        command = [sys.executable, "-m", "streamlit", "run", str(app), "--server.address=localhost"]
        sys.exit(subprocess.call(command))
