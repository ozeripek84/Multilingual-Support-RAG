"""bot search "..." """

import argparse

from supportbot import kb


def main() -> None:
    parser = argparse.ArgumentParser(prog="bot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="find help articles, in any of six languages")
    search.add_argument("question")
    args = parser.parse_args()

    for hit in kb.knowledge_base().search(args.question):
        print(f"{hit.score:.3f}  {hit.chunk.title} > {hit.chunk.heading}  {hit.chunk.url}")
