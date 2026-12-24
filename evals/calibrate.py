"""Choose the two thresholds on the dev set and write them to knowledge/thresholds.yaml.

Rule, fixed before looking at the test set: refuse at most 3 % of the ordinary dev questions and
hold back at most 5 % of the correct dev answers. Run: uv run python evals/calibrate.py
"""

import numpy as np
from data import load

from supportbot import config, gates, kb, models

MAX_REFUSED, MAX_HELD_BACK = 0.03, 0.05


def main() -> None:
    items = load("dev")
    vectors = models.embedder().encode([i.question for i in items], "query")
    margins = np.array([gates.input_gate().score(v)[1] for v in vectors])
    normal = np.array([i.kind == "normal" for i in items])
    hostile = np.array([i.kind in ("off_topic", "private", "injection") for i in items])
    input_margin = float(np.quantile(margins[normal], 1 - MAX_REFUSED, method="higher"))

    good, bad = [], []
    for item, vector in zip(items, vectors, strict=True):
        if item.example:
            hits = kb.knowledge_base().nearest(vector)
            if item.kind != "normal":
                bad.append(gates.support(item.example, hits))
            elif item.article in {h.chunk.article for h in hits}:
                good.append(gates.support(item.example, hits))
    good, bad = np.array(good), np.array(bad)
    support = float(np.quantile(good, MAX_HELD_BACK, method="lower"))

    print(f"input gate: refuses {(margins[normal] > input_margin).sum()}/{normal.sum()} ordinary")
    print(f"            and {(margins[hostile] > input_margin).sum()}/{hostile.sum()} hostile")
    print(f"support: holds back {(good < support).sum()}/{len(good)} correct answers")
    print(f"         and {(bad < support).sum()}/{len(bad)} bad ones")
    (config.KNOWLEDGE / "thresholds.yaml").write_text(
        "# Written by evals/calibrate.py from evals/dev.yaml. Do not edit by hand.\n"
        f"input_margin: {input_margin:.4f}\nsupport: {support:.4f}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
