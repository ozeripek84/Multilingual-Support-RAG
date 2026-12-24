import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))


@pytest.fixture
def says():
    """A fake model that always writes the same draft and counts its calls."""
    from supportbot import llm

    def make(text):
        def complete(system, messages):
            complete.calls.append((system, messages))
            return llm.Completion(text)

        complete.calls = []
        return complete

    return make
