import yaml

from supportbot import config, kb, models


def test_every_section_keeps_title_and_address():
    chunks = kb.load_chunks()
    assert len({c.article for c in chunks}) == 50
    for chunk in chunks:
        assert chunk.title and chunk.heading and chunk.text
        assert chunk.url.endswith(chunk.article)


def test_dev_questions_in_six_languages_find_their_english_article():
    items = yaml.safe_load((config.ROOT / "evals" / "dev.yaml").read_text(encoding="utf-8"))
    asked = [(q, i["article"]) for i in items if "article" in i for q in i["question"].values()]
    found = sum(a in {h.chunk.article for h in kb.knowledge_base().search(q)} for q, a in asked)
    assert len(asked) == 108
    assert found >= 84  # measured: 88; a lower number means search got worse


def test_a_vector_does_not_depend_on_the_other_texts():
    texts = ["How do I return a lamp?", "Kargo", "Скільки коштує доставка до Німеччини? " * 5]
    together = models.embedder().encode(texts, "query")
    alone = [models.embedder().encode([t], "query")[0] for t in texts]
    assert (together == alone).all()


def test_translation_keeps_names_and_both_sentences():
    """The tokenizer.json published with the model gets the first one wrong."""
    to_english = models.translator().to_english
    assert "Scotland" in to_english("Was kostet der Versand nach Schottland?")
    assert to_english("Ich habe eine Lampe. Kann ich sie umtauschen?").count(". ") == 1
