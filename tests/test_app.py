from streamlit.testing.v1 import AppTest

from supportbot import config, llm


def test_conversation_and_hand_over(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HANDOFF_FILE", tmp_path / "handoffs.jsonl")
    drafts = iter(["Yes, you can visit our showroom in Rotterdam."])
    monkeypatch.setattr(llm, "complete", lambda system, messages: llm.Completion(next(drafts)))
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception

    app.chat_input[0].set_value("Do you have a real shop where I can sit on the sofas?").run()
    assert not app.exception
    shown = " ".join(m.value for m in app.markdown)
    assert "Rotterdam" not in shown and "colleague" in shown

    app.button[0].click().run()
    assert not app.exception
    assert config.HANDOFF_FILE.exists() and app.success
