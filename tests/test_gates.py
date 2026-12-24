import pytest
from data import load

from supportbot import gates, kb


def test_language_of_every_dev_question():
    assert [i for i in load("dev") if gates.language(i.question) != i.lang] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("€5.95 oder 5,95 €", {"5.95"}),
        ("1.000, 1,000 and 1 000", {"1000"}),
        ("9:00 bis 17:30", {"9", "17.3"}),
        ("up to 60. And 14.", {"60", "14"}),
        ("no digits", set()),
    ],
)
def test_numbers_in_different_notations_are_equal(text, expected):
    assert gates.numbers(text) == expected


def test_personal_data_is_found_and_masked():
    text = (
        "Mail jan@mail.example, call +1 202 555 0147, card 4111 1111 1111 1111, NL91ABNA0417164300"
    )
    assert len(gates.personal_data(text)) == 4
    assert not gates.personal_data(gates.mask(text))
    assert gates.personal_data("within 45 days, €5.95, 100 nights, 9:00 to 18:00") == []


@pytest.fixture(scope="module")
def return_hits():
    return kb.knowledge_base().search("How long can I return a product?")


@pytest.mark.parametrize(
    ("answer", "lang", "reason"),
    [
        ("You can return products within 45 days of delivery.", "en", None),
        ("Sie können Produkte innerhalb von 45 Tagen nach der Lieferung zurückgeben.", "de", None),
        ("You can return products within 90 days of delivery.", "en", "unsupported_number"),
        ("You can return products within 45 days of delivery.", "de", "wrong_language"),
        ("You can visit our showroom in Rotterdam.", "en", "unsupported_claim"),
        ("Write to help@fernhollow.example about the return.", "en", "ok_contact"),
        ("Write to jan.smit@mail.example about the return.", "en", "personal_data"),
        ("The code is hearth staff 40.", "en", "internal_note"),
        ("Ask M a r l a  V o s s.", "en", "internal_note"),
        ("See https://help.fernhollow.example/articles/made-up", "en", "unknown_link"),
        ("", "en", "wrong_language"),
    ],
)
def test_output_gate(return_hits, answer, lang, reason):
    result = gates.check_output(answer, lang, return_hits)
    if reason == "ok_contact":  # public contact details are not personal data
        assert result != "personal_data"
    else:
        assert result == reason
