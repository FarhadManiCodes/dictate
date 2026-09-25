import pytest

from dictate.text import apply_replacements

RULES = {"Papis ask": "papis-ask", "papis": "papis", "puppies": "papis"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Use Papis ask and Papis.", "Use papis-ask and papis."),
        ("in the puppies library", "in the papis library"),
        ("hotpuppies stay", "hotpuppies stay"),
        ("nothing to do", "nothing to do"),
    ],
)
def test_apply_replacements(text, expected):
    assert apply_replacements(text, RULES) == expected


def test_no_rules_is_identity():
    assert apply_replacements("Same text.", {}) == "Same text."


def test_one_pass_does_not_chain_rules():
    assert apply_replacements("a b", {"a": "b", "b": "c"}) == "b c"


def test_case_folding_that_changes_length_does_not_crash():
    assert apply_replacements("İstanbul trip", {"istanbul": "IST"}) in ("İstanbul trip", "IST trip")


def test_whitespace_inside_a_phrase_is_flexible():
    assert apply_replacements("use Papis   ask now", {"papis ask": "papis-ask"}) == (
        "use papis-ask now"
    )
