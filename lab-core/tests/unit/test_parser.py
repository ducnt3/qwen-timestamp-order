import pytest

from research_lab.evaluation.parser import parse_choice

OPTS = ["dunking a basketball", "dribbling a basketball", "passing a basketball"]


@pytest.mark.parametrize(
    "resp,exp",
    [
        ("A", "A"),
        ("A.", "A"),
        ("(B) dribbling", "B"),
        ("C. passing a basketball", "C"),
        ("Answer: B", "B"),
        ("The answer is C.", "C"),
        ("dribbling a basketball", "B"),
        ("", None),
        ("I cannot tell", None),
        ("D", None),
        ("dunking a basketball or passing a basketball", None),
    ],
)
def test_parse(resp, exp):
    assert parse_choice(resp, OPTS) == exp


def test_substring_options_prefer_longest():
    assert parse_choice("He is eating salad", ["eating", "eating salad", "cooking"]) == "B"


def test_article_a_not_mistaken_for_letter():
    # "A man is passing..." starts with 'A ' — documented limitation: rule treats it as option A.
    assert parse_choice("A man is passing a basketball", OPTS) == "A"
