import pytest

from research_lab.datasets.base import assign_split, connected_groups, select_samples
from research_lab.datasets.tempcompass import parse_mc_answer, parse_mc_question, source_components

RAW = "What is the man doing in the video?\nA. dunking a basketball\nB. dribbling a basketball\nC. passing a basketball"


def test_parse_question_and_answer():
    stem, opts = parse_mc_question(RAW)
    assert stem == "What is the man doing in the video?" and len(opts) == 3
    assert parse_mc_answer("C. passing a basketball", opts) == ("C", "passing a basketball")


def test_inconsistent_answer_rejected():
    _, opts = parse_mc_question(RAW)
    with pytest.raises(ValueError):
        parse_mc_answer("A. passing a basketball", opts)


def test_groups_join_conflicting_variants():
    vids = ["111111", "222222", "111111_reverse", "111111_222222_0", "333333"]
    g = connected_groups(vids, {v: source_components(v) for v in vids})
    assert g["111111"] == g["222222"] == g["111111_reverse"] == g["111111_222222_0"] == "111111"
    assert g["333333"] == "333333"


def test_split_is_deterministic():
    assert assign_split("abc", 0.3, "s") == assign_split("abc", 0.3, "s")


def test_stratified_selection_is_subset_stable():
    from research_lab.datasets.base import Sample

    ss = [
        Sample(
            f"q{i:03d}",
            f"v{i}",
            f"v{i}",
            "x",
            "mc",
            ["a", "b", "c"][i % 3],
            "q",
            ["x", "y"],
            "A",
            "x",
            "u",
            split="dev",
        )
        for i in range(60)
    ]
    s10 = select_samples(ss, "dev", 9, "dim", 42)
    s30 = select_samples(ss, "dev", 30, "dim", 42)
    assert {s.question_id for s in s10} <= {s.question_id for s in s30}
    assert {s.dim for s in s10} == {"a", "b", "c"}
