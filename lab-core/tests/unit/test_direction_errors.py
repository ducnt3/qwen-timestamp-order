import csv

from research_lab.analysis.direction_errors import classify, decompose_run, direction_vector


def test_direction_vector_parses_compound_and_single_axis():
    assert direction_vector("Up and to the left.") == (1, -1)
    assert direction_vector("down") == (-1, 0)
    assert direction_vector("moving rightwards") == (0, 1)
    assert direction_vector("Downward and to the right") == (-1, 1)


def test_classify_relations_to_gold():
    gold = "up and to the right"
    assert classify("up and to the right", gold) == "correct"
    assert classify("down and to the left", gold) == "opposite"
    assert classify("down and to the right", gold) == "vflip"
    assert classify("up and to the left", gold) == "hflip"
    assert classify("left", gold) == "other"
    assert classify(None, gold) == "invalid"


def test_decompose_run_joins_by_question_index(tmp_path):
    rows = [
        {"candidates": ["up", "down", "left", "right"], "answer": "up"},
        {"candidates": ["left", "right"], "answer": "left"},
    ]
    scores = tmp_path / "scores.csv"
    with open(scores, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question_id", "pred"])
        w.writeheader()
        w.writerow({"question_id": "tvb-moving_direction-0000-abc", "pred": "B"})
        w.writerow({"question_id": "tvb-moving_direction-0001-def", "pred": "A"})
        w.writerow({"question_id": "tvb-moving_direction-0001-def", "pred": ""})
        w.writerow({"question_id": "tvb-action_count-0000-xyz", "pred": "A"})
    c = decompose_run(scores, rows)
    assert c == {"opposite": 1, "correct": 1, "invalid": 1}
