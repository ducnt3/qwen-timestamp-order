import pytest

from research_lab.config import SamplingConfig
from research_lab.sampling import permutation, plan_frames, uniform_indices


def test_uniform_segment_centres():
    assert uniform_indices(80, 8) == [5, 15, 25, 35, 45, 55, 65, 75]


def test_uniform_short_video_duplicates_counted():
    plan = plan_frames(3, SamplingConfig(frame_budget=8), "q")
    assert len(plan.content_indices) == 8 and plan.n_unique == 3


def test_reverse_positional_keeps_monotonic_clock():
    p = plan_frames(80, SamplingConfig(frame_budget=8, perturbation="reverse"), "q")
    assert p.content_indices == list(reversed(uniform_indices(80, 8)))
    assert p.clock_indices == uniform_indices(80, 8)


def test_reverse_source_clock_travels_with_frames():
    p = plan_frames(80, SamplingConfig(frame_budget=8, perturbation="reverse", timestamp_mode="source"), "q")
    assert p.clock_indices == p.content_indices


def test_reversed_clock_with_chronological_frames():
    p = plan_frames(80, SamplingConfig(frame_budget=8, timestamp_mode="reversed"), "q")
    assert p.content_indices == uniform_indices(80, 8)
    assert p.clock_indices == list(reversed(uniform_indices(80, 8)))


def test_shuffle_deterministic_and_non_identity():
    a, b = permutation(8, "shuffle", 1, "k"), permutation(8, "shuffle", 1, "k")
    assert a == b and a != list(range(8)) and sorted(a) == list(range(8))
    assert permutation(8, "shuffle", 1, "other") != a or permutation(8, "shuffle", 2, "k") != a


def test_reverse_blocks_keeps_within_patch_order():
    assert permutation(8, "reverse_blocks", 0, "k") == [6, 7, 4, 5, 2, 3, 0, 1]


def test_shuffle_blocks_moves_whole_patches_and_is_non_identity():
    for key in ["a", "b", "c"]:
        p = permutation(8, "shuffle_blocks", 1, key)
        assert sorted(p) == list(range(8)) and p != list(range(8))
        assert all(p[i] % 2 == 0 and p[i + 1] == p[i] + 1 for i in range(0, 8, 2))
    assert permutation(4, "shuffle_blocks", 1, "k") == [2, 3, 0, 1]


def test_block_source_clock_is_adjacent_pairs():
    p = plan_frames(80, SamplingConfig(frame_budget=8, perturbation="shuffle_blocks", timestamp_mode="source"), "q")
    c = p.clock_indices
    assert c == p.content_indices and all(c[i + 1] - c[i] == 10 for i in range(0, 8, 2))


def test_odd_budget_rejected():
    with pytest.raises(ValueError):
        SamplingConfig(frame_budget=7)


def test_trim_restarts_clock_at_clip_start():
    import numpy as np

    from research_lab.sampling.video_io import DecodedVideo, trim

    v = DecodedVideo(frames=np.zeros((100, 2, 2, 3), np.uint8), fps=10.0)
    t = trim(v, 2.0, 5.0)
    assert t.total_frames == 30 and t.fps == 10.0
    assert trim(v, None, None) is v
