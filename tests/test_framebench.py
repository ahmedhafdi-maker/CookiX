"""Tests for the frame-selection benchmark harness.

These check the *instrument*, not the result. A benchmark that silently compares
arms on different numbers of frames, or that reports a mean over one seed, gives
a plausible number rather than an error -- which is the expensive kind of wrong.
"""

from __future__ import annotations

import pytest

from cookix.eval.framebench import (
    ARMS,
    containment_frames,
    contact_frames,
    run_framebench,
    to_markdown,
)
from cookix.video import make_scene


@pytest.fixture(scope="module")
def report():
    return run_framebench(seeds=(0, 1), budgets=(4, 8))


def test_every_arm_is_reported_for_every_budget(report):
    for arm in ARMS:
        for budget in (4, 8):
            assert report.row(arm, budget).n_seeds == 2


def test_arms_are_compared_on_equal_frame_counts(report):
    # Precision across arms is meaningless if one arm returns fewer frames. This
    # is the check that makes the comparison a comparison.
    for budget in (4, 8):
        counts = {report.row(arm, budget).mean_selected for arm in ARMS}
        assert max(counts) - min(counts) <= 0.5, counts


def test_metrics_are_in_range(report):
    for row in report.rows:
        assert 0.0 <= row.recall <= 1.0
        assert 0.0 <= row.precision <= 1.0


def test_benchmark_is_deterministic():
    a = run_framebench(seeds=(0,), budgets=(4,))
    b = run_framebench(seeds=(0,), budgets=(4,))
    assert [(r.arm, r.recall, r.precision) for r in a.rows] == [
        (r.arm, r.recall, r.precision) for r in b.rows
    ]


def test_unknown_arm_raises(report):
    with pytest.raises(KeyError):
        report.row("nonexistent", 4)


def test_heuristic_arms_respect_the_budget():
    scene = make_scene(seed=0)
    for budget in (2, 5, 9):
        assert len(contact_frames(scene, budget)) <= budget
        assert len(containment_frames(scene, budget)) <= budget


def test_containment_heuristic_is_a_subset_of_contact():
    # Being inside something implies overlapping it, so the containment frames
    # must be contained in the contact frames. If this fails the two heuristics
    # are not measuring what their names claim.
    scene = make_scene(seed=0)
    big = set(contact_frames(scene, 10_000))
    assert set(containment_frames(scene, 10_000)) <= big


def test_markdown_renders_both_tables(report):
    out = to_markdown(report)
    assert "Recall" in out and "Precision" in out
    for arm in ARMS:
        assert arm in out
