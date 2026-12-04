import pytest

from terraria_rag.compare import bootstrap_ci, compare, mcnemar_midp, middle_95


@pytest.mark.parametrize("b, c, p", [
    (0, 0, 1.0),          # no disagreements: no evidence either way
    (5, 5, 1.0),          # balanced: no difference
    (10, 0, 2 * 0.5 * 0.5 ** 10),  # 10 vs 0: mid-p = 2 * (P(X=0) / 2)
    (0, 10, 2 * 0.5 * 0.5 ** 10),  # symmetric
    (1, 0, 0.5),          # one disagreement: mid-p = 2 * (P(X=0) / 2)
])
def test_mcnemar_midp(b, c, p):
    assert mcnemar_midp(b, c) == pytest.approx(p)


def test_mcnemar_noise_vs_real_difference():
    """Our two-seed noise (22 vs 18 flips) is not significant; 20 vs 4 is."""
    assert mcnemar_midp(18, 22) > 0.5
    assert mcnemar_midp(4, 20) < 0.01


def test_bootstrap_ci_is_repeatable_and_contains_the_mean():
    diffs = [0.1, -0.2, 0.0, 0.3, 0.1, -0.1, 0.2, 0.0]
    low, high = bootstrap_ci(diffs, samples=2000)
    assert (low, high) == bootstrap_ci(diffs, samples=2000)
    assert low <= sum(diffs) / len(diffs) <= high


def test_compare_pairs_shared_ids_only():
    a = {"q1": {"facts": 1.0}, "q2": {"facts": 0.0}, "only-a": {"facts": 1.0}}
    b = {"q1": {"facts": 1.0}, "q2": {"facts": 1.0}, "only-b": {"facts": 0.0}}
    report = "\n".join(compare(a, b, list_changes=True))
    assert report.startswith("2 shared questions")
    assert "better in B: q2" in report


def test_bootstrap_ci_of_a_constant_difference_is_that_difference():
    assert bootstrap_ci([0.5] * 4, samples=200) == (0.5, 0.5)


def test_middle_95_leaves_as_many_values_below_as_above():
    assert middle_95(list(range(1000))) == (25, 974)
    assert middle_95(list(range(40))) == (1, 38)


def _row(report, name):
    """The report line for one metric, split into its columns."""
    return next(line for line in report if line.startswith(name)).split()


def test_compare_counts_better_and_worse():
    a = {"q1": {"facts": 1.0}, "q2": {"facts": 0.0}, "q3": {"facts": 1.0}, "q4": {"facts": 1.0}}
    b = {"q1": {"facts": 1.0}, "q2": {"facts": 1.0}, "q3": {"facts": 0.0}, "q4": {"facts": 0.0}}
    report = compare(a, b, list_changes=True)
    # n, A, B, B-A, B better, B worse
    assert _row(report, "eval: all facts")[3:9] == ["4", "75%", "50%", "-25", "1", "2"]
    text = "\n".join(report)
    assert "better in B: q2" in text
    assert "worse in B:  q3, q4" in text


def test_compare_lists_a_dash_when_nothing_got_worse():
    a = {"q1": {"facts": 0.0}}
    b = {"q1": {"facts": 1.0}}
    assert "worse in B:  -" in "\n".join(compare(a, b, list_changes=True))


def test_compare_lists_changes_only_when_asked():
    a = {"q1": {"facts": 0.0}}
    b = {"q1": {"facts": 1.0}}
    assert "better in B" not in "\n".join(compare(a, b))


def test_compare_skips_questions_missing_a_metric_in_one_run():
    a = {"q1": {"facts": 1.0, "page_hit": True}, "q2": {"page_hit": True}}
    b = {"q1": {"facts": 0.5, "page_hit": True}, "q2": {"facts": 1.0, "page_hit": True}}
    report = compare(a, b)
    assert _row(report, "eval: all facts")[3] == "1"
    assert _row(report, "eval: fact share")[3] == "1"


@pytest.mark.parametrize("a_share, b_share, diff, star", [
    ([0.2] * 20, [0.7] * 20, "+0.500", True),     # clearly better
    ([0.7] * 20, [0.2] * 20, "-0.500", True),     # clearly worse
    ([0.5] * 20, [0.5] * 20, "+0.000", False),    # no change: interval [0, 0]
    ([0.4, 0.6] * 10, [0.6, 0.4] * 10, "+0.000", False),  # changes both ways
])
def test_compare_graded_difference_and_significance(a_share, b_share, diff, star):
    a = {f"q{i}": {"facts": x} for i, x in enumerate(a_share)}
    b = {f"q{i}": {"facts": y} for i, y in enumerate(b_share)}
    line = next(line for line in compare(a, b) if line.startswith("eval: fact share"))
    assert line.split()[6] == diff
    assert line.endswith(" *") == star
