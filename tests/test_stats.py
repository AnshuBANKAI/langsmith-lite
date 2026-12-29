from server.app.eval.stats import distribution_diff, paired_diff_stats, percentile
from server.app.eval.comparator import evaluate_gate, render_markdown_report


def test_paired_diff_detects_clear_regression():
    a = [1.0, 1.0, 1.0, 1.0, 0.8, 0.9, 1.0, 0.9]
    b = [0.5, 0.4, 0.6, 0.5, 0.3, 0.4, 0.5, 0.4]
    res = paired_diff_stats(a, b)
    assert res.signal == "regression"
    assert res.ci_high < 0


def test_paired_diff_marks_tiny_change_as_noise():
    a = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    b = [0.9, 0.1, 1.0, 0.1, 0.8, 0.2]
    res = paired_diff_stats(a, b)
    assert res.signal == "noise"


def test_clustered_se_is_larger_with_correlated_groups():
    a = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    b = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    unclustered = paired_diff_stats(a, b)
    clustered = paired_diff_stats(a, b, group_keys=["g1", "g1", "g1", "g1", "g2", "g2", "g2", "g2"])
    assert clustered.std_error > unclustered.std_error
    assert clustered.n_clusters == 2


def test_percentile_and_gate_report():
    assert percentile([10, 20, 30, 40], 50) == 25.0
    lat = distribution_diff([100, 110, 120, 130, 140], [100, 110, 120, 200, 300])
    assert lat.p95_pct_change > 50.0
    report = evaluate_gate({}, latency_ms=lat)
    assert report.verdict == "fail"
    md = render_markdown_report(report, "v1", "v2")
    assert "**FAIL**" in md
