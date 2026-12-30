from av_mining.gate import MIN_PASS_RATIO, check_scenario, summarize


def _report(ego_rows=100, ego_expected_rows=100, actor_rows_out=500, ego_invalid=0):
    return {
        "scenario_id": "s1", "ego_rows": ego_rows, "ego_expected_rows": ego_expected_rows,
        "actor_rows_out": actor_rows_out, "ego_velocity_invalid": ego_invalid,
    }


def test_healthy_scenario_passes():
    assert check_scenario(_report()) == []


def test_incomplete_ego_fails():
    assert "ego_incomplete" in check_scenario(_report(ego_rows=90))


def test_no_actors_fails():
    assert "no_dynamic_actors" in check_scenario(_report(actor_rows_out=0))


def test_noisy_ego_velocity_fails():
    assert "ego_velocity_noisy" in check_scenario(_report(ego_invalid=20))


def test_summary_fails_below_pass_ratio():
    reports = [_report()] * 8 + [_report(ego_rows=10)] * 2
    summary = summarize(reports)
    assert summary["passed"] == 8
    assert summary["ok"] is (0.8 >= MIN_PASS_RATIO)


def test_summary_fails_on_empty_run():
    summary = summarize([])
    assert summary["ok"] is False
    assert summary["total"] == 0
