"""Scenario-level quality gate: decide which cleaned scenarios are usable for risk mining."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

MAX_EGO_INVALID_RATIO = 0.1  # more than 10% unusable ego velocity = unreliable ego motion
MIN_PASS_RATIO = 0.9         # a run where >10% of scenarios fail points at a data problem


def check_scenario(report: dict) -> list[str]:
    """Failure reasons for one cleaning report. Empty list = usable."""
    reasons = []
    if report["ego_rows"] < report["ego_expected_rows"]:
        reasons.append("ego_incomplete")
    if report["actor_rows_out"] == 0:
        reasons.append("no_dynamic_actors")
    if report["ego_rows"] and report["ego_velocity_invalid"] / report["ego_rows"] > MAX_EGO_INVALID_RATIO:
        reasons.append("ego_velocity_noisy")
    return reasons


def summarize(reports: Iterable[dict]) -> dict:
    total = passed = 0
    failures: Counter = Counter()
    for report in reports:
        total += 1
        found = check_scenario(report)
        failures.update(found)
        passed += not found
    ratio = passed / total if total else 0.0
    return {
        "total": total,
        "passed": passed,
        "pass_ratio": round(ratio, 4),
        "min_pass_ratio": MIN_PASS_RATIO,
        "failures": dict(failures),
        "ok": total > 0 and ratio >= MIN_PASS_RATIO,
    }
