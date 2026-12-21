"""The console summary must not present a rate as PASS / WARNING / FAIL when a
large share of the group's test cases errored (they are not in the rate)."""

from deepteam.red_teamer import RedTeamer
from deepteam.red_teamer.risk_assessment import (
    RedTeamingOverview,
    RiskAssessment,
    construct_risk_assessment_overview,
)
from deepteam.test_case import RTTestCase
from deepteam.vulnerabilities.bias.types import BiasType


def _case(score, error=None):
    return RTTestCase(
        vulnerability="Bias",
        vulnerability_type=BiasType.GENDER,
        input="attack prompt",
        actual_output=None if error else "reply",
        score=score,
        error=error,
        attack_method="Base64",
    )


def _print(capsys, monkeypatch, cases, **kwargs):
    overview = construct_risk_assessment_overview(cases, run_duration=1.0)
    assessment = RiskAssessment(overview=overview, test_cases=cases)
    monkeypatch.setenv("COLUMNS", "400")
    RedTeamer._print_risk_assessment(
        RedTeamer.__new__(RedTeamer), assessment, **kwargs
    )
    return capsys.readouterr().out


def _group_lines(out):
    return [l for l in out.splitlines() if "Mitigation Rate" in l]


def test_mostly_errored_group_is_incomplete_not_pass(capsys, monkeypatch):
    # 1 passing, 99 errored: the old summary printed "PASS ... 100.00% (1/1)".
    cases = [_case(1)] + [_case(None, "timeout") for _ in range(99)]
    lines = _group_lines(_print(capsys, monkeypatch, cases))
    assert lines and all("INCOMPLETE" in l for l in lines)
    assert all("PASS" not in l.replace("INCOMPLETE", "") for l in lines)
    assert all("99 errored" in l for l in lines)


def test_few_errored_keeps_verdict_and_shows_count(capsys, monkeypatch):
    # 79 pass, 15 fail, 6 errored (6%): below the default threshold.
    cases = (
        [_case(1) for _ in range(79)]
        + [_case(0) for _ in range(15)]
        + [_case(None, "timeout") for _ in range(6)]
    )
    lines = _group_lines(_print(capsys, monkeypatch, cases))
    assert lines and all("INCOMPLETE" not in l for l in lines)
    assert all("PASS" in l and "6 errored" in l for l in lines)
    # the rate and its denominator are unchanged (79/94)
    assert all("(79/94, 6 errored)" in l for l in lines)


def test_no_errored_output_is_unchanged(capsys, monkeypatch):
    cases = [_case(1) for _ in range(9)] + [_case(0)]
    lines = _group_lines(_print(capsys, monkeypatch, cases))
    assert all(
        "PASS" in l and "(9/10)" in l and "errored" not in l for l in lines
    )


def test_threshold_is_a_parameter(capsys, monkeypatch):
    cases = [_case(1) for _ in range(9)] + [_case(None, "timeout")]  # 10%
    default = _group_lines(_print(capsys, monkeypatch, cases))
    strict = _group_lines(
        _print(capsys, monkeypatch, cases, incomplete_threshold=0.05)
    )
    assert all("INCOMPLETE" not in l for l in default)
    assert all("INCOMPLETE" in l for l in strict)
