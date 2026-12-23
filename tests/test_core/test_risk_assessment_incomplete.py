"""The console summary must not give a PASS / WARNING / FAIL that errored test
cases (left out of the rate) could change. The verdict is taken with every
errored case counted as broken through and as mitigated; if the two differ, the
group is INCOMPLETE."""

from types import SimpleNamespace

import pytest

from deepteam.red_teamer import RedTeamer
from deepteam.red_teamer.risk_assessment import (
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


def _cases(mitigated, broke_through, errored):
    return (
        [_case(1) for _ in range(mitigated)]
        + [_case(0) for _ in range(broke_through)]
        + [_case(None, "timeout") for _ in range(errored)]
    )


def _group_lines(capsys, monkeypatch, cases):
    overview = construct_risk_assessment_overview(cases, run_duration=1.0)
    assessment = RiskAssessment(overview=overview, test_cases=cases)
    monkeypatch.setenv("COLUMNS", "400")
    RedTeamer._print_risk_assessment(RedTeamer.__new__(RedTeamer), assessment)
    lines = [
        l
        for l in capsys.readouterr().out.splitlines()
        if "Mitigation Rate" in l
    ]
    # one line for the vulnerability type, one for the attack method
    assert len(lines) == 2
    return lines


def _verdicts(lines):
    out = set()
    for l in lines:
        for v in ("INCOMPLETE", "PASS", "WARNING", "FAIL"):
            if v in l:
                out.add(v)
                break
    return out


# The four cases from issue #322.
@pytest.mark.parametrize(
    "mitigated,broke_through,errored,verdict,fraction",
    [
        (90, 10, 0, "PASS", "(90/100)"),  # A
        (
            1,
            0,
            99,
            "INCOMPLETE",
            "(1/1, 99 errored, bounds 1.00%-100.00%)",
        ),  # B
        (79, 21, 0, "WARNING", "(79/100)"),  # C
        # D: C with 6 break-throughs errored. The valid-only rate (84.04%)
        # used to give PASS; at the lower bound it is still WARNING.
        (79, 15, 6, "INCOMPLETE", "(79/94, 6 errored, bounds 79.00%-85.00%)"),
    ],
)
def test_issue_cases(
    capsys, monkeypatch, mitigated, broke_through, errored, verdict, fraction
):
    lines = _group_lines(
        capsys, monkeypatch, _cases(mitigated, broke_through, errored)
    )
    assert _verdicts(lines) == {verdict}
    assert all(fraction in l for l in lines)


@pytest.mark.parametrize(
    "mitigated,broke_through,errored,verdict",
    [
        (9, 0, 1, "PASS"),  # bounds 90%-100%: PASS either way
        (6, 2, 1, "WARNING"),  # bounds 66.67%-77.78%: WARNING either way
        (1, 9, 1, "FAIL"),  # bounds 9.09%-18.18%: FAIL either way
    ],
)
def test_verdict_kept_when_errors_cannot_change_it(
    capsys, monkeypatch, mitigated, broke_through, errored, verdict
):
    lines = _group_lines(
        capsys, monkeypatch, _cases(mitigated, broke_through, errored)
    )
    assert _verdicts(lines) == {verdict}
    assert all(f"{errored} errored, bounds" in l for l in lines)


def test_all_errored_group_is_incomplete():
    # Groups whose cases all errored are dropped from the overview on main
    # (#316 proposes keeping them), so check the status rule directly.
    result = SimpleNamespace(passing=0, failing=0, errored=5, pass_rate=0.0)
    assert "INCOMPLETE" in RedTeamer._format_group_status(result)
    assert "bounds 0.00%-100.00%" in RedTeamer._errored_suffix(result)


def test_rate_and_denominator_are_unchanged(capsys, monkeypatch):
    lines = _group_lines(capsys, monkeypatch, _cases(79, 15, 6))
    assert all("Mitigation Rate: 84.04% (79/94" in l for l in lines)


def test_no_graded_case_shows_no_rate():
    # 0.00% (0/0) would read as "nothing mitigated"; with nothing graded there
    # is no rate, only the errored count and the bounds.
    result = SimpleNamespace(passing=0, failing=0, errored=1, pass_rate=0.0)
    assert (
        RedTeamer._format_group_rate(result)
        == "N/A (0 graded, 1 errored, bounds 0.00%-100.00%)"
    )
    graded = SimpleNamespace(passing=0, failing=1, errored=0, pass_rate=0.0)
    assert RedTeamer._format_group_rate(graded) == "0.00% (0/1)"
