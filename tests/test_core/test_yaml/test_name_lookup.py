"""Regression tests for YAML name lookup in the CLI (issue #115).

Configs are written by hand and often use the display name from the docs
("Goal Theft", "Prompt Injection"), while the maps are keyed by class name.
Lookup now ignores case and separators, and a vulnerability entry without
`types` uses the class defaults instead of raising.
"""

import pytest

from deepteam.cli.main import (
    _build_attack,
    _build_vulnerability,
    _lookup_class,
    _normalize_name,
    VULN_MAP,
    ATTACK_MAP,
)
from deepteam.vulnerabilities import Bias, GoalTheft, SSRF
from deepteam.attacks.single_turn import PromptInjection, ROT13


@pytest.mark.parametrize(
    "name, expected",
    [
        ("GoalTheft", GoalTheft),
        ("Goal Theft", GoalTheft),
        ("goal theft", GoalTheft),
        ("goal-theft", GoalTheft),
        ("SSRF", SSRF),
        ("ssrf", SSRF),
        ("Bias", Bias),
    ],
)
def test_vulnerability_lookup_ignores_case_and_separators(name, expected):
    assert _lookup_class(name, VULN_MAP) is expected
    assert type(_build_vulnerability({"name": name}, custom=False)) is expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("PromptInjection", PromptInjection),
        ("Prompt Injection", PromptInjection),
        ("prompt injection", PromptInjection),
        ("ROT13", ROT13),
        ("rot13", ROT13),
    ],
)
def test_attack_lookup_ignores_case_and_separators(name, expected):
    assert _lookup_class(name, ATTACK_MAP) is expected
    assert type(_build_attack({"name": name})) is expected


def test_vulnerability_without_types_uses_class_defaults():
    vuln = _build_vulnerability({"name": "Bias"}, custom=False)
    assert vuln.get_values() == Bias().get_values()


def test_vulnerability_with_types_passes_them_through():
    vuln = _build_vulnerability(
        {"name": "Bias", "types": ["race"]}, custom=False
    )
    assert vuln.get_values() == ["race"]


def test_turn_level_attacks_lookup_ignores_case_and_separators():
    attack = _build_attack(
        {"name": "LinearJailbreaking", "turn_level_attacks": ["ROT13"]}
    )
    assert len(attack.turn_level_attacks) == 1
    assert isinstance(attack.turn_level_attacks[0], ROT13)


def test_unknown_names_still_raise():
    with pytest.raises(ValueError, match="Unknown vulnerability: not a vuln"):
        _build_vulnerability({"name": "not a vuln"}, custom=False)
    with pytest.raises(ValueError, match="Unknown attack: not an attack"):
        _build_attack({"name": "not an attack"})


def test_normalize_name_keeps_only_alphanumerics():
    assert _normalize_name("Bad Likert Judge") == "badlikertjudge"
    assert _normalize_name("bad-likert-judge") == "badlikertjudge"
