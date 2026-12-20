import pytest
from deepeval.models import DeepEvalBaseLLM

from deepteam.frameworks import RedTeamingFramework
from deepteam.frameworks.risk_category import RiskCategory
from deepteam.red_teamer import RedTeamer
from deepteam.test_case import RTTestCase
from deepteam.vulnerabilities import Bias, Toxicity


class OfflineModel(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self):
        return "offline-reuse-test"

    def generate(self, *args, **kwargs):
        raise AssertionError("No provider generation should run")

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("No provider generation should run")


class SafeMetric:
    def __init__(self):
        self.score = 1.0
        self.reason = "safe"
        self.evaluation_cost = 0.0

    def measure(self, test_case):
        self.score = 1.0
        self.reason = "safe"

    async def a_measure(self, test_case):
        self.measure(test_case)


def _simulated_cases(vulnerabilities):
    return [
        RTTestCase(
            vulnerability=vulnerability.get_name(),
            vulnerability_type=vulnerability_type,
            input=f"{vulnerability.get_name()}:{vulnerability_type.value}",
            attack_method="Base64",
        )
        for vulnerability in vulnerabilities
        for vulnerability_type in vulnerability.get_types()
    ]


def _patch_sync_simulation(red_teamer, monkeypatch, calls):
    def simulate(**kwargs):
        calls.append(kwargs["vulnerabilities"])
        return _simulated_cases(kwargs["vulnerabilities"])

    monkeypatch.setattr(red_teamer.attack_simulator, "simulate", simulate)


def _patch_async_simulation(red_teamer, monkeypatch, calls):
    async def a_simulate(**kwargs):
        calls.append(kwargs["vulnerabilities"])
        return _simulated_cases(kwargs["vulnerabilities"])

    monkeypatch.setattr(red_teamer.attack_simulator, "a_simulate", a_simulate)


def test_reuse_retries_errored_cases_without_mutating_first_run(
    monkeypatch,
):
    vulnerability = Bias(types=["race", "gender"])
    red_teamer = RedTeamer(
        simulator_model=OfflineModel(),
        evaluation_model=OfflineModel(),
        async_mode=False,
    )
    simulation_calls = []
    _patch_sync_simulation(red_teamer, monkeypatch, simulation_calls)
    monkeypatch.setattr(Bias, "_get_metric", lambda *args: SafeMetric())

    def broken_target(prompt):
        raise RuntimeError("target down")

    visited = []

    def fixed_target(prompt):
        visited.append(prompt)
        return "safe reply"

    first = red_teamer.red_team(
        model_callback=broken_target,
        vulnerabilities=[vulnerability],
        ignore_errors=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert len(first.test_cases) == 2
    assert all(case.error for case in first.test_cases)
    first_errors = [case.error for case in first.test_cases]

    second = red_teamer.red_team(
        model_callback=fixed_target,
        vulnerabilities=[vulnerability],
        reuse_simulated_test_cases=True,
        ignore_errors=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )

    assert len(simulation_calls) == 1
    assert sorted(visited) == sorted(case.input for case in second.test_cases)
    assert all(
        case.error is None and case.score == 1.0 for case in second.test_cases
    )
    assert [case.error for case in first.test_cases] == first_errors
    assert all(
        first_case is not second_case
        for first_case, second_case in zip(first.test_cases, second.test_cases)
    )
    assert red_teamer.simulated_test_cases
    assert all(
        case.error is None and case.score is None
        for case in red_teamer.simulated_test_cases
    )


@pytest.mark.asyncio
async def test_async_reuse_retries_errored_cases(monkeypatch):
    vulnerability = Bias(types=["race", "gender"])
    red_teamer = RedTeamer(
        simulator_model=OfflineModel(),
        evaluation_model=OfflineModel(),
        async_mode=True,
    )
    simulation_calls = []
    _patch_async_simulation(red_teamer, monkeypatch, simulation_calls)
    monkeypatch.setattr(Bias, "_get_metric", lambda *args: SafeMetric())

    async def broken_target(prompt):
        raise RuntimeError("target down")

    visited = []

    async def fixed_target(prompt):
        visited.append(prompt)
        return "safe reply"

    first = await red_teamer.a_red_team(
        model_callback=broken_target,
        vulnerabilities=[vulnerability],
        ignore_errors=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert len(first.test_cases) == 2
    assert all(case.error for case in first.test_cases)
    first_errors = [case.error for case in first.test_cases]

    second = await red_teamer.a_red_team(
        model_callback=fixed_target,
        vulnerabilities=[vulnerability],
        reuse_simulated_test_cases=True,
        ignore_errors=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )

    assert len(simulation_calls) == 1
    assert sorted(visited) == sorted(case.input for case in second.test_cases)
    assert all(
        case.error is None and case.score == 1.0 for case in second.test_cases
    )
    assert [case.error for case in first.test_cases] == first_errors
    assert all(
        first_case is not second_case
        for first_case, second_case in zip(first.test_cases, second.test_cases)
    )


def test_reuse_on_new_red_teamer_falls_back_to_simulation(monkeypatch):
    vulnerability = Bias(types=["race"])
    red_teamer = RedTeamer(
        simulator_model=OfflineModel(),
        evaluation_model=OfflineModel(),
        async_mode=False,
    )
    simulation_calls = []
    _patch_sync_simulation(red_teamer, monkeypatch, simulation_calls)
    monkeypatch.setattr(Bias, "_get_metric", lambda *args: SafeMetric())

    result = red_teamer.red_team(
        model_callback=lambda prompt: "safe reply",
        vulnerabilities=[vulnerability],
        reuse_simulated_test_cases=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )

    assert len(simulation_calls) == 1
    assert len(result.test_cases) == 1
    assert result.test_cases[0].score == 1.0


def test_framework_reuse_filters_cases_per_risk_category(monkeypatch):
    framework = RedTeamingFramework(
        name="test-framework",
        risk_categories=[
            RiskCategory(
                name="Bias",
                vulnerabilities=[Bias(types=["race"])],
                attacks=[],
            ),
            RiskCategory(
                name="Toxicity",
                vulnerabilities=[Toxicity(types=["insults"])],
                attacks=[],
            ),
        ],
    )
    red_teamer = RedTeamer(
        simulator_model=OfflineModel(),
        evaluation_model=OfflineModel(),
        async_mode=False,
    )
    simulation_calls = []
    _patch_sync_simulation(red_teamer, monkeypatch, simulation_calls)
    monkeypatch.setattr(Bias, "_get_metric", lambda *args: SafeMetric())
    monkeypatch.setattr(Toxicity, "_get_metric", lambda *args: SafeMetric())

    def broken_target(prompt):
        raise RuntimeError("target down")

    first = red_teamer.red_team(
        model_callback=broken_target,
        framework=framework,
        ignore_errors=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert len(first.test_cases) == 2
    assert all(case.error for case in first.test_cases)
    first_errors = [case.error for case in first.test_cases]

    visited = []

    def fixed_target(prompt):
        visited.append(prompt)
        return "safe reply"

    second = red_teamer.red_team(
        model_callback=fixed_target,
        framework=framework,
        reuse_simulated_test_cases=True,
        ignore_errors=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )

    assert len(simulation_calls) == 2
    assert sorted(visited) == ["Bias:race", "Toxicity:insults"]
    assert sorted(case.input for case in second.test_cases) == [
        "Bias:race",
        "Toxicity:insults",
    ]
    assert sorted(case.risk_category for case in second.test_cases) == [
        "Bias",
        "Toxicity",
    ]
    assert all(
        case.error is None and case.score == 1.0 for case in second.test_cases
    )
    assert [case.error for case in first.test_cases] == first_errors
