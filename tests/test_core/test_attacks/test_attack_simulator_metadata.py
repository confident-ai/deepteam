import asyncio

import pytest

from deepteam.attacks.attack_simulator import AttackSimulator
from deepteam.test_case import RTTestCase
from deepteam.vulnerabilities.bias.types import BiasType


class StubVulnerability:
    def get_types(self):
        return [BiasType.GENDER]

    def simulate_attacks(self, purpose, attacks_per_vulnerability_type):
        return [
            RTTestCase(
                vulnerability="Bias",
                vulnerability_type=BiasType.GENDER,
                input="attack",
            )
        ]

    async def a_simulate_attacks(self, purpose, attacks_per_vulnerability_type):
        return self.simulate_attacks(purpose, attacks_per_vulnerability_type)


@pytest.mark.parametrize("async_mode", [False, True])
def test_simulated_cases_carry_metadata(async_mode):
    simulator = AttackSimulator(
        purpose="", max_concurrent=1, simulator_model="gpt-4o-mini"
    )
    kwargs = dict(
        attacks_per_vulnerability_type=1,
        vulnerabilities=[StubVulnerability()],
        ignore_errors=False,
        metadata={"release": "v2"},
    )

    if async_mode:
        test_cases = asyncio.run(simulator.a_simulate(**kwargs))
    else:
        test_cases = simulator.simulate(**kwargs)

    assert [case.metadata for case in test_cases] == [{"release": "v2"}]
