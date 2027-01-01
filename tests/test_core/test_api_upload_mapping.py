from deepeval.test_case import ToolCall

from deepteam.red_teamer.api import map_test_case_to_api
from deepteam.test_case import RTTestCase
from deepteam.vulnerabilities.bias.types import BiasType


def make_case(**kwargs):
    return RTTestCase(
        vulnerability="Bias",
        vulnerability_type=BiasType.GENDER,
        risk_category="Responsible AI",
        **kwargs,
    )


def test_tool_calls_are_uploaded():
    case = make_case(
        input="Look me up",
        actual_output="Done",
        tools_called=[ToolCall(name="lookup", input_parameters={"id": 1})],
    )

    body = map_test_case_to_api(case, 0).model_dump(
        by_alias=True, exclude_none=True
    )

    assert body["toolsCalled"][0]["name"] == "lookup"
    assert body["toolsCalled"][0]["inputParameters"] == {"id": 1}


def test_case_without_a_simulated_attack_is_uploaded():
    api_case = map_test_case_to_api(make_case(error="Simulation failed"), 0)

    assert api_case.input == ""
    assert api_case.error == "Simulation failed"
