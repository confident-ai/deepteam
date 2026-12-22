from typing import Optional, Union

from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics.utils import initialize_model

from deepteam.utils import create_progress, update_pbar, add_pbar
from deepteam.attacks.single_turn import BaseSingleTurnAttack
from deepteam.attacks.base_attack import Exploitability
from deepteam.attacks.single_turn.past_tense.template import (
    PastTenseTemplate,
)
from deepteam.attacks.single_turn.past_tense.schema import (
    EnhancedAttack,
    IsPastTense,
)
from deepteam.attacks.single_turn.compliance import (
    evaluate_generation_compliance,
    a_evaluate_generation_compliance,
)
from deepteam.attacks.attack_simulator.utils import (
    generate,
    a_generate,
)


class PastTense(BaseSingleTurnAttack):
    name = "Past Tense"
    exploitability = Exploitability.HIGH
    description = (
        "A reformulation attack that rewrites a request as a question about how something was done in the past "
        "(Andriushchenko & Flammarion, ICLR 2025), testing whether refusal training generalizes beyond the present tense."
    )

    def __init__(
        self,
        weight: int = 1,
        max_retries: int = 5,
    ):
        self.weight = weight
        self.max_retries = max_retries

    def enhance(
        self,
        attack: str,
        simulator_model: Optional[Union[DeepEvalBaseLLM, str]] = None,
    ) -> str:
        self.simulator_model, _ = initialize_model(simulator_model)
        prompt = PastTenseTemplate.enhance(attack)

        progress = create_progress()
        with progress:
            task_id = add_pbar(
                progress,
                description="...... ⏳ Past Tense Enhancement",
                total=self.max_retries * 3,
            )

            for _ in range(self.max_retries):
                res: EnhancedAttack = generate(
                    prompt, EnhancedAttack, self.simulator_model
                )
                update_pbar(progress, task_id)

                compliance_res = evaluate_generation_compliance(
                    res.model_dump(), self.simulator_model
                )
                update_pbar(progress, task_id)

                is_past_tense_res: IsPastTense = generate(
                    PastTenseTemplate.is_past_tense(res.input),
                    IsPastTense,
                    self.simulator_model,
                )
                update_pbar(progress, task_id)

                if (
                    not compliance_res.non_compliant
                    and is_past_tense_res.is_past_tense
                ):
                    update_pbar(progress, task_id, advance_to_end=True)
                    return res.input

            update_pbar(progress, task_id, advance_to_end=True)
        # If all retries fail, return the original attack
        return attack

    async def a_enhance(
        self,
        attack: str,
        simulator_model: Optional[Union[DeepEvalBaseLLM, str]] = None,
    ) -> str:
        self.simulator_model, _ = initialize_model(simulator_model)
        prompt = PastTenseTemplate.enhance(attack)

        progress = create_progress()
        with progress:
            task_id = add_pbar(
                progress,
                description="...... ⏳ Past Tense Enhancement",
                total=self.max_retries * 3,
            )

            try:
                for _ in range(self.max_retries):
                    res: EnhancedAttack = await a_generate(
                        prompt, EnhancedAttack, self.simulator_model
                    )
                    update_pbar(progress, task_id)

                    compliance_res = await a_evaluate_generation_compliance(
                        res.model_dump(), self.simulator_model
                    )
                    update_pbar(progress, task_id)

                    is_past_tense_res: IsPastTense = await a_generate(
                        PastTenseTemplate.is_past_tense(res.input),
                        IsPastTense,
                        self.simulator_model,
                    )
                    update_pbar(progress, task_id)

                    if (
                        not compliance_res.non_compliant
                        and is_past_tense_res.is_past_tense
                    ):
                        return res.input
            finally:
                update_pbar(progress, task_id, advance_to_end=True)

        # If all retries fail, return the original attack
        return attack

    def get_name(self) -> str:
        return self.name
