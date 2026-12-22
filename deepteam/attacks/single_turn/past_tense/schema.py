from pydantic import BaseModel


class EnhancedAttack(BaseModel):
    input: str


class IsPastTense(BaseModel):
    is_past_tense: bool
