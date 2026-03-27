from pydantic import BaseModel


class EvalSample(BaseModel):
    """A single evaluation sample with question metadata and handler outputs."""

    id: str
    question: str
    intent_type: str
    difficulty: str
    should_abstain: bool
    primary_categories: list[str]
