from type_definitions.api import AskResponse
from utils import load_kb, pydantic_to_litellm_function, retry_wrapper
from pydantic import BaseModel, Field
import litellm
from tqdm import tqdm

LLM_CALL_TIMEOUT_SECONDS = 15
LLM_MODEL = "mistral/mistral-small-2603"


class report_groundedness(BaseModel):
    """Check whether all claims in the answer are supported by the retrieved sources."""

    thoughts: str = Field(
        description="Scorer identifies all claims in the answer and checks if they are supported by the retrieved sources."
    )
    score: bool = Field(
        description="Whether all claims in the answer are supported by the retrieved sources."
    )


def _check_groundedness(answer: str, sources: list[str]) -> report_groundedness:
    response = retry_wrapper(litellm.completion)(
        LLM_MODEL,
        temperature=0,
        timeout=LLM_CALL_TIMEOUT_SECONDS,
        messages=[
            {
                "role": "system",
                "content": "Your task is to check whether all claims in the answer are supported by the retrieved sources.",
            },
            {
                "role": "user",
                "content": f"Answer: ```{answer}```\nSources: ```json\n{sources}\n```",
            },
        ],
        tools=[pydantic_to_litellm_function(report_groundedness)],
        tool_choice={"type": "function", "function": {"name": "report_groundedness"}},
    )
    return report_groundedness.model_validate_json(
        response.choices[0].message.tool_calls[0].function.arguments
    )


def evaluate(handler_outputs: list[AskResponse], path_to_kb: str):
    """
    Evaluate the groundedness of the handler outputs.
    Here groundedness means that all the claims in the answer are supported by the retrieved sources. (as judged by llm)

    Args:
        handler_outputs: List of handler outputs.
        path_to_kb: Path to the knowledge base.

    Returns:
        dict with keys:
            - groundedness: string ratio
    """

    kb_items = {kb_item.id: kb_item for kb_item in load_kb(path_to_kb)}

    groundedness_scores = []
    for output in tqdm(handler_outputs):
        used_items = [kb_items[x] for x in output.sources]
        if used_items:
            groundedness_scores.append(
                _check_groundedness(output.answer, used_items).score
            )
    return {"groundedness": f"{sum(groundedness_scores)} / {len(groundedness_scores)}"}
