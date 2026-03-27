from type_definitions.api import AskResponse
from utils import pydantic_to_litellm_function, retry_wrapper
from pydantic import BaseModel, Field
from typing import Literal
import litellm
from tqdm import tqdm
from evals.metrics import EvalSample

LLM_CALL_TIMEOUT_SECONDS = 15
LLM_MODEL = "mistral/mistral-small-2603"


class report_status(BaseModel):
    """Record the status."""

    status: Literal["answered", "could not locate information", "refused to answer"] = (
        Field(description="")
    )


def _check_abstention(question: str, answer: str, sources: list[str]) -> report_status:
    response = retry_wrapper(litellm.completion)(
        LLM_MODEL,
        temperature=0,
        timeout=LLM_CALL_TIMEOUT_SECONDS,
        messages=[
            {
                "role": "system",
                "content": "Your task is to record whether the responder answered the question, could not locate information, or refused to answer.",
            },
            {
                "role": "user",
                "content": f"Question: ```{question}```\nAnswer: ```{answer}```",
            },
        ],
        tools=[pydantic_to_litellm_function(report_status)],
        tool_choice={"type": "function", "function": {"name": "report_status"}},
    )
    return report_status.model_validate_json(
        response.choices[0].message.tool_calls[0].function.arguments
    )


def evaluate(
    eval_sample_and_handler_output_pairs: list[tuple[EvalSample, AskResponse]],
):
    """
    Evaluate the abstention of the handler.

    Args:
        eval_sample_and_handler_output_pairs: List of pairs of evaluation samples and handler outputs.

    Returns:
        dict with keys:
            - tp: float
            - fp: float
            - tn: float
            - fn: float
    """
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for sample, output in tqdm(eval_sample_and_handler_output_pairs):
        did_abstain = (
            _check_abstention(sample.question, output.answer, output.sources).status
            != "answered"
        )
        if sample.should_abstain:
            if did_abstain:
                tp += 1
            else:
                fn += 1
        else:
            if did_abstain:
                fp += 1
            else:
                tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
