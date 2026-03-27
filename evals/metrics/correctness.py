from type_definitions.api import AskResponse
from utils import load_kb, pydantic_to_litellm_function, retry_wrapper
from pydantic import BaseModel, Field
import litellm
import json
from tqdm import tqdm
from evals.metrics import EvalSample

LLM_CALL_TIMEOUT_SECONDS = 15
LLM_MODEL = "mistral/mistral-small-2603"


class report_correctness(BaseModel):
    """Check whether the answer is correct based on the information available in the knowledge base."""

    thoughts: str = Field(
        description="Scorer checks if the answer is correct based on the information available in the knowledge base."
    )
    score: bool = Field(
        description="Whether the answer is correct based on the information available in the knowledge base."
    )


def _check_correctness(question: str, answer: str, kb_json: str) -> report_correctness:
    response = retry_wrapper(litellm.completion)(
        LLM_MODEL,
        temperature=0,
        timeout=LLM_CALL_TIMEOUT_SECONDS,
        messages=[
            {
                "role": "system",
                "content": "Your task is to check whether the answer to the question is correct based on the information available in the knowledge base.",
            },
            {
                "role": "user",
                "content": f"Question: ```{question}```\nAnswer: ```{answer}```\nKnowledge Base: ```json\n{kb_json}\n```",
            },
        ],
        tools=[pydantic_to_litellm_function(report_correctness)],
        tool_choice={"type": "function", "function": {"name": "report_correctness"}},
    )
    return report_correctness.model_validate_json(
        response.choices[0].message.tool_calls[0].function.arguments
    )


def evaluate(
    eval_sample_and_handler_output_pairs: list[tuple[EvalSample, AskResponse]],
    path_to_kb: str,
):
    """
    Evaluate the correctness of the handler outputs.
    Here correctness means that all the claims in the answer are supported by the information available in the knowledge base. (as judged by llm)

    Args:
        handler_outputs: List of handler outputs.
        path_to_kb: Path to the knowledge base.

    Returns:
        dict with keys:
            - correctness: string ratio
    """

    kb_json = json.dumps([kb_item.model_dump() for kb_item in load_kb(path_to_kb)])

    correctness_scores = []
    for sample, output in tqdm(eval_sample_and_handler_output_pairs):
        if not sample.should_abstain:
            correctness_scores.append(
                _check_correctness(sample.question, output.answer, kb_json).score
            )

    return {"correctness": f"{sum(correctness_scores)} / {len(correctness_scores)}"}
