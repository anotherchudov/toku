import json
from pydantic import BaseModel
import tenacity
from typing import Callable, TypeVar, ParamSpec

from type_definitions.kb import KbItem


def load_kb(path_to_kb: str) -> list[KbItem]:
    """
    Load the knowledge base from a JSON file.
    """
    with open(path_to_kb, "r") as f:
        return [KbItem(**item) for item in json.load(f)]


def pydantic_to_litellm_function(model: type[BaseModel]):
    """
    Convert a Pydantic model to a Litellm function schema.
    """
    model_json = model.model_json_schema()

    # these can cause api issues according to gemini and also not needed
    model_json.pop("title", None)
    for prop in model_json.get("properties", {}).values():
        prop.pop("title", None)

    # redundant description field
    model_json.pop("description", None)

    return {
        "type": "function",
        "function": {
            "name": model.__name__,
            "description": model.__doc__ or "No description provided",
            "parameters": model_json,
        },
    }


# Define type variables
P = ParamSpec("P")
R = TypeVar("R")


def retry_wrapper(fn: Callable[P, R]) -> Callable[P, R]:
    return tenacity.retry(
        stop=tenacity.stop_after_attempt(10),
        wait=tenacity.wait_random_exponential(multiplier=2, min=2, max=30),
    )(fn)
