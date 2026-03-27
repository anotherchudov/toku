from datetime import date
from pydantic import BaseModel, Field
import litellm
import json
from handlers import BaseAskHandler
from type_definitions.api import AskRequest, AskResponse
from utils import load_kb, pydantic_to_litellm_function, retry_wrapper

LLM_CALL_TIMEOUT_SECONDS = 10


class respond(BaseModel):
    """Respond to the customer"""

    in_scope_thoughts: str = Field(
        description="Assistant evaluates whether the question is in scope of the knowledge base."
    )
    in_scope: bool = Field(
        description="Whether the question is in scope of the knowledge base."
    )
    kb_thoughts: str = Field(
        description="Assistant identifies the relevant knowledge base items that will be used to answer the question."
    )
    kb_items_to_use: list[str] = Field(
        default_factory=list,
        description="The json list of knowledge base item ids that will be used to answer the question. Assistant can only use the information from these items to answer the question, no guessing. If nothing is relevant, output an empty list.",
    )
    message: str = Field(
        description="""
The message to respond to the customer. It will be shown to the customer unedited, make sure it's proper.
If the question is out of scope, this message should indicate that.
If the question is in scope but the knowledge base does not contain the answer, this message should indicate that.
If the question is in scope and the knowledge base contains the answer, this message should answer the customer question.""".strip()
    )


class InContextAskHandler(BaseAskHandler):
    def __init__(self, data_path: str):
        self.kb_json = json.dumps([x.model_dump() for x in load_kb(data_path)])

        self.system_prompt = f"""
You are helpful customer facing knowledge base assistant. You should answer customer questions using the supplied knowledge base.
If customer asks about topics outside the scope of the knowledge base, provide a polite response that you cannot answer the question as it is outside the scope of the knowledge base and offer your assistance on the topics that you can answer.
If the question is in scope of the Knowledge Base but the Knowledge Base does not contain the answer, you shall indicate to the customer that you are unable to locate the information.
If the question is in scope and is answerable using the Knowledge Base, you shall list the relevant knowledge base items and answer the question.

The Knowledge Base is as follows:
```json
{self.kb_json}
```

You must call the `respond` function to interact with the customer.
""".strip()

        self.functions = [pydantic_to_litellm_function(respond)]

    def try_answer(self, request: AskRequest) -> AskResponse:
        response = retry_wrapper(litellm.completion)(
            "mistral/mistral-small-2603",
            timeout=LLM_CALL_TIMEOUT_SECONDS,
            temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Current date: {date.today()}"},
                {"role": "user", "content": request.question},
            ],
            tools=self.functions,
            tool_choice={"type": "function", "function": {"name": "respond"}},
        )

        response_arguments = respond.model_validate_json(
            response.choices[0].message.tool_calls[0].function.arguments
        )

        return AskResponse(
            answer=response_arguments.message,
            sources=response_arguments.kb_items_to_use
            if response_arguments.in_scope
            else [],
        )
