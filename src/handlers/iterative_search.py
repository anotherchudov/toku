import json
from datetime import date
from pydantic import BaseModel, Field
from typing import Literal
import litellm
from handlers import BaseAskHandler
from type_definitions.api import AskRequest, AskResponse
from utils import pydantic_to_litellm_function, retry_wrapper
from retrieval import VectorSearchRetriever


MAX_NUM_SEARCHES = 3
# number of documents to retrieve per search
TOP_K = 3
LLM_CALL_TIMEOUT_SECONDS = 10


class step(BaseModel):
    """Choose your next action"""

    thoughts: str = Field(
        description="Assistant evaluates whether the question is in scope of the knowledge base and whether assistant should continue with searching the knowledge base or is ready to answer to the customer."
    )
    next_action: Literal["search", "respond"] = Field(
        description="Whether to search the knowledge base or respond to the customer."
    )
    search_query: str | None = Field(
        default=None,
        description="Only relevant if next_action is 'search'. The query to use to perform semantic search over the knowledge base.",
    )
    kb_items_to_use: list[str] = Field(
        default_factory=list,
        description="Only relevant if next_action is 'respond'. The json list of knowledge base item ids that will be used to answer the question. Assistant can only use the information from these items to answer the question, no guessing. If nothing is relevant, output an empty list.",
    )
    response: str | None = Field(
        default=None,
        description="""Only relevant if next_action is 'respond'.
The message to respond to the customer. It will be shown to the customer unedited, make sure it's proper.
If the question is out of scope, this message should indicate that in an appropriate customer facing way.
If the question is in scope but the knowledge base does not contain the answer, this message should indicate that in an appropriate customer facing way. You may not provide any advice if "kb_items_to_use" is empty.
If the question is in scope and the knowledge base contains the answer, this message should answer the customer question.""".strip(),
    )


class IterativeSearchAskHandler(BaseAskHandler):
    def __init__(self, data_path: str):
        self.retriever = VectorSearchRetriever(data_path)

        self.system_prompt = f"""
You are helpful customer facing knowledge base assistant. You should answer customer questions using the supplied knowledge base.
If customer asks about topics outside the scope of the knowledge base, provide a polite response that you cannot answer the question as it is outside the scope of the knowledge base and offer your assistance on the topics that you can answer.
If the question is in scope of the Knowledge Base but the Knowledge Base does not appear to contain the answer, you shall indicate to the customer that you are unable to locate the information. In this case you must abstain from providing general advice or guessing. 
If the question is in scope and is answerable using the Knowledge Base items you have found, you shall list the relevant knowledge base items and answer the question.

During each step, you must call the `step` function to indicate whether you want to search the knowledge base or respond to the customer. If you decide to respond, you must make sure that the response is nonempty and otherwise appropriate

You have a maximum of {MAX_NUM_SEARCHES} searches. If you used all of them and still cannot answer the question, you shall respond to the customer that you are unable to locate the information and must abstain from providing general advice or guessing. You can only rely on the Knowledge Base items you have found.
""".strip()

        self.functions = [pydantic_to_litellm_function(step)]

    def try_answer(self, request: AskRequest) -> AskResponse:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Current date: {date.today()}"},
            {"role": "user", "content": request.question},
        ]

        # this is so that we don't duplciate the items in the prompt
        seen_kb_ids = set()

        # +1 so that we can respond after the last search
        num_steps_remaining = MAX_NUM_SEARCHES + 1
        while num_steps_remaining > 0:
            response = retry_wrapper(litellm.completion)(
                "mistral/mistral-small-2603",
                temperature=0,
                timeout=LLM_CALL_TIMEOUT_SECONDS,
                messages=messages,
                tools=self.functions,
                tool_choice={"type": "function", "function": {"name": "step"}},
            )
            print("Response is:", response)

            response_message = response.choices[0].message
            messages.append(response_message)

            tool_call = response_message.tool_calls[0]
            response_arguments = step.model_validate_json(tool_call.function.arguments)

            if response_arguments.next_action == "respond":
                return AskResponse(
                    answer=response_arguments.response,
                    sources=response_arguments.kb_items_to_use,
                )

            elif response_arguments.next_action == "search":
                num_steps_remaining -= 1
                search_query = response_arguments.search_query

                search_results = [
                    x
                    for x in self.retriever.search(search_query, top_k=TOP_K)
                    if x.id not in seen_kb_ids
                ]
                seen_kb_ids.update([x.id for x in search_results])

                serialized_results = (
                    json.dumps([x.model_dump(mode="json") for x in search_results])
                    if search_results
                    else "No new results found"
                )
                if num_steps_remaining == 1:
                    serialized_results += f"\n\n\nYou have searched {MAX_NUM_SEARCHES} times, now you must respond to the customer."

                messages.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": "step",
                        "content": serialized_results,
                    }
                )

        # we could've modified the prompt to ensure that the model always returns a response
        # but that would invalidate the prompt cache and appears to be not needed
        raise RuntimeError("Should have returned by now")
