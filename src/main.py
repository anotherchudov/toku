import uvicorn
from fastapi import FastAPI, HTTPException
import argparse

import os
from type_definitions.api import AskRequest, AskResponse
from handlers.iterative_search import IterativeSearchAskHandler
from handlers.in_context import InContextAskHandler

assert os.environ.get("MISTRAL_API_KEY")

app = FastAPI()


@app.post("/")
def ask(request: AskRequest) -> AskResponse:
    try:
        return ASK_HANDLER.try_answer(request)
    except Exception as e:
        print(f"Internal error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the FastAPI application with specific configurations"
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="The host IP to bind to"
    )
    parser.add_argument("--port", type=int, default=8000, help="The port to bind to")
    parser.add_argument(
        "--handler",
        type=str,
        default="iterative_search",
        help="The handler to use. Valid options: 'iterative_search', 'in_context'",
    )

    args = parser.parse_args()

    if args.handler == "iterative_search":
        ASK_HANDLER = IterativeSearchAskHandler("data/knowledge_base.json")
    elif args.handler == "in_context":
        ASK_HANDLER = InContextAskHandler("data/knowledge_base.json")
    else:
        raise ValueError(f"Unknown handler: {args.handler}")

    print(f"Starting server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
