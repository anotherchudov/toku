"""
Evaluation runner.

Spins up main.py with each handler, collects predictions for all eval samples,
then scores each prediction with LLM-as-judge metrics. Outputs results to stdout.

Usage (from project root):
    python -m evals.run_evals
"""

import json
import subprocess
import sys
import time
from tqdm import tqdm
import os
import pickle

sys.path.insert(0, "src")
from type_definitions.api import AskResponse

import requests

from evals.metrics import EvalSample
from evals.metrics import correctness, groundedness, abstention, retreival_quality
import litellm

assert os.environ.get("MISTRAL_API_KEY")


litellm.num_retries = 5


EVAL_DATA_PATH = "data/evaluation_queries.json"
KNOWLEDGE_BASE_PATH = "data/knowledge_base.json"
PREDICTIONS_PATH = "predictions"

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8111
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}/"
HANDLERS = ["in_context", "iterative_search"]
STARTUP_TIMEOUT_SECONDS = 15
REQUEST_TIMEOUT_SECONDS = 60

if not os.path.exists(PREDICTIONS_PATH):
    os.makedirs(PREDICTIONS_PATH)


def load_eval_samples() -> list[EvalSample]:
    with open(EVAL_DATA_PATH, "r") as f:
        raw = json.load(f)
    return [EvalSample(**item) for item in raw]


def start_server(handler: str) -> subprocess.Popen:
    """Start main.py with the given handler and return the process."""
    process = subprocess.Popen(
        [
            sys.executable,
            "src/main.py",
            "--host",
            SERVER_HOST,
            "--port",
            str(SERVER_PORT),
            "--handler",
            handler,
        ],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    return process


def collect_predictions(
    handler_name: str,
    samples: list[EvalSample],
) -> dict[str, AskResponse]:
    """Send each sample to the running server and collect responses."""

    print(f"\n🚀 Starting server with handler: {handler_name}")
    process = start_server(handler_name)

    try:
        time.sleep(STARTUP_TIMEOUT_SECONDS)

        predictions: dict[str, AskResponse] = {}
        for sample in tqdm(samples):
            resp = requests.post(
                SERVER_URL,
                json={"question": sample.question},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            data = resp.json()
            predictions[sample.id] = AskResponse(
                answer=data["answer"],
                sources=data.get("sources", []),
            )

        print(f"  ✓ Collected {len(predictions)} predictions")
    finally:
        process.terminate()
        process.wait(timeout=10)
        print("  ✓ Server stopped")

    return predictions


def get_predictions(
    hander_name: str, samples: list[EvalSample]
) -> dict[str, AskResponse]:
    pickle_file = f"{PREDICTIONS_PATH}/{hander_name}.pkl"
    if os.path.exists(pickle_file):
        with open(pickle_file, "rb") as f:
            return pickle.load(f)
    else:
        predictions = collect_predictions(hander_name, samples)
        with open(pickle_file, "wb") as f:
            pickle.dump(predictions, f)
        return predictions


def main():
    samples = load_eval_samples()
    print(f"Loaded {len(samples)} evaluation samples")

    in_context_predictions = get_predictions("in_context", samples)
    iterative_search_predictions = get_predictions("iterative_search", samples)

    # here we assume that model with in-context kb used the correct sources
    # for every response
    print(
        "retreival_quality",
        retreival_quality.evaluate(
            zip(
                [in_context_predictions[x.id].sources for x in samples],
                [iterative_search_predictions[x.id].sources for x in samples],
            )
        ),
    )

    metrics = {}

    for handler_name, predictions in zip(
        ["in_context", "iterative_search"],
        [in_context_predictions, iterative_search_predictions],
    ):
        metrics[handler_name] = {}
        metrics[handler_name]["abstention"] = abstention.evaluate(
            zip(
                samples,
                [predictions[x.id] for x in samples],
            )
        )

        metrics[handler_name]["correctness"] = correctness.evaluate(
            zip(
                samples,
                [predictions[x.id] for x in samples],
            ),
            KNOWLEDGE_BASE_PATH,
        )

        metrics[handler_name]["groundedness"] = groundedness.evaluate(
            [predictions[x.id] for x in samples],
            KNOWLEDGE_BASE_PATH,
        )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
