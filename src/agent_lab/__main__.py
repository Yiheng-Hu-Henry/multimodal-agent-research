"""CLI: python -m agent_lab [--base-url URL] [--served-model NAME] [--json]."""

from __future__ import annotations

import argparse
import json
import sys

from .benchmark import format_table, run_benchmark, summaries_to_dicts
from .clients import OpenAICompatibleClient, ScriptedPlanner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent_lab",
        description="Agent task-execution harness: run tasks across model specs and measure latency.",
    )
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    parser.add_argument("--served-model", default="default", help="served model name when --base-url is given")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)

    if args.base_url:
        client = OpenAICompatibleClient(args.base_url, args.served_model)
    else:
        client = ScriptedPlanner()

    summaries = run_benchmark(client)
    if args.json:
        print(json.dumps(summaries_to_dicts(summaries), indent=2, ensure_ascii=False))
    else:
        print(format_table(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
