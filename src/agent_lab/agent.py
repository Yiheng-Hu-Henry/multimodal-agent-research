"""Minimal ReAct-style agent loop with latency accounting.

The loop is model-agnostic: a client only has to return `(text, tokens_used)`
for a message history. `ScriptedPlanner` is an offline stand-in used in tests
and smoke runs; `OpenAICompatibleClient` talks to any server exposing
`/v1/chat/completions` (vLLM, SGLang, ...).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Protocol, Tuple

from .config import ModelSpec, Task
from .tools import call_tool, tool_help


class ModelClient(Protocol):
    def act(self, messages: List[Dict[str, str]], spec: ModelSpec) -> Tuple[str, int]:
        """Return (assistant_text, output_tokens)."""


@dataclass
class Step:
    index: int
    action: str
    observation: str


@dataclass
class RunResult:
    task_id: str
    model: str
    success: bool
    steps: int
    tokens: int
    latency_ms: float
    answer: str
    trace: List[Step] = field(default_factory=list)


def parse_action(text: str) -> Tuple[str, str]:
    """Parse `TOOL: name(arg)` / `FINAL: answer` out of a model reply."""
    stripped = text.strip()
    if stripped.startswith("FINAL:"):
        return "FINAL", stripped[len("FINAL:") :].strip()
    if stripped.startswith("TOOL:"):
        return "TOOL", stripped[len("TOOL:") :].strip()
    return "UNKNOWN", stripped


def system_prompt() -> str:
    return (
        "You are an agent that solves tasks step by step.\n"
        "Reply with exactly one line, either\n"
        "  TOOL: <tool>(<argument>)\n"
        "  FINAL: <answer>\n"
        "Available tools:\n" + tool_help()
    )


def run_task(
    task: Task,
    client: ModelClient,
    spec: ModelSpec,
    max_steps: int = 6,
    tool_overhead_ms: float = 2.0,
) -> RunResult:
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": task.prompt},
    ]
    trace: List[Step] = []
    total_tokens = 0
    total_latency = 0.0
    answer = ""

    for step_idx in range(max_steps):
        text, tokens = client.act(messages, spec)
        tokens = min(tokens, spec.max_tokens)
        total_tokens += tokens
        total_latency += spec.decode_ms(tokens)

        kind, payload = parse_action(text)
        messages.append({"role": "assistant", "content": text})

        if kind == "FINAL":
            answer = payload
            break

        if kind == "TOOL":
            try:
                observation = call_tool(payload)
            except ValueError as exc:
                observation = f"ERROR: {exc}"
            total_latency += tool_overhead_ms
            trace.append(Step(step_idx, payload, observation))
            messages.append({"role": "tool", "content": observation})
            continue

        messages.append({"role": "user", "content": "Reply with TOOL: ... or FINAL: ..."})

    success = answer.strip().lower() == task.expected.strip().lower()
    return RunResult(
        task_id=task.task_id,
        model=spec.name,
        success=success,
        steps=len(trace) + (1 if answer else 0),
        tokens=total_tokens,
        latency_ms=round(total_latency, 2),
        answer=answer,
        trace=trace,
    )
