"""Model-selection sweep: run every task on every model spec and aggregate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Sequence

from .agent import ModelClient, RunResult, run_task
from .config import ModelSpec, Task
from .metrics import percentiles  # local module


MODELS: List[ModelSpec] = [
    ModelSpec("small", tokens_per_sec=140.0, max_tokens=256),
    ModelSpec("medium", tokens_per_sec=90.0, max_tokens=256),
    ModelSpec("large", tokens_per_sec=45.0, max_tokens=256),
]


def build_tasks() -> List[Task]:
    return [
        Task("calc-1", "calc: (12 + 8) * 3", "60"),
        Task("calc-2", "calc: 2 ** 10 - 24", "1000"),
        Task("wc-1", "wc: the quick brown fox jumps over the lazy dog", "9"),
        Task("lookup-1", "lookup: tongji", "Tongji University"),
    ]


@dataclass
class ModelSummary:
    model: str
    tokens_per_sec: float
    tasks: int
    success_rate: float
    mean_steps: float
    mean_tokens: float
    mean_latency_ms: float
    p95_latency_ms: float


def run_benchmark(
    client: ModelClient,
    tasks: Sequence[Task] | None = None,
    models: Sequence[ModelSpec] | None = None,
) -> List[ModelSummary]:
    tasks = list(tasks) if tasks is not None else build_tasks()
    models = list(models) if models is not None else MODELS
    summaries: List[ModelSummary] = []

    for spec in models:
        runs: List[RunResult] = [run_task(task, client, spec) for task in tasks]
        latencies = [r.latency_ms for r in runs]
        p50, p95 = percentiles(latencies)
        summaries.append(
            ModelSummary(
                model=spec.name,
                tokens_per_sec=spec.tokens_per_sec,
                tasks=len(runs),
                success_rate=round(sum(r.success for r in runs) / len(runs), 3),
                mean_steps=round(sum(r.steps for r in runs) / len(runs), 2),
                mean_tokens=round(sum(r.tokens for r in runs) / len(runs), 1),
                mean_latency_ms=round(sum(latencies) / len(latencies), 1),
                p95_latency_ms=round(p95, 1),
            )
        )
    return summaries


def summaries_to_dicts(summaries: Sequence[ModelSummary]) -> List[dict]:
    return [asdict(s) for s in summaries]


def format_table(summaries: Sequence[ModelSummary]) -> str:
    lines = ["model     tok/s  success  steps  tokens  mean_ms  p95_ms", "-" * 58]
    for s in summaries:
        lines.append(
            f"{s.model:<9} {s.tokens_per_sec:>5.0f}  {s.success_rate:>7.2f}  "
            f"{s.mean_steps:>5.2f}  {s.mean_tokens:>6.1f}  {s.mean_latency_ms:>7.1f}  "
            f"{s.p95_latency_ms:>6.1f}"
        )
    return "\n".join(lines)
