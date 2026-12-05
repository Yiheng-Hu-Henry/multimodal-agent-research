"""Task and model-spec definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """A model configuration to evaluate."""

    name: str
    tokens_per_sec: float
    max_tokens: int = 256
    temperature: float = 0.0

    def decode_ms(self, tokens: int) -> float:
        """Simulated decode latency for `tokens` output tokens."""
        return tokens / self.tokens_per_sec * 1000.0


@dataclass(frozen=True)
class Task:
    """A single task for the agent to execute autonomously."""

    task_id: str
    prompt: str
    expected: str
