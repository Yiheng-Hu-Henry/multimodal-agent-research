"""Model clients: an offline scripted planner and an OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Dict, List, Tuple

from .config import ModelSpec

_PREFIXES = {"calc": "calc", "wc": "wc", "lookup": "lookup"}


class ScriptedPlanner:
    """Deterministic offline stand-in for an LLM planner.

    It produces the same `TOOL:` / `FINAL:` protocol a model would produce, so
    the agent loop, tools and latency accounting can be exercised without a GPU.
    Token counts are a simple character/4 estimate.
    """

    def act(self, messages: List[Dict[str, str]], spec: ModelSpec) -> Tuple[str, int]:
        user = messages[1]["content"]
        tool_obs = [m["content"] for m in messages if m["role"] == "tool"]

        if tool_obs:
            reply = f"FINAL: {tool_obs[-1].strip()}"
        else:
            reply = self._first_action(user)

        tokens = max(1, len(reply) // 4 + 1)
        return reply, tokens

    @staticmethod
    def _first_action(prompt: str) -> str:
        match = re.match(r"^\s*(\w+):\s*(.+)$", prompt, flags=re.S)
        if not match:
            return "FINAL: unknown"
        kind, arg = match.group(1).lower(), match.group(2).strip()
        if kind not in _PREFIXES:
            return "FINAL: unknown"
        return f"TOOL: {kind}({arg})"


class OpenAICompatibleClient:
    """Calls an OpenAI-compatible `/v1/chat/completions` endpoint.

    Example:
        client = OpenAICompatibleClient("http://localhost:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct")
    """

    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def act(self, messages: List[Dict[str, str]], spec: ModelSpec) -> Tuple[str, int]:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        tokens = int(body.get("usage", {}).get("completion_tokens", max(1, len(text) // 4)))
        return text, tokens
