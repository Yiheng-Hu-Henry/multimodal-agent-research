import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_lab.agent import parse_action, run_task  # noqa: E402
from agent_lab.benchmark import build_tasks, format_table, run_benchmark  # noqa: E402
from agent_lab.clients import ScriptedPlanner  # noqa: E402
from agent_lab.config import ModelSpec, Task  # noqa: E402
from agent_lab.tools import (  # noqa: E402
    calculator,
    call_tool,
    lookup,
    tool_help,
    word_count,
)

SPEC = ModelSpec("small", tokens_per_sec=100.0)


class ToolTests(unittest.TestCase):
    def test_calculator_precedence(self):
        self.assertEqual(calculator("(12 + 8) * 3"), "60")
        self.assertEqual(calculator("2 + 3 * 4"), "14")
        self.assertEqual(calculator("2 ** 10 - 24"), "1000")

    def test_calculator_rejects_code(self):
        with self.assertRaises((ValueError, SyntaxError)):
            calculator("__import__('os').system('echo hi')")

    def test_word_count_and_lookup(self):
        self.assertEqual(word_count("the quick brown fox"), "4")
        self.assertEqual(lookup("Tongji"), "Tongji University")
        self.assertEqual(lookup("atlantis"), "unknown")

    def test_call_tool_dispatch_and_errors(self):
        self.assertEqual(call_tool("calc(1 + 2)"), "3")
        self.assertEqual(call_tool("wc(a b c)"), "3")
        with self.assertRaises(ValueError):
            call_tool("nope(1)")
        with self.assertRaises(ValueError):
            call_tool("calc(1 + 2")

    def test_tool_help_lists_all_tools(self):
        help_text = tool_help()
        for name in ("calc", "wc", "lookup"):
            self.assertIn(name, help_text)


class AgentLoopTests(unittest.TestCase):
    def test_parse_action(self):
        self.assertEqual(parse_action("TOOL: calc(1+1)"), ("TOOL", "calc(1+1)"))
        self.assertEqual(parse_action("FINAL: 42"), ("FINAL", "42"))
        self.assertEqual(parse_action("hmm"), ("UNKNOWN", "hmm"))

    def test_scripted_planner_solves_all_builtin_tasks(self):
        client = ScriptedPlanner()
        for task in build_tasks():
            result = run_task(task, client, SPEC)
            self.assertTrue(result.success, (task.task_id, result.answer))
            self.assertEqual(len(result.trace), 1)
            self.assertEqual(result.steps, 2)

    def test_latency_and_token_accounting(self):
        task = Task("t", "calc: 1 + 1", "2")
        result = run_task(task, ScriptedPlanner(), SPEC)
        self.assertGreater(result.tokens, 0)
        # 2 model calls worth of decode time + 1 tool call overhead
        self.assertGreater(result.latency_ms, 2.0)
        slow = run_task(task, ScriptedPlanner(), ModelSpec("slow", tokens_per_sec=10.0))
        self.assertGreater(slow.latency_ms, result.latency_ms)

    def test_max_steps_is_enforced(self):
        class LoopingClient:
            def act(self, messages, spec):
                return "TOOL: calc(1 + 1)", 4

        result = run_task(Task("t", "loop", "2"), LoopingClient(), SPEC, max_steps=3)
        self.assertFalse(result.success)
        self.assertEqual(len(result.trace), 3)

    def test_tool_error_is_fed_back_to_the_model(self):
        class BadToolClient:
            def __init__(self):
                self.calls = 0

            def act(self, messages, spec):
                self.calls += 1
                if self.calls == 1:
                    return "TOOL: nope(1)", 3
                return "FINAL: 1", 2

        result = run_task(Task("t", "x", "1"), BadToolClient(), SPEC)
        self.assertTrue(result.trace[0].observation.startswith("ERROR"))
        self.assertTrue(result.success)


class BenchmarkTests(unittest.TestCase):
    def test_success_and_latency_ordering(self):
        models = [
            ModelSpec("fast", tokens_per_sec=200.0),
            ModelSpec("slow", tokens_per_sec=20.0),
        ]
        summaries = run_benchmark(ScriptedPlanner(), models=models)
        self.assertEqual([s.model for s in summaries], ["fast", "slow"])
        self.assertTrue(all(s.success_rate == 1.0 for s in summaries))
        self.assertLess(summaries[0].mean_latency_ms, summaries[1].mean_latency_ms)

    def test_table_and_tasks(self):
        summaries = run_benchmark(ScriptedPlanner(), models=[SPEC])
        table = format_table(summaries)
        self.assertIn("mean_ms", table)
        self.assertIn("small", table)
        self.assertEqual(len(build_tasks()), 4)


if __name__ == "__main__":
    unittest.main()
