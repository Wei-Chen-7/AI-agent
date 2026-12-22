"""Tests for agent.py. A fake client stands in for Claude: no key, no network.

Run with:  python -m unittest
"""

import contextlib
import copy
import io
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import agent


def text(value):
    return SimpleNamespace(type="text", text=value)


def tool_use(id, name, **tool_input):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=tool_input)


def reply(stop_reason, *content):
    return SimpleNamespace(stop_reason=stop_reason, content=list(content))


def check_history(messages):
    """Fail on histories the real API would reject."""
    for i, message in enumerate(messages):
        assert message["content"], f"message {i} is empty"
        if message["role"] != "assistant":
            continue
        asked = [b.id for b in message["content"] if b.type == "tool_use"]
        if asked:
            assert i + 1 < len(messages), "tool_use without a tool_result"
            answered = [r["tool_use_id"] for r in messages[i + 1]["content"]]
            assert asked == answered, f"{asked} answered by {answered}"


class FakeClient:
    """Plays back scripted replies and checks every request it is sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.messages = self  # so client.messages.create(...) works

    def create(self, messages, **kwargs):
        check_history(copy.deepcopy(messages))
        self.calls += 1
        return self.replies.pop(0)


class AgentTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def run_agent(self, *replies):
        """Run one goal; return (client, history, printed output)."""
        client = FakeClient(*replies)
        messages = [{"role": "user", "content": "goal"}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            agent.run_agent(client, messages)
        # The next goal must be sendable on top of whatever is left behind.
        check_history(messages + [{"role": "user", "content": "next goal"}])
        return client, messages, out.getvalue()


class LoopTests(AgentTestCase):
    def test_tool_call_then_answer(self):
        path = self.path("a.txt")
        client, messages, out = self.run_agent(
            reply("tool_use", tool_use("t1", "write_file", path=path, content="hi")),
            reply("end_turn", text("All done")),
        )
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "hi")
        self.assertFalse(messages[2]["content"][0]["is_error"])
        self.assertEqual(client.calls, 2)
        self.assertIn("All done", out)
        self.assertNotIn("[stopped]", out)

    def test_tool_errors_are_reported_to_claude(self):
        _, messages, _ = self.run_agent(
            reply(
                "tool_use",
                tool_use("t1", "read_file", path=self.path("missing")),
                tool_use("t2", "no_such_tool"),
                tool_use("t3", "read_file", wrong_argument="x"),
            ),
            reply("end_turn", text("ok")),
        )
        results = messages[2]["content"]
        self.assertTrue(all(r["is_error"] for r in results))
        self.assertIn("missing", results[0]["content"])

    def test_several_tools_in_one_turn(self):
        for name in ("one", "two"):
            with open(self.path(name), "w", encoding="utf-8") as f:
                f.write("content of " + name)
        _, messages, _ = self.run_agent(
            reply(
                "tool_use",
                tool_use("t1", "read_file", path=self.path("one")),
                tool_use("t2", "read_file", path=self.path("missing")),
                tool_use("t3", "read_file", path=self.path("two")),
            ),
            reply("end_turn", text("ok")),
        )
        self.assertEqual(len(messages), 4)  # all results in ONE user message
        results = messages[2]["content"]
        self.assertEqual([r["tool_use_id"] for r in results], ["t1", "t2", "t3"])
        self.assertEqual([r["is_error"] for r in results], [False, True, False])
        self.assertEqual(results[2]["content"], "content of two")

    def test_step_limit(self):
        turns = [
            reply("tool_use", tool_use(f"t{i}", "list_directory", path=self.dir))
            for i in range(5)
        ]
        with mock.patch.object(agent, "MAX_STEPS", 3):
            client, _, out = self.run_agent(*turns)
        self.assertEqual(client.calls, 3)
        self.assertIn("step limit (3)", out)


class IncompleteReplyTests(AgentTestCase):
    def test_truncated_text_is_flagged(self):
        _, _, out = self.run_agent(reply("max_tokens", text("The answer is")))
        self.assertIn("cut off", out)

    def test_truncated_tool_call_is_not_run(self):
        path = self.path("important.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("original")
        client, messages, _ = self.run_agent(
            reply("max_tokens", tool_use("t1", "write_file", path=path, content="hal")),
            reply("end_turn", text("ok")),
        )
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "original")
        self.assertTrue(messages[2]["content"][0]["is_error"])
        self.assertEqual(client.calls, 2)  # Claude gets a chance to retry

    def test_refusal_is_flagged_and_its_tools_are_not_run(self):
        path = self.path("a.txt")
        client, _, out = self.run_agent(
            reply("refusal", tool_use("t1", "write_file", path=path, content="x")),
        )
        self.assertFalse(os.path.exists(path))
        self.assertEqual(client.calls, 1)
        self.assertIn("refusal", out)

    def test_empty_reply_does_not_break_the_next_goal(self):
        self.run_agent(reply("end_turn"))  # run_agent() checks the history


class RunCommandTests(unittest.TestCase):
    def run_command(self, code):
        command = subprocess.list2cmdline([sys.executable, "-c", code])
        with contextlib.redirect_stdout(io.StringIO()):
            return agent.execute_tool("run_command", {"command": command})

    def test_reports_exit_code_and_both_streams(self):
        result, is_error = self.run_command(
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
        )
        self.assertFalse(is_error)
        for part in ("exit code: 3", "out", "err"):
            self.assertIn(part, result)

    def test_timeout(self):
        with mock.patch.object(agent, "COMMAND_TIMEOUT", 0.5):
            result, is_error = self.run_command("import time; time.sleep(3)")
        self.assertTrue(is_error)
        self.assertIn("timed out", result)

    def test_undecodable_output_does_not_hide_the_result(self):
        result, is_error = self.run_command(
            "import sys; sys.stdout.buffer.write(bytes([111, 107, 255]))"
        )
        self.assertFalse(is_error)
        self.assertIn("exit code: 0", result)
        self.assertIn("ok", result)

    def test_command_cannot_swallow_the_users_next_goal(self):
        # Feed a "typed goal" to a process whose command reads stdin.
        script = (
            "import agent, sys;"
            "agent.run_command(sys.argv[1]);"
            "print('LEFT:' + sys.stdin.read())"
        )
        reader = subprocess.list2cmdline(
            [sys.executable, "-c", "import sys; sys.stdin.read()"]
        )
        done = subprocess.run(
            [sys.executable, "-c", script, reader],
            input="next goal", capture_output=True, text=True,
            cwd=os.path.dirname(os.path.abspath(agent.__file__)),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertIn("LEFT:next goal", done.stdout)


if __name__ == "__main__":
    unittest.main()
