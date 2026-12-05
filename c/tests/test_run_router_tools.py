"""`coli run --tools` (router_tools_cli.run), end to end: the real command against the scripted router of test_chat_router_tools.py.

    python -m unittest tests.test_run_router_tools

One question, one answer: the answer is the only thing on stdout; each tool call, the questions and what the model said before a tool are on stderr. The two
are captured apart, so what is checked is that `coli run --tools "..." > answer.txt` holds the answer alone."""
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import router_tools_cli as rt  # noqa: E402
from test_chat_router_tools import COLI, FULL, ScriptedRouter, tool  # noqa: E402


def run(args, stdin=None, timeout=120):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", NO_COLOR="1")
    done = subprocess.run([sys.executable, COLI, "run", *args], input=stdin if stdin is not None else "", capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout, env=env)
    return done.returncode, done.stdout, done.stderr


class RunTest(unittest.TestCase):
    def router(self, **kw):
        router = ScriptedRouter(**kw)
        self.addCleanup(router.close)
        return router

    def ask(self, router, *words, stdin=None):
        return run(["--attach", router.url, "--api-key", "k", "--tools", *words], stdin)      # --tools last: the word after it may be its groups

    def test_the_answer_is_alone_on_stdout_and_the_trace_is_on_stderr(self):
        router = self.router()
        code, out, err = self.ask(router, "please read the notes")
        self.assertEqual(code, 0, err)
        self.assertEqual(out, "The file says hello.\n")
        for shown in ("Let me look.", "files_read", "read-only", "19 chars", "tools · the router's own"):
            self.assertIn(shown, err)
            self.assertNotIn(shown, out)

    def test_the_request_is_one_streamed_question_with_the_tools_asked_for(self):
        router = self.router()
        self.ask(router, "please read the notes")
        body = router.requests[0]
        self.assertIs(body["colibri_tools"], True)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["messages"], [{"role": "user", "content": "please read the notes"}])
        self.assertNotIn("tools", body)
        self.assertGreater(body["max_tokens"], 0)

    def test_a_question_taken_by_tools_as_its_value_is_still_the_question(self):
        router = self.router()
        code, out, err = run(["--tools", "please read the notes", "--attach", router.url, "--api-key", "k"])
        self.assertEqual((code, out), (0, "The file says hello.\n"), err)
        self.assertIs(router.requests[0]["colibri_tools"], True)
        self.assertEqual(router.requests[0]["messages"][0]["content"], "please read the notes")

    def test_groups_can_be_named_before_the_question(self):
        router = self.router()
        code, out, err = self.ask(router, "web,git", "hello there")
        self.assertEqual(code, 0, err)
        self.assertEqual(router.requests[0]["colibri_tools"], ["web", "git"])
        self.assertEqual(router.requests[0]["messages"][0]["content"], "hello there")
        router = self.router()
        run(["--tools=files", "--attach", router.url, "--api-key", "k", "hello"])
        self.assertEqual(router.requests[0]["colibri_tools"], ["files"])

    def test_a_group_that_does_not_exist_is_an_error_and_nothing_is_asked(self):
        router = self.router()
        code, out, err = self.ask(router, "web,nope", "hello")
        self.assertEqual((code, router.requests), (1, []))
        self.assertEqual(out, "")
        self.assertIn("no such tool or group: nope", err)

    def test_nothing_on_is_an_error_not_a_plain_answer(self):
        router = self.router(tools=[tool("web_fetch", "web", enabled=False), tool("files_read", "files", enabled=False)])
        code, out, err = self.ask(router, "hello")
        self.assertEqual((code, out, router.requests), (1, "", []))
        self.assertIn("no built-in tool is on", err)

    def test_the_question_can_be_piped(self):
        router = self.router()
        code, out, err = run(["--tools", "--attach", router.url, "--api-key", "k"], stdin="please read the notes\n")
        self.assertEqual((code, out), (0, "The file says hello.\n"), err)
        self.assertEqual(router.requests[0]["messages"][0]["content"], "please read the notes")

    def test_no_question_is_a_usage_error(self):
        router = self.router()
        code, out, err = run(["--tools", "--attach", router.url, "--api-key", "k"], stdin="")
        self.assertEqual((code == 0, router.requests), (False, []))
        self.assertIn("usage: coli run --tools", out + err)

    def test_a_tool_that_changes_things_is_declined_with_nobody_to_ask(self):
        router = self.router()
        code, out, err = self.ask(router, "please write it")
        self.assertEqual(code, 0, err)
        self.assertEqual(router.answers, [{"id": "ap1", "allow": False}])
        self.assertEqual(out, "It was declined.\n")
        for shown in ("asks first", "write 5 bytes to out.txt", "no terminal to ask: declined"):
            self.assertIn(shown, err)
            self.assertNotIn(shown, out)

    def test_a_stream_with_no_words_is_an_error_and_stdout_stays_empty(self):
        router = self.router()
        code, out, err = self.ask(router, "stay silent")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("the model gave no answer", err)

    def test_a_refused_request_is_an_error_on_stderr_and_stdout_stays_empty(self):
        router = self.router()
        code, out, err = self.ask(router, "break")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("the server rejected the request: HTTP 400 - the model refuses this", err)

    def test_no_router_is_an_error_that_says_where_it_looked(self):
        code, out, err = run(["--tools", "--attach", "http://127.0.0.1:1", "hello"])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("no router answers at http://127.0.0.1:1", out + err)

    def test_the_other_run_is_untouched(self):
        code, out, err = run(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("--tools", out + err)


class RunFunctionTest(unittest.TestCase):
    """rt.run called directly: the questions of a terminal, and the streams."""

    class Plain:
        def __getattr__(self, name):
            return ""

    def go(self, router, prompt, read, interactive=True):
        out, err = io.StringIO(), io.StringIO()
        code = rt.run(router.url, "k", "fake-model", prompt, True, max_tokens=64, out=out, err=err, C=self.Plain(), read=read, interactive=interactive)
        return code, out.getvalue(), err.getvalue()

    def reader(self, typed):
        asked = []

        def read(prompt):
            asked.append(prompt)
            return typed
        read.asked = asked
        return read

    def test_a_yes_at_a_terminal_lets_the_tool_run(self):
        router = ScriptedRouter()
        self.addCleanup(router.close)
        read = self.reader("y")
        code, out, err = self.go(router, "please write it", read=read)
        self.assertEqual((code, out), (0, "Done.\n"), err)
        self.assertEqual(router.answers, [{"id": "ap1", "allow": True}])
        self.assertEqual(len(read.asked), 1)
        self.assertIn("Allow?", read.asked[0])
        self.assertIn("write 5 bytes to out.txt", err)           # what it will do is on stderr, with the rest of the trace
        self.assertNotIn("write 5 bytes", out)

    def test_always_is_passed_on_and_no_is_the_default(self):
        for typed, expected in (("a", {"id": "ap1", "allow": True, "always": True}), ("", {"id": "ap1", "allow": False}), ("n", {"id": "ap1", "allow": False})):
            router = ScriptedRouter()
            self.addCleanup(router.close)
            self.go(router, "please write it", read=lambda prompt, t=typed: t)
            self.assertEqual(router.answers, [expected], typed)

    def test_the_text_before_a_tool_is_not_the_answer(self):
        router = ScriptedRouter()
        self.addCleanup(router.close)
        code, out, err = self.go(router, "please read the notes", read=lambda prompt: "n")
        self.assertEqual(out, "The file says hello.\n")
        self.assertIn("Let me look.", err)

    def test_an_empty_answer_is_an_error(self):
        router = ScriptedRouter()
        self.addCleanup(router.close)
        code, out, err = self.go(router, "stay silent", read=lambda prompt: "n")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("the model gave no answer", err)


class SplitSpecTest(unittest.TestCase):
    def test_a_value_that_is_all_tool_and_group_names_is_the_groups(self):
        self.assertEqual(rt.split_spec("web,git"), ("web,git", ""))
        self.assertEqual(rt.split_spec("web,gitt"), ("web,gitt", ""), "a typo in a list is refused later, not asked as a question")
        self.assertEqual(rt.split_spec("files_read"), ("files_read", ""))
        self.assertEqual(rt.split_spec("web"), ("web", ""))

    def test_anything_else_is_the_start_of_the_question(self):
        self.assertEqual(rt.split_spec("what changed in the last commit?"), ("*", "what changed in the last commit?"))
        self.assertEqual(rt.split_spec("hello"), ("*", "hello"))
        self.assertEqual(rt.split_spec("web and git"), ("*", "web and git"))
        self.assertEqual(rt.split_spec("Web,git"), ("*", "Web,git"))                 # a list is lowercase names and commas, nothing else

    def test_no_value_is_everything(self):
        for value in (None, "", "*"):
            self.assertEqual(rt.split_spec(value), ("*", ""))


if __name__ == "__main__":
    unittest.main()
