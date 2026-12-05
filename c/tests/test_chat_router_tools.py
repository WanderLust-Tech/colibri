"""`coli chat --tools` (router_tools_cli.py), end to end: the real command against a scripted router.

    python -m unittest tests.test_chat_router_tools

The router is a small HTTP server that answers what the real one does: GET /v1/tools (the listing), and a chat request with `colibri_tools` is answered by
streaming the loop's events (`tool_call`, `tool_result`, `approval`, `approval_answered`, each a chunk with an empty `choices` and a `colibri` object) between
pieces of text, and an `approval` waits for POST /v1/tools/pending the way the real one does. It records every request, so what is checked is what the command
put on the wire and what it showed. A chat is run with its input piped, so no terminal is there to ask: what needs asking is declined, which is the rule under
test; the questions themselves are tested directly (`AskTest`).
"""
import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import router_tools_cli as rt  # noqa: E402

COLI = str(HERE.parent / "coli")


def tool(name, group, enabled=True, read_only=True):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}},
            "colibri": {"group": group, "read_only": read_only, "enabled": enabled}}


FULL = [tool("web_fetch", "web"), tool("files_read", "files"), tool("files_list", "files"), tool("git_log", "git"), tool("files_write", "write", read_only=False)]


class ScriptedRouter:
    def __init__(self, tools=FULL, listing_status=200, problem=None):
        self.requests, self.answers, self.listing_status, self.problem, self.tools = [], [], listing_status, problem, tools
        self.answered = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"               # the stream ends when the connection closes

            def log_message(self, *args):
                pass

            def reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/health":
                    return self.reply(200, {"status": "ok", "arch": "fake"})
                if path == "/v1/models":
                    return self.reply(200, {"object": "list", "data": [{"id": "fake-model"}]})
                if path == "/v1/tools":
                    if outer.listing_status != 200:
                        return self.reply(outer.listing_status, {"error": {"message": "no", "code": "x"}})
                    return self.reply(200, {"object": "list", "path": "p", "problem": outer.problem, "policy": {}, "data": outer.tools})
                self.reply(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                if self.path == "/v1/tools/pending":
                    outer.answers.append(body)
                    outer.answered.set()
                    return self.reply(200, {"status": "answered"})
                outer.requests.append(body)
                user = next((m["content"] for m in reversed(body["messages"]) if m["role"] == "user"), "")
                if "break" == user.strip():
                    return self.reply(400, {"error": {"message": "the model refuses this"}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def send(obj):
                    self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                    self.wfile.flush()

                def text(piece):
                    send({"choices": [{"delta": {"content": piece}}]})

                def event(**fields):
                    send({"choices": [], "colibri": fields})

                if body.get("colibri_tools") and "read" in user:
                    text("Let me look. ")
                    event(event="tool_call", name="files_read", arguments={"path": "notes.txt"}, read_only=True, how="router")
                    event(event="tool_result", name="files_read", ok=True, chars=19, text="the notes say hello\n")
                    text("The file says hello.")
                elif body.get("colibri_tools") and "write" in user:
                    text("I will write it. ")
                    event(event="tool_call", name="files_write", arguments={"path": "out.txt"}, read_only=False, how="router")
                    event(event="approval", id="ap1", tool="files_write", arguments={"path": "out.txt"}, summary="write 5 bytes to out.txt", expires_in=120)
                    outer.answered.wait(10)
                    allowed = bool(outer.answers and outer.answers[-1].get("allow"))
                    event(event="approval_answered", id="ap1", tool="files_write", allowed=allowed)
                    event(event="tool_result", name="files_write", ok=allowed, chars=8, text="written" if allowed else "declined by the person")
                    text("Done." if allowed else "It was declined.")
                elif "silent" in user:
                    pass                                    # a stream with no words in it
                else:
                    text("plain answer")
                send({"choices": [], "usage": {"completion_tokens": 7}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def coli(args, stdin="", timeout=120):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", NO_COLOR="1")
    done = subprocess.run([sys.executable, COLI, *args], input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env)
    return done.returncode, done.stdout + done.stderr


class ChatTest(unittest.TestCase):
    def router(self, **kw):
        router = ScriptedRouter(**kw)
        self.addCleanup(router.close)
        return router

    def chat(self, router, stdin, *flags):
        return coli(["chat", "--attach", router.url, "--api-key", "k", *flags], stdin)

    def test_the_request_carries_colibri_tools_and_the_events_are_shown(self):
        router = self.router()
        code, out = self.chat(router, "please read the notes\n:q\n", "--tools")
        self.assertEqual(code, 0, out)
        self.assertIs(router.requests[0]["colibri_tools"], True)
        self.assertNotIn("tools", router.requests[0], "either the router runs the loop or the client does")
        for shown in ("files_read", "read-only", "the notes say hello", "19 chars", "The file says hello."):
            self.assertIn(shown, out)
        self.assertIn("tools · the router's own: web, files, git, write", out)
        self.assertIn("1 ask first", out)

    def test_the_history_keeps_the_answer_and_not_the_text_before_the_tool(self):
        router = self.router()
        code, out = self.chat(router, "please read the notes\nand again\n:q\n", "--tools")
        self.assertEqual(code, 0, out)
        second = router.requests[1]["messages"]
        self.assertEqual([m["role"] for m in second], ["user", "assistant", "user"], second)
        self.assertEqual(second[1]["content"], "The file says hello.")

    def test_groups_can_be_named_and_unknown_ones_are_refused(self):
        router = self.router()
        code, out = self.chat(router, "hello\n:q\n", "--tools", "web,git")
        self.assertEqual(code, 0, out)
        self.assertEqual(router.requests[0]["colibri_tools"], ["web", "git"])
        self.assertIn("tools · the router's own: web, git", out)
        self.assertIn("all of them only read", out)
        router = self.router()
        code, out = self.chat(router, "hello\n:q\n", "--tools", "nope")
        self.assertIn("no such tool or group: nope", out)
        self.assertNotIn("colibri_tools", router.requests[0], "the chat goes on, plain")

    def test_a_group_that_is_off_at_the_router_is_said_and_dropped(self):
        router = self.router(tools=[tool("web_fetch", "web", enabled=False), tool("files_read", "files"), tool("git_log", "git", enabled=False)])
        code, out = self.chat(router, "hello\n:q\n", "--tools", "web,files")
        self.assertEqual(code, 0, out)
        self.assertEqual(router.requests[0]["colibri_tools"], ["files"])
        self.assertIn("web is not on at the router", out)

    def test_nothing_on_is_said_and_the_chat_is_plain(self):
        router = self.router(tools=[tool("web_fetch", "web", enabled=False), tool("files_read", "files", enabled=False)])
        code, out = self.chat(router, "hello\n:q\n", "--tools")
        self.assertEqual(code, 0, out)
        self.assertIn("no built-in tool is on", out)
        self.assertIn("coli tools allow FOLDER", out)
        self.assertNotIn("colibri_tools", router.requests[0])
        self.assertIn("plain answer", out)

    def test_a_server_without_tools_and_a_key_that_may_not_list_them(self):
        for status, said in ((404, "no built-in tools"), (403, "did not let this key list")):
            router = self.router(listing_status=status)
            code, out = self.chat(router, "hello\n:q\n", "--tools")
            self.assertEqual(code, 0, out)
            self.assertIn(said, out)
            self.assertNotIn("colibri_tools", router.requests[0])

    def test_a_policy_problem_is_shown(self):
        router = self.router(problem="the tools policy file is not valid")
        code, out = self.chat(router, "hello\n:q\n", "--tools")
        self.assertIn("the tools policy file is not valid", out)

    def test_a_tool_that_changes_things_is_declined_when_there_is_nobody_to_ask(self):
        router = self.router()
        code, out = self.chat(router, "please write it\n:q\n", "--tools")
        self.assertEqual(code, 0, out)
        self.assertEqual(router.answers, [{"id": "ap1", "allow": False}])
        for shown in ("asks first", "write 5 bytes to out.txt", "no terminal to ask: declined", "It was declined."):
            self.assertIn(shown, out)

    def test_tools_and_mcp_cannot_be_used_together(self):
        router = self.router()
        code, out = self.chat(router, ":q\n", "--tools", "--mcp")
        self.assertEqual(code, 1, out)
        self.assertIn("cannot be used together", out)
        self.assertEqual(router.requests, [])

    def test_the_slash_command_lists_what_is_offered(self):
        router = self.router()
        code, out = self.chat(router, "/tools\n:q\n", "--tools", "files")
        self.assertEqual(code, 0, out)
        self.assertIn("files  offered", out.replace("files offered", "files  offered"))
        self.assertIn("files_read  read-only", out)
        self.assertIn("web not offered in this chat", out)
        self.assertNotIn("files_write  asks first", out)

    def test_a_refused_request_drops_the_turn_and_the_chat_goes_on(self):
        router = self.router()
        code, out = self.chat(router, "break\nplease read the notes\nand again\n:q\n", "--tools")
        self.assertEqual(code, 0, out)
        self.assertIn("the server rejected the request: HTTP 400", out)
        self.assertEqual([m["role"] for m in router.requests[-1]["messages"]], ["user", "assistant", "user"])

    def test_without_the_flag_the_chat_is_the_old_one(self):
        router = self.router()
        code, out = self.chat(router, "please read the notes\n:q\n")
        self.assertEqual(code, 0, out)
        self.assertNotIn("colibri_tools", router.requests[0])
        self.assertIn("plain answer", out)


class AskTest(unittest.TestCase):
    class Plain:
        def __getattr__(self, name):
            return ""

    event = {"event": "approval", "id": "a1", "tool": "files_write", "summary": "write 5 bytes to out.txt"}

    def ask(self, typed, interactive=True):
        asked = []

        def read(prompt):
            asked.append(prompt)
            if isinstance(typed, BaseException):
                raise typed
            return typed
        result = rt.ask(self.event, self.Plain(), read=read, interactive=interactive)
        return result, asked

    def test_yes_no_and_always(self):
        self.assertEqual(self.ask("y")[0], (True, False))
        self.assertEqual(self.ask("YES")[0], (True, False))
        self.assertEqual(self.ask("a")[0], (True, True))
        self.assertEqual(self.ask("Always")[0], (True, True))
        for answer in ("n", "", "no", "maybe", "yy"):
            self.assertEqual(self.ask(answer)[0], (False, False), answer)

    def test_no_terminal_end_of_input_and_ctrl_c_are_a_no(self):
        result, asked = self.ask("y", interactive=False)
        self.assertEqual((result, asked), ((False, False), []), "nothing is asked, and the answer is no even if one was typed")
        self.assertEqual(self.ask(EOFError())[0], (False, False))
        self.assertEqual(self.ask(KeyboardInterrupt())[0], (False, False))


class AnswerTest(unittest.TestCase):
    class Plain:
        def __getattr__(self, name):
            return ""

    def server(self, status):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen.append((self.path, self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                data = b"{}"
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{httpd.server_address[1]}", seen

    def test_the_answer_goes_to_the_pending_route_with_the_key(self):
        url, seen = self.server(200)
        self.assertEqual(rt.answer(url, "secret", "a1", True, True, self.Plain()), "answered")
        self.assertEqual(seen, [("/v1/tools/pending", "Bearer secret", {"id": "a1", "allow": True, "always": True})])
        self.assertEqual(rt.answer(url, None, "a2", False, False, self.Plain()), "answered")
        self.assertEqual(seen[-1], ("/v1/tools/pending", None, {"id": "a2", "allow": False}))

    def test_a_router_that_forgot_the_question_or_refuses_is_said(self):
        url, _ = self.server(404)
        self.assertEqual(rt.answer(url, "k", "a1", True, False, self.Plain()), "gone")
        url, _ = self.server(403)
        self.assertEqual(rt.answer(url, "k", "a1", True, False, self.Plain()), "failed")
        self.assertEqual(rt.answer("http://127.0.0.1:1", "k", "a1", True, False, self.Plain(), timeout=2), "failed")


if __name__ == "__main__":
    unittest.main()
