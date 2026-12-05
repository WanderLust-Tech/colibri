"""`coli key` (keys_cli.py): on the router's own PC it edits the key file; for another machine it asks the router's API."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

C_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C_DIR))

import api_keys  # noqa: E402
import keys_cli  # noqa: E402


class Plain:
    """The colours, all empty, so the output is text a test can read."""
    def __getattr__(self, name):
        return ""


def run(action, name=None, tools="", local=True, api=None):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = keys_cli.run(SimpleNamespace(action=action, name=name, tools=tools), api or (lambda *a, **k: (None, None)), Plain(), local_ok=local)
    return code, out.getvalue()


class LocalTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file = os.path.join(self.temp.name, "api-keys.json")
        patcher = patch.dict(os.environ, {"COLI_API_KEYS": self.file})
        patcher.start()
        self.addCleanup(patcher.stop)


class OnThisPc(LocalTest):
    def test_add_prints_the_key_once_and_keeps_only_its_hash(self):
        code, text = run("add", "laptop", "web,git")
        self.assertEqual(code, 0)
        token = next(w for w in text.split() if w.startswith("coli-"))
        self.assertIn("only time", text)
        self.assertIn("git, web", text)
        self.assertEqual(api_keys.find(token).name, "laptop")
        self.assertNotIn(token, Path(self.file).read_text())

    def test_list_shows_names_and_scopes_and_never_the_key(self):
        run("add", "laptop", "web")
        run("add", "phone", "")
        code, text = run("list")
        self.assertEqual(code, 0)
        self.assertIn("laptop", text)
        self.assertIn("phone", text)
        self.assertIn("no tools (models only)", text)
        self.assertNotIn("coli-", text)

    def test_an_empty_list_says_how_to_make_one(self):
        code, text = run("list")
        self.assertEqual(code, 0)
        self.assertIn("coli key add", text)

    def test_remove_and_the_names_that_are_not_there(self):
        run("add", "laptop", "web")
        self.assertEqual(run("remove", "laptop")[0], 0)
        self.assertEqual(api_keys.load(), [])
        code, text = run("remove", "laptop")
        self.assertEqual(code, 1)
        self.assertIn("no key is called laptop", text)

    def test_write_cannot_be_given_and_a_name_is_needed(self):
        code, text = run("add", "laptop", "write")
        self.assertEqual(code, 1)
        self.assertIn("cannot be given", text)
        self.assertEqual(api_keys.load(), [])
        self.assertEqual(run("add", None, "web")[0], 1)
        self.assertEqual(run("remove", None)[0], 1)

    def test_a_bad_file_is_reported(self):
        Path(self.file).write_text("{ nonsense")
        code, text = run("add", "laptop", "web")
        self.assertEqual(code, 1)
        self.assertIn("not valid", text)


class ForAnotherMachine(LocalTest):
    def api(self, calls, answers):
        def call(method, path, body=None):
            calls.append((method, path, body))
            return answers.get((method, path), (None, None))
        return call

    def test_add_goes_through_the_routers_api_and_touches_no_file_here(self):
        calls = []
        api = self.api(calls, {("POST", "/v1/keys"): (200, {"status": "created", "key": "coli-REMOTE", "name": "laptop", "tools": ["web"]})})
        code, text = run("add", "laptop", "web", local=False, api=api)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [("POST", "/v1/keys", {"name": "laptop", "tools": ["web"]})])
        self.assertIn("coli-REMOTE", text)
        self.assertFalse(os.path.exists(self.file))

    def test_list_and_remove_go_through_the_api(self):
        calls = []
        api = self.api(calls, {("GET", "/v1/keys"): (200, {"data": [{"name": "laptop", "tools": ["web"], "created": 0}], "path": "the router's file"}),
                               ("POST", "/v1/keys/delete"): (200, {"status": "removed"})})
        code, text = run("list", local=False, api=api)
        self.assertEqual((code, "laptop" in text), (0, True))
        self.assertEqual(run("remove", "laptop", local=False, api=api)[0], 0)
        self.assertIn(("POST", "/v1/keys/delete", {"name": "laptop"}), calls)

    def test_a_no_from_the_router_is_said_and_is_a_failure(self):
        api = self.api([], {("POST", "/v1/keys"): (401, {"error": {"message": "Invalid or missing API key."}})})
        code, text = run("add", "laptop", "web", local=False, api=api)
        self.assertEqual(code, 1)
        self.assertIn("Invalid or missing API key", text)
        self.assertEqual(run("list", local=False)[0], 1)                      # nothing answered


if __name__ == "__main__":
    unittest.main()
