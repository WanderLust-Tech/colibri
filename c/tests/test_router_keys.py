"""Keys of their own on the router (api_keys.py, docs/builtin-tools.md "Keys of their own"): what a key made with `coli key add` reaches
over HTTP, what it never reaches, and the endpoints that make and remove them.

The router, the fake workers and the scripted model are test_router_tools.py's; the keys file and the policy are real files in a temp folder."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

C_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import api_keys  # noqa: E402
import router  # noqa: E402
from test_router import Rig, entry  # noqa: E402
from test_router_tools import ToolsTest  # noqa: E402

ADMIN = "sekrit"


def auth(key):
    return {"Authorization": f"Bearer {key}"}


class KeysRouterTest(ToolsTest):
    def setUp(self):
        super().setUp()
        self.keys_file = os.path.join(self.root, "api-keys.json")
        patcher = patch.dict(os.environ, {"COLI_API_KEYS": self.keys_file})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rig = Rig(self, [entry("text-a")], api_key=ADMIN)

    def make(self, name, tools):
        return api_keys.add(name, tools, self.keys_file)[0]

    def call(self, key, method, path, body=None, **kw):
        status, _, _, parsed = self.rig.call(method, path, body, headers=auth(key) if key else None, **kw)
        return status, parsed

    def code(self, parsed):
        return ((parsed or {}).get("error") or {}).get("code")


class Authentication(KeysRouterTest):
    def test_the_routers_own_key_works_and_so_does_a_key_of_its_own(self):
        key = self.make("laptop", ["files"])
        self.assertEqual(self.call(ADMIN, "GET", "/v1/models")[0], 200)
        self.assertEqual(self.call(key, "GET", "/v1/models")[0], 200)

    def test_an_unknown_wrong_or_missing_key_is_a_401(self):
        self.make("laptop", ["files"])
        for key in ("coli-" + "A" * 43, "nope", ""):
            self.assertEqual(self.call(key, "GET", "/v1/models")[0], 401, key)
        self.assertEqual(self.call(None, "GET", "/v1/models")[0], 401)

    def test_a_key_that_was_removed_stops_working_at_once(self):
        key = self.make("laptop", ["files"])
        self.assertEqual(self.call(key, "GET", "/v1/models")[0], 200)
        api_keys.remove("laptop", self.keys_file)
        self.assertEqual(self.call(key, "GET", "/v1/models")[0], 401)

    def test_the_key_works_in_x_api_key_too(self):
        key = self.make("laptop", ["files"])
        status, _, _, _ = self.rig.call("GET", "/v1/models", headers={"x-api-key": key})
        self.assertEqual(status, 200)

    def test_a_bad_key_file_refuses_the_extra_keys_and_not_the_routers_own(self):
        key = self.make("laptop", ["files"])
        Path(self.keys_file).write_text("{ nonsense")
        self.assertEqual(self.call(key, "GET", "/v1/models")[0], 401)
        self.assertEqual(self.call(ADMIN, "GET", "/v1/models")[0], 200)
        status, body = self.call(ADMIN, "GET", "/v1/keys")
        self.assertEqual(status, 200)
        self.assertIn("not valid", body["problem"])


class WhatAKeyReaches(KeysRouterTest):
    def test_it_runs_models(self):
        key = self.make("laptop", [])
        status, _ = self.call(key, "POST", "/v1/chat/completions", {"model": "text-a-colibri", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)

    def test_it_reaches_none_of_what_manages_the_router(self):
        key = self.make("laptop", ["files", "git", "web"])
        self.policy(web=True)
        closed = [
            ("GET", "/v1/keys"), ("GET", "/v1/requests"), ("GET", "/v1/logs"), ("GET", "/v1/jobs"), ("GET", "/v1/library"), ("GET", "/v1/presets"),
            ("GET", "/v1/mcp/servers"), ("GET", "/v1/models/settings"), ("GET", "/v1/models/installed"), ("GET", "/v1/models/catalog"),
            ("GET", "/v1/models/installs"), ("GET", "/v1/tools/pending"), ("GET", "/metrics"),
            ("POST", "/v1/keys"), ("POST", "/v1/keys/delete"), ("POST", "/v1/tools/policy"), ("POST", "/v1/tools/pending"),
            ("POST", "/v1/models/switch"), ("POST", "/v1/models/unload"), ("POST", "/v1/models/settings"), ("POST", "/v1/models/install"),
            ("POST", "/v1/models/uninstall"), ("POST", "/v1/presets"), ("POST", "/v1/presets/delete"), ("POST", "/v1/mcp/servers"),
            ("POST", "/v1/mcp/servers/delete"), ("POST", "/v1/audio/voices"), ("POST", "/v1/audio/voices/delete"), ("POST", "/v1/jobs/cancel"),
        ]
        for method, path in closed:
            status, body = self.call(key, method, path, {} if method == "POST" else None)
            self.assertEqual((status, self.code(body)), (403, "forbidden"), f"{method} {path}")
            self.assertNotEqual(self.call(ADMIN, method, path, {} if method == "POST" else None)[0], 401, path)     # a real route, open to the router's key

    def test_a_route_nobody_listed_is_closed_to_it(self):
        key = self.make("laptop", ["files"])
        self.assertEqual(self.call(key, "GET", "/v1/surprise")[0], 403)
        self.assertEqual(self.call(key, "POST", "/v1/surprise", {})[0], 403)

    def test_the_policy_cannot_be_changed_with_it(self):
        key = self.make("laptop", ["files"])
        self.policy()
        before = Path(self.policy_file).read_text()
        status, _ = self.call(key, "POST", "/v1/tools/policy", {"action": "allow", "folder": self.root})
        self.assertEqual(status, 403)
        self.assertEqual(Path(self.policy_file).read_text(), before)

    def test_telemetry_is_the_empty_shape_even_with_a_model_loaded(self):
        key = self.make("laptop", ["files"])
        self.assertEqual(self.call(ADMIN, "POST", "/v1/chat/completions", {"model": "text-a-colibri", "messages": [{"role": "user", "content": "hi"}]})[0], 200)
        status, body = self.call(ADMIN, "GET", "/profile")
        self.assertEqual((status, body.get("seq")), (200, 7))                       # the loaded model's own telemetry, for the router's key
        status, body = self.call(key, "GET", "/profile")
        self.assertEqual((status, body), (200, {"seq": 0, "turns": []}))

    def test_the_403_says_what_the_key_may_do(self):
        key = self.make("laptop", ["web", "git"])
        _, body = self.call(key, "GET", "/v1/requests")
        self.assertIn("laptop", body["error"]["message"])
        self.assertIn("git, web", body["error"]["message"])


class ItsTools(KeysRouterTest):
    def test_the_listing_shows_what_it_may_use_and_not_where_the_folders_are(self):
        key = self.make("laptop", ["files"])
        self.policy(web=True)
        status, body = self.call(key, "GET", "/v1/tools")
        self.assertEqual(status, 200)
        on = {t["function"]["name"] for t in body["data"] if t["colibri"]["enabled"]}
        self.assertEqual(on, {"files_list", "files_read", "files_search"})
        self.assertEqual(body["policy"], {"key": "laptop", "tools": ["files"]})
        self.assertIsNone(body["path"])
        self.assertNotIn(self.proj, json.dumps(body))
        self.assertNotIn(self.scratch, json.dumps(body))

    def test_a_tool_it_may_use_runs_and_one_it_may_not_is_not_found(self):
        key = self.make("laptop", ["files"])
        self.policy(web=True)
        status, body = self.call(key, "POST", "/v1/tools/files_read", {"arguments": {"path": self.notes}})
        self.assertEqual((status, body["is_error"]), (200, False))
        self.assertIn("the notes say hello", body["text"])
        for name in ("git_log", "web_fetch", "files_write"):
            status, body = self.call(key, "POST", f"/v1/tools/{name}", {"arguments": {}, "confirm": True})
            self.assertEqual((status, self.code(body)), (404, "tool_not_found"), name)

    def test_a_key_with_one_tool_has_that_tool(self):
        key = self.make("laptop", ["files_read"])
        self.policy()
        self.assertEqual(self.call(key, "POST", "/v1/tools/files_read", {"arguments": {"path": self.notes}})[0], 200)
        self.assertEqual(self.call(key, "POST", "/v1/tools/files_list", {"arguments": {}})[0], 404)

    def test_the_routers_own_key_still_has_every_tool(self):
        self.make("laptop", ["files"])
        self.policy(web=True)
        _, body = self.call(ADMIN, "GET", "/v1/tools")
        self.assertEqual(sum(1 for t in body["data"] if t["colibri"]["enabled"]), 13)
        self.assertEqual(body["path"], self.policy_file)

    def test_the_loop_runs_with_its_tools_and_asks_the_model_with_its_key(self):
        key = self.make("laptop", ["files"])
        self.policy()
        model = self.model([{"calls": [("files_read", {"path": self.notes})]}, {"text": "it says hello"}])
        status, body = self.call(key, "POST", "/v1/chat/completions",
                                 {"model": "text-a-colibri", "colibri_tools": True, "messages": [{"role": "user", "content": "read it"}]})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["colibri"]["tool_calls"][0]["name"], "files_read")
        self.assertTrue(body["colibri"]["tool_calls"][0]["ok"])
        sent = [headers.get("Authorization") for headers, _ in model.requests]
        self.assertEqual(set(sent), {f"Bearer {key}"})          # the model is asked with the key that asked, which may run models and nothing more
        offered = {t["function"]["name"] for t in model.requests[0][1].get("tools", [])}
        self.assertEqual(offered, {"files_list", "files_read", "files_search"})

    def test_the_loop_will_not_offer_what_it_may_not_use(self):
        key = self.make("laptop", ["web"])
        self.policy()                                           # folders allowed, web off: nothing is on for a key that may only fetch
        self.model([{"text": "x"}])
        status, body = self.call(key, "POST", "/v1/chat/completions",
                                 {"model": "text-a-colibri", "colibri_tools": ["files"], "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, self.code(body)), (409, "tools_not_enabled"))
        self.assertIn("coli key list", body["error"]["message"])


class MakingKeys(KeysRouterTest):
    def test_the_routers_key_makes_lists_and_removes_keys(self):
        status, made = self.call(ADMIN, "POST", "/v1/keys", {"name": "laptop", "tools": ["web", "git"]})
        self.assertEqual((status, made["status"], made["name"], made["tools"]), (200, "created", "laptop", ["git", "web"]))
        key = made["key"]
        self.assertTrue(key.startswith("coli-"))
        self.assertEqual(self.call(key, "GET", "/v1/models")[0], 200)                       # the new key works at once
        status, listing = self.call(ADMIN, "GET", "/v1/keys")
        self.assertEqual(status, 200)
        self.assertEqual([(k["name"], k["tools"]) for k in listing["data"]], [("laptop", ["git", "web"])])
        self.assertEqual(listing["groups"], ["web", "files", "git"])
        text = json.dumps(listing) + Path(self.keys_file).read_text()
        self.assertNotIn(key, text)
        self.assertNotIn("sha256", json.dumps(listing))
        status, gone = self.call(ADMIN, "POST", "/v1/keys/delete", {"name": "laptop"})
        self.assertEqual((status, gone["status"]), (200, "removed"))
        self.assertEqual(self.call(key, "GET", "/v1/models")[0], 401)

    def test_write_cannot_be_given_and_names_are_checked(self):
        for body, code in (({"name": "laptop", "tools": ["write"]}, 400), ({"name": "laptop", "tools": ["files_write"]}, 400),
                           ({"name": "laptop", "tools": ["nope"]}, 400), ({"name": "bad name", "tools": []}, 400), ({"tools": []}, 400),
                           ({"name": "laptop", "tools": "web"}, 200)):
            status, parsed = self.call(ADMIN, "POST", "/v1/keys", body)
            self.assertEqual(status, code, (body, parsed))
        self.assertEqual([k.name for k in api_keys.load(self.keys_file)], ["laptop"])

    def test_a_second_key_with_the_same_name_is_refused(self):
        self.assertEqual(self.call(ADMIN, "POST", "/v1/keys", {"name": "laptop", "tools": []})[0], 200)
        status, body = self.call(ADMIN, "POST", "/v1/keys", {"name": "Laptop", "tools": []})
        self.assertEqual((status, body["error"]["param"]), (400, "name"))

    def test_removing_a_key_that_is_not_there_is_a_404(self):
        status, body = self.call(ADMIN, "POST", "/v1/keys/delete", {"name": "ghost"})
        self.assertEqual((status, self.code(body)), (404, "key_not_found"))

    def test_a_router_with_no_key_at_all_has_no_scoped_keys_to_check(self):
        rig = Rig(self, [entry("text-a")])                       # open, as on localhost: everyone is the owner
        self.assertEqual(rig.call("GET", "/v1/keys")[0], 200)


if __name__ == "__main__":
    unittest.main()
