"""api_keys.py: the file of keys of their own, what a key may be given, and the policy as a key sees it."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

C_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C_DIR))

import api_keys  # noqa: E402
import builtin_tools  # noqa: E402
import tools_policy  # noqa: E402


class KeysTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file = os.path.join(self.temp.name, "api-keys.json")


class AddAndFind(KeysTest):
    def test_a_key_is_shown_once_and_only_its_hash_is_kept(self):
        token, entry = api_keys.add("laptop", ["web"], self.file)
        self.assertTrue(token.startswith("coli-") and len(token) > 40)
        text = Path(self.file).read_text(encoding="utf-8")
        self.assertNotIn(token, text)
        self.assertIn(api_keys.digest(token), text)
        self.assertEqual((entry.name, entry.tools), ("laptop", ["web"]))

    def test_find_matches_the_key_and_nothing_else(self):
        token, _ = api_keys.add("laptop", ["web"], self.file)
        self.assertEqual(api_keys.find(token, self.file).name, "laptop")
        for wrong in (token + "x", token[:-1], "coli-" + "A" * 43, "", None, "Bearer " + token, token.upper()):
            self.assertIsNone(api_keys.find(wrong, self.file), wrong)

    def test_two_keys_each_find_their_own_entry(self):
        a, _ = api_keys.add("a", ["web"], self.file)
        b, _ = api_keys.add("b", ["files", "git"], self.file)
        self.assertNotEqual(a, b)
        self.assertEqual((api_keys.find(a, self.file).name, api_keys.find(b, self.file).name), ("a", "b"))
        self.assertEqual(api_keys.find(b, self.file).tools, ["files", "git"])

    def test_remove_takes_effect_at_once(self):
        token, _ = api_keys.add("laptop", ["web"], self.file)
        self.assertTrue(api_keys.find(token, self.file))
        self.assertTrue(api_keys.remove("laptop", self.file))
        self.assertIsNone(api_keys.find(token, self.file))
        self.assertFalse(api_keys.remove("laptop", self.file))

    def test_names_are_checked_and_unique(self):
        for bad in ("", " ", "a b", "-x", "x" * 33, "a/b", "ü", None, 5):
            with self.assertRaises(api_keys.KeysError, msg=repr(bad)):
                api_keys.add(bad, ["web"], self.file)
        api_keys.add("Laptop", ["web"], self.file)
        with self.assertRaises(api_keys.KeysError):
            api_keys.add("laptop", ["git"], self.file)          # the case does not make a second one

    def test_no_file_means_no_keys(self):
        self.assertEqual(api_keys.load(self.file), [])
        self.assertIsNone(api_keys.find("coli-abc", self.file))


class WhatAKeyMayBeGiven(KeysTest):
    def test_groups_and_read_only_tools(self):
        self.assertEqual(api_keys.check_tools(["git", "web", "git", "files_read"]), ["files_read", "git", "web"])
        self.assertEqual(api_keys.check_tools("web, git"), ["git", "web"])
        self.assertEqual(api_keys.check_tools([]), [])

    def test_the_write_group_and_its_tools_are_refused(self):
        for name in ("write", "files_write", "files_edit", "git_add", "git_commit"):
            with self.assertRaises(api_keys.KeysError, msg=name):
                api_keys.check_tools([name])
            with self.assertRaises(api_keys.KeysError, msg=name):
                api_keys.add("k", ["web", name], self.file)
        self.assertEqual(api_keys.load(self.file), [])

    def test_unknown_names_and_wrong_types_are_refused(self):
        for bad in (["nope"], [3], 7, {"web": 1}, ["web", None]):
            with self.assertRaises(api_keys.KeysError, msg=repr(bad)):
                api_keys.check_tools(bad)

    def test_every_tool_is_either_a_group_a_key_may_hold_or_in_write(self):
        """A tool added to builtin_tools later must be thought about: a group a key cannot be given leaves it out of reach, and one it can
        be given must not be a group that changes things."""
        groups = {t.group for t in builtin_tools.TOOLS}
        self.assertEqual(groups - set(api_keys.GROUPS), {"write"})
        for tool in builtin_tools.TOOLS:
            self.assertEqual(tool.read_only, tool.group != "write", tool.name)


class BadFile(KeysTest):
    def write(self, data):
        Path(self.file).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")

    def test_an_invalid_file_is_reported_and_matches_no_key(self):
        token, _ = api_keys.add("laptop", ["web"], self.file)
        for data in ("{", "[]", {"keys": 3}, {"keys": [{"name": "x"}]}, {"keys": [{"name": "x", "sha256": "ab"}]},
                     {"keys": [{"name": "x", "sha256": "0" * 64, "tools": ["write"]}]},
                     {"keys": [{"name": "x", "sha256": "0" * 64}, {"name": "X", "sha256": "1" * 64}]}):
            self.write(data)
            with self.assertRaises(api_keys.KeysError, msg=str(data)):
                api_keys.load(self.file)
            self.assertIsNone(api_keys.find(token, self.file))

    def test_a_file_edited_by_hand_is_read_again(self):
        token, _ = api_keys.add("laptop", ["web"], self.file)
        self.assertTrue(api_keys.find(token, self.file))
        self.write({"keys": []})
        self.assertIsNone(api_keys.find(token, self.file))


class Restrict(KeysTest):
    def policy(self):
        return tools_policy.Policy([{"path": self.temp.name, "write": True}], web=True, disabled=["git_log"])

    def names(self, policy):
        return {t.name for t in builtin_tools.enabled(policy)}

    def test_a_key_sees_only_the_tools_it_was_given(self):
        _, web = api_keys.add("web", ["web"], self.file)
        _, files = api_keys.add("files", ["files"], self.file)
        _, one = api_keys.add("one", ["files_read", "git_status"], self.file)
        self.assertEqual(self.names(api_keys.restrict(self.policy(), web)), {"web_fetch"})
        self.assertEqual(self.names(api_keys.restrict(self.policy(), files)), {"files_list", "files_read", "files_search"})
        self.assertEqual(self.names(api_keys.restrict(self.policy(), one)), {"files_read", "git_status"})

    def test_it_never_turns_on_what_the_policy_has_off(self):
        _, git = api_keys.add("git", ["git"], self.file)
        self.assertNotIn("git_log", self.names(api_keys.restrict(self.policy(), git)))      # the policy disabled it
        _, web = api_keys.add("web", ["web"], self.file)
        off = tools_policy.Policy([], web=False)
        self.assertEqual(self.names(api_keys.restrict(off, web)), set())

    def test_no_tools_is_no_tools_and_the_write_tools_are_never_in_reach(self):
        _, none = api_keys.add("none", [], self.file)
        self.assertEqual(self.names(api_keys.restrict(self.policy(), none)), set())
        _, everything = api_keys.add("everything", list(api_keys.GROUPS), self.file)
        self.assertFalse({t for t in self.names(api_keys.restrict(self.policy(), everything))
                          if builtin_tools.BY_NAME[t].group == "write"})

    def test_the_policy_itself_is_not_changed(self):
        policy = self.policy()
        _, web = api_keys.add("web", ["web"], self.file)
        api_keys.restrict(policy, web)
        self.assertEqual(policy.disabled, ["git_log"])


if __name__ == "__main__":
    unittest.main()
