"""Extra API keys for the router, each limited to some of the built-in tools (docs/builtin-tools.md, "Keys of their own").

The router's own key (`COLI_API_KEY`, the one the dashboard and `coli` use) can do everything. A key made here can run models (chat, pictures,
speech, embeddings: the compute routes) and use **only the built-in tool groups it was given**, and nothing that manages the router: not the
policy, not the approvals, not models, settings, presets, MCP servers, the request log or the library. It can never be given the `write` group:
a tool that changes files asks a person first, and a key that could say "confirm" itself would skip the person.

The file is `api-keys.json` in the setup folder (`COLI_API_KEYS` names another): a list of {name, sha256 of the key, tools, created}. The key itself is
shown once, when it is made, and never kept. It is read on every request (cached by its modification time), so `coli key remove` takes effect at
once. A file that is not valid refuses every extra key (the router's own key still works) and is reported by `GET /v1/keys`.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
PREFIX = "coli-"
# What a key may be given. `write` is never on the list (see above).
GROUPS = ("web", "files", "git")


class KeysError(ValueError):
    """A key file or a request about keys that is refused, with the reason a person can act on."""


def path():
    explicit = os.environ.get("COLI_API_KEYS")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    try:
        import setup_flow
        return os.path.join(setup_flow.setup_home(), "api-keys.json")
    except Exception:
        return os.path.join(os.path.expanduser("~"), ".colibri-api-keys.json")


def digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def tool_names():
    import builtin_tools
    return builtin_tools.BY_NAME


def check_tools(tools):
    """The scope as the file keeps it: a list of group names and read-only tool names, sorted, no repeats. A tool of the `write` group, an
    unknown name or something that is not a list is refused."""
    if isinstance(tools, str):
        tools = [t for t in re.split(r"[,\s]+", tools) if t]
    if not isinstance(tools, (list, tuple)) or not all(isinstance(t, str) for t in tools):
        raise KeysError("`tools` must be a list of group and tool names")
    by_name = tool_names()
    out = []
    for name in tools:
        if name == "write" or (name in by_name and by_name[name].group == "write"):
            raise KeysError(f"`{name}` changes things and asks a person first: a key of its own cannot be given it (use the router's own key)")
        if name not in GROUPS and name not in by_name:
            raise KeysError(f"no such tool or group: {name} (groups: {', '.join(GROUPS)}; tools: "
                            + ", ".join(n for n, t in by_name.items() if t.group != "write") + ")")
        if name not in out:
            out.append(name)
    return sorted(out)


class Entry:
    def __init__(self, name, sha256, tools, created=0):
        self.name, self.sha256, self.tools, self.created = name, sha256, list(tools), created

    def to_json(self):
        return {"name": self.name, "sha256": self.sha256, "tools": list(self.tools), "created": self.created}

    def public(self):
        return {"name": self.name, "tools": list(self.tools), "created": self.created}

    def allows(self, tool):
        """May this key use `tool` (a builtin_tools.Tool): by its own name or its group's."""
        return tool.name in self.tools or tool.group in self.tools


_lock = threading.Lock()
_cache = {}                                   # path -> (mtime, size, entries)


def _parse(text):
    try:
        data = json.loads(text)
    except ValueError as error:
        raise KeysError(f"the key file is not valid JSON ({error})")
    items = data.get("keys") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise KeysError('the key file must be {"keys": [...]}')
    seen, out = set(), []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not NAME.match(item["name"]):
            raise KeysError("a key in the file has no valid name")
        if item["name"].lower() in seen:
            raise KeysError(f"the key name {item['name']} is in the file twice")
        seen.add(item["name"].lower())
        sha = item.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise KeysError(f"key {item['name']} has no valid hash")
        out.append(Entry(item["name"], sha, check_tools(item.get("tools", [])), int(item.get("created") or 0)))
    return out


def load(file=None):
    """The keys in the file (none when there is no file). Raises KeysError for a file that is not valid."""
    file = file or path()
    try:
        info = os.stat(file)
    except OSError:
        return []
    stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
    with _lock:
        hit = _cache.get(file)
        if hit and hit[0] == stamp:
            return list(hit[1])
    with open(file, "r", encoding="utf-8") as handle:
        entries = _parse(handle.read())
    with _lock:
        _cache[file] = (stamp, entries)
    return list(entries)


def _save(entries, file):
    folder = os.path.dirname(file) or "."
    os.makedirs(folder, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=".api-keys.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump({"keys": [e.to_json() for e in entries]}, out, indent=2)
            out.write("\n")
        try:
            os.chmod(temp, 0o600)
        except OSError:
            pass
        os.replace(temp, file)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def add(name, tools, file=None):
    """Make a key called `name` that may use `tools`. Returns (the key, to be shown once, its Entry)."""
    file = file or path()
    if not isinstance(name, str) or not NAME.match(name):
        raise KeysError("the name must be 1 to 32 letters, digits, `.`, `_` or `-`, starting with a letter or digit")
    scope = check_tools(tools)
    entries = load(file)
    if any(e.name.lower() == name.lower() for e in entries):
        raise KeysError(f"a key called {name} exists already (remove it first)")
    token = PREFIX + secrets.token_urlsafe(32)
    entry = Entry(name, digest(token), scope, int(time.time()))
    _save(entries + [entry], file)
    return token, entry


def remove(name, file=None):
    """Take a key away. True when there was one."""
    file = file or path()
    entries = load(file)
    kept = [e for e in entries if e.name.lower() != str(name).lower()]
    if len(kept) == len(entries):
        return False
    _save(kept, file)
    return True


def find(token, file=None):
    """The Entry whose key this is, or None. Every hash is compared in constant time, so the time says nothing about which one was close.
    A file that is not valid matches nothing."""
    if not isinstance(token, str) or not token.startswith(PREFIX) or len(token) > 200:
        return None
    try:
        entries = load(file)
    except (KeysError, OSError):
        return None
    wanted = digest(token)
    hit = None
    for entry in entries:
        if hmac.compare_digest(entry.sha256, wanted):
            hit = entry
    return hit


def restrict(policy, entry):
    """The tools policy as this key sees it: the same folders and settings, with every tool the key may not use switched off, so the listing,
    a direct call and `colibri_tools` all agree without a check of their own."""
    import builtin_tools
    import tools_policy
    off = set(policy.disabled) | {t.name for t in builtin_tools.TOOLS if not entry.allows(t)}
    return tools_policy.Policy(policy.folders, policy.web, policy.approval_seconds, policy.allow_secrets, off)
