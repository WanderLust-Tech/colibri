"""`coli chat --tools`: the terminal side of the router's built-in tools (docs/builtin-tools.md).

The router runs the loop itself when a chat request carries `colibri_tools` (tools_loop.py): it asks the model, runs the tools, sends the results back and
streams what it is doing as chunks with an empty `choices` and a `colibri` object (`tool_call`, `tool_result`, `approval`, `approval_answered`). All the
command has to do is send the field, show those events, and, when a tool that changes something wants a yes, ask the person and answer
(`POST /v1/tools/pending`). Nothing here decides what a tool may touch: that is the policy on the router's PC (`coli tools allow`), and a key of its own sees
only the tools it was given.

Colours come in as `C`, the way the other command modules get them. The standard library only.
"""
import contextlib
import json
import re
import sys
import urllib.error
import urllib.request

GROUP_ORDER = ("web", "files", "git", "write")


def clip(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def split_spec(value):
    """`coli run --tools WORDS` is ambiguous: an option that takes an optional value takes the next word, which may be the question (`--tools "what changed?"`).
    The value is the groups to offer when every name in it is a tool or a group, or when it is a list that can only be one (lowercase names joined by commas, no
    spaces: a typo in it is then refused, not asked as a question); otherwise it is the start of the question and everything that is on is offered.
    Returns (spec, words that belong to the question)."""
    import builtin_tools
    if value in (None, "", "*"):
        return "*", ""
    known = set(GROUP_ORDER) | set(builtin_tools.BY_NAME)
    names = [n.strip() for n in str(value).split(",")]
    if all(n in known for n in names) or re.fullmatch(r"[a-z_]+(,[a-z_]+)+", str(value)):
        return str(value), ""
    return "*", str(value)


def _groups(enabled):
    present = {info.get("group") for info in enabled.values()}
    return [g for g in GROUP_ORDER if g in present] + sorted(g for g in present if g not in GROUP_ORDER and g)


def open_session(spec, api, C, hint=True):
    """What `--tools [SPEC]` asks for, against this router: a dict {"value": what to send as colibri_tools, "groups", "enabled"}, or None when the chat is to go on
    without tools (the reason has been said). `spec` is "*" (everything that is on) or group and tool names separated by commas. `api(method, path, body)` asks the router."""
    status, body = api("GET", "/v1/tools")
    if status == 404:
        print(f"  {C.yel}tools: this server has no built-in tools (it is not a colibrì router, or an older one){C.r}")
        return None
    if status in (401, 403):
        message = ((body or {}).get("error") or {}).get("message") if isinstance(body, dict) else None
        print(f"  {C.yel}tools: the router did not let this key list its tools{C.r}" + (f" ({message})" if message else ""))
        return None
    if status != 200 or not isinstance(body, dict):
        print(f"  {C.yel}tools: the router's tools could not be read ({'nothing answered' if status is None else 'HTTP ' + str(status)}){C.r}")
        return None
    everything = {t["function"]["name"]: t.get("colibri", {}) for t in body.get("data", []) if isinstance(t.get("function"), dict)}
    enabled = {name: info for name, info in everything.items() if info.get("enabled")}
    if body.get("problem"):
        print(f"  {C.yel}tools: {body['problem']}{C.r}")
    if not enabled:
        print(f"  {C.yel}tools: no built-in tool is on. On the router's PC: coli tools allow FOLDER (files and git), coli tools web on, "
              f"or coli tools allow FOLDER --write.{C.r}")
        return None
    groups = _groups(enabled)
    if spec in (None, "", "*"):
        value, chosen = True, groups
    else:
        names = [n.strip() for n in str(spec).split(",") if n.strip()]
        known = set(everything) | {info.get("group") for info in everything.values()}
        unknown = [n for n in names if n not in known]
        if unknown:
            print(f"  {C.yel}tools: no such tool or group: {', '.join(unknown)} (groups: {', '.join(GROUP_ORDER)}){C.r}")
            return None
        usable = [n for n in names if n in enabled or n in groups]
        dropped = [n for n in names if n not in usable]
        if dropped:
            print(f"  {C.yel}tools: {', '.join(dropped)} {'is' if len(dropped) == 1 else 'are'} not on at the router (see coli tools), so not offered{C.r}")
        if not usable:
            return None
        value, chosen = list(dict.fromkeys(usable)), [n for n in usable]
    asks = sorted(name for name, info in enabled.items() if not info.get("read_only") and (value is True or name in value or info.get("group") in value))
    line = f"tools · the router's own: {', '.join(chosen)}"
    print(f"  {C.dim}{line}{C.r}")
    note = (f"{len(asks)} ask first (they change files)" if asks else "all of them only read")
    print(f"  {C.dim}{'/tools lists them · ' if hint else ''}{note}{C.r}" + ("\n" if hint else ""))
    return {"value": value, "groups": groups, "enabled": enabled, "chosen": chosen}


def list_session(session, C):
    """`/tools` in a chat that has the router's tools."""
    by_group = {}
    for name, info in session["enabled"].items():
        by_group.setdefault(info.get("group") or "?", []).append((name, info))
    wanted = session["value"]
    for group in _groups(session["enabled"]):
        offered = wanted is True or group in wanted or any(n in wanted for n, _ in by_group[group])
        print(f"  {C.teal}{group}{C.r} {C.dim}{'offered' if offered else 'not offered in this chat'}{C.r}")
        for name, info in sorted(by_group[group]):
            if wanted is True or group in wanted or name in wanted:
                mark = f"{C.grn}read-only{C.r}" if info.get("read_only") else f"{C.yel}asks first{C.r}"
                print(f"    {name}  {mark}")
    print()


def show_event(ce, C):
    """One `colibri` event of the stream, on the screen. Returns True when it was one the command should answer (an approval)."""
    kind = ce.get("event")
    if kind == "tool_call":
        args = ce.get("arguments")
        shown = clip(json.dumps(args, ensure_ascii=False), 110) if args not in (None, {}, "") else ""
        mark = "read-only" if ce.get("read_only") else "asks first"
        print(f"\n  {C.dgray}⚙{C.r} {C.teal}{ce.get('name', '?')}{C.r} {C.dim}{shown}  ({mark}){C.r}")
    elif kind == "tool_result":
        ok = ce.get("ok") is True
        chars = ce.get("chars") if isinstance(ce.get("chars"), int) else len(ce.get("text") or "")
        first = clip((ce.get("text") or "").strip().splitlines()[0] if (ce.get("text") or "").strip() else "", 100)
        print(f"  {C.dgray}└{C.r} {(C.grn + '✓') if ok else (C.yel + '✗')}{C.r} {C.dim}{chars} chars{(' · ' + first) if first else ''}{C.r}")
    elif kind == "approval_answered":
        print(f"  {C.dim}{'allowed' if ce.get('allowed') else 'declined'}: {ce.get('tool', '?')}{C.r}")
    return kind == "approval"


def ask(ce, C, read=input, interactive=None):
    """A tool that changes something waits for a person: show what it will do and ask. Returns (allow, always). With no terminal to ask, or on EOF or Ctrl-C, the answer is no."""
    summary = ce.get("summary") or f"run {ce.get('tool', '?')}"
    print(f"\n  {C.yel}?{C.r} {C.b}{ce.get('tool', '?')}{C.r} {C.dim}asks first:{C.r} {summary}")
    if interactive is None:
        try:
            interactive = sys.stdin.isatty()
        except (AttributeError, ValueError):
            interactive = False
    if not interactive:
        print(f"  {C.dim}no terminal to ask: declined{C.r}")
        return False, False
    try:
        answer = read(f"  {C.dim}Allow? [y]es / [N]o / [a]lways in this conversation: {C.r}").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False, False
    if answer in ("a", "always"):
        return True, True
    return answer in ("y", "yes"), False


def answer(base, key, approval_id, allow, always, C, timeout=20):
    """POST /v1/tools/pending. 'answered', 'gone' (it timed out or was answered already) or 'failed' (said)."""
    body = {"id": approval_id, "allow": bool(allow)}
    if always:
        body["always"] = True
    request = urllib.request.Request(base.rstrip("/") + "/v1/tools/pending", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            return "answered"
    except urllib.error.HTTPError as error:
        if error.code == 404:
            print(f"  {C.yel}the router no longer waits for that answer (it timed out){C.r}")
            return "gone"
        print(f"  {C.yel}the router did not take the answer (HTTP {error.code}){C.r}")
    except OSError as error:
        print(f"  {C.yel}the answer could not be sent: {error}{C.r}")
    return "failed"


# ---------------------------------------------------------------- `coli run --tools`: one question, the answer on stdout, the rest on stderr

class RequestError(Exception):
    """The server refused the request or could not be reached; the message says which."""


def stream_turn(base, key, request, on_text, on_event, timeout=1800):
    """POST a streamed chat request and read it: each piece of text goes to `on_text(text)`, each chunk with a `colibri` object and no choices to
    `on_event(object)`. Returns the usage object of the stream, or None. Raises RequestError."""
    http = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(request).encode(), method="POST",
                                  headers={"Content-Type": "application/json"})
    if key:
        http.add_header("Authorization", f"Bearer {key}")
    usage = None
    try:
        with urllib.request.urlopen(http, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                if isinstance(event.get("colibri"), dict) and not event.get("choices"):
                    on_event(event["colibri"])
                    continue
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        on_text(piece)
    except urllib.error.HTTPError as error:
        try:
            detail = json.loads(error.read().decode("utf-8", "replace")).get("error", {}).get("message", "")
        except Exception:
            detail = ""
        raise RequestError(f"the server rejected the request: HTTP {error.code}" + (f" - {detail}" if detail else ""))
    except OSError as error:
        raise RequestError(f"server unreachable: {error}")
    return usage


def run(base, key, model, prompt, value, *, max_tokens, think=None, out=None, err=None, C=None, read=input, interactive=None):
    """One question to a router, answered with its own tools (`coli run --tools`). The answer, the text after the last tool call, is written to `out` when
    the turn ends; what the model said before a tool, each call and each question go to `err`, so `coli run --tools "..." > answer.txt` holds the answer
    alone. A tool that changes something asks only where there is a terminal. Returns the exit code: 0 answered, 1 refused or empty, 130 stopped."""
    out, err = out or sys.stdout, err or sys.stderr
    request = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True, "colibri_tools": value,
               "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    if think is not None:
        request["enable_thinking"] = think
    segment = []

    def on_event(ce):
        if ce.get("event") == "tool_call":
            said = " ".join("".join(segment).split())
            if said:
                err.write(f"  {C.dim}{said}{C.r}\n")
            segment.clear()
        with contextlib.redirect_stdout(err):
            if show_event(ce, C):
                allow, always = ask(ce, C, read=read, interactive=interactive)
                answer(base, key, ce.get("id"), allow, always, C)

    try:
        stream_turn(base, key, request, segment.append, on_event)
    except RequestError as error:
        err.write(f"  {C.yel}[{error}]{C.r}\n")
        return 1
    except KeyboardInterrupt:
        err.write(f"\n  {C.dim}stopped{C.r}\n")
        return 130
    text = "".join(segment).strip()
    if not text:
        err.write(f"  {C.yel}[the model gave no answer]{C.r}\n")
        return 1
    out.write(text + "\n")
    out.flush()
    return 0
