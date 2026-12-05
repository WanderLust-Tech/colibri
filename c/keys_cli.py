"""`coli key`: API keys of their own, each limited to some of the router's built-in tools (api_keys.py, docs/builtin-tools.md "Keys of their own").

    coli key                              the keys by name, and what each may use
    coli key add NAME [--tools web,git]   make one; the key is printed once and not kept
    coli key remove NAME                  take one away (it stops working at once)

On the PC the router runs on the key file is edited directly, so no router has to be running; for another machine (`--host`) the router's API is
used, with the router's own key. Colours come in as `C`, the way the other command modules get them.
"""
import time

import api_keys


def _scope(tools):
    return ", ".join(tools) if tools else "no tools (models only)"


def _say_remote(status, body, C):
    if status == 200:
        return True
    message = ((body or {}).get("error") or {}).get("message") if isinstance(body, dict) else None
    print(f"  {C.yel}the router said no{C.r}" + (f": {message}" if message else f" (HTTP {status})" if status else " (nothing answered)"))
    return False


def run(a, api, C, local_ok=True):
    action = a.action or "list"
    name = a.name
    try:
        if action == "list":
            if local_ok:
                entries, where, problem = [e.public() for e in api_keys.load()], api_keys.path(), None
            else:
                status, body = api("GET", "/v1/keys")
                if not _say_remote(status, body, C):
                    return 1
                entries, where, problem = body.get("data", []), body.get("path") or "the router", body.get("problem")
            if problem:
                print(f"  {C.yel}{problem}{C.r}")
            if not entries:
                print(f"  {C.dim}no keys of their own ({where}). Make one: coli key add NAME --tools web{C.r}")
                return 1 if problem else 0
            print(f"  {C.dim}{where}{C.r}\n")
            for item in sorted(entries, key=lambda e: e["name"].lower()):
                when = time.strftime("%Y-%m-%d", time.localtime(item["created"])) if item.get("created") else "?"
                print(f"  {C.teal}{item['name']}{C.r}  {C.dim}made {when}{C.r}\n      {_scope(item.get('tools') or [])}")
            print()
            return 1 if problem else 0
        if not name:
            print(f"  {C.yel}coli key {action} needs the key's name{C.r}")
            return 1
        if action == "add":
            tools = api_keys.check_tools(getattr(a, "tools", None) or [])
            if local_ok:
                token, entry = api_keys.add(name, tools)
                where = api_keys.path()
            else:
                status, body = api("POST", "/v1/keys", {"name": name, "tools": tools})
                if not _say_remote(status, body, C):
                    return 1
                token, where = body["key"], "the router's key file"
            print(f"  {C.grn}made{C.r} {name}: {_scope(tools)}  {C.dim}({where}){C.r}\n")
            print(f"  {C.b}{token}{C.r}\n")
            print(f"  {C.yel}This is the only time the key is shown; it is not kept.{C.r} Use it as {C.dim}Authorization: Bearer KEY{C.r}.")
            print(f"  {C.dim}It runs models and uses {_scope(tools)}; it cannot change the router's settings, models, policy or approvals, and never the write tools.{C.r}")
            return 0
        if action == "remove":
            if local_ok:
                gone = api_keys.remove(name)
            else:
                status, body = api("POST", "/v1/keys/delete", {"name": name})
                if status == 404:
                    gone = False
                elif not _say_remote(status, body, C):
                    return 1
                else:
                    gone = True
            print(f"  {C.grn}removed{C.r} {name}  {C.dim}(it stops working at once){C.r}" if gone else f"  {C.yel}no key is called {name}{C.r}")
            return 0 if gone else 1
    except api_keys.KeysError as error:
        print(f"  {C.yel}{error}{C.r}")
        return 1
    except OSError as error:
        print(f"  {C.yel}the key file could not be changed: {error}{C.r}")
        return 1
    print(f"  {C.yel}unknown action {action}{C.r}")
    return 1
