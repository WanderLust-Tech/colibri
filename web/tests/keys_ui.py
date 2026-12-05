"""Browser check of Settings, System, "API keys of their own".

Run `npm run build`, then `python3 tests/keys_ui.py [dist-dir] [screenshot-dir]` (needs Playwright and a Chromium; set CHROME_PATH to use another
Chromium binary, for example Edge). A local fixture server stands in for the router and keeps keys in memory, answering GET /v1/keys, POST /v1/keys and
POST /v1/keys/delete as the real router does (400 for a name it will not take, the key in the answer once). No model or credentials needed.
"""
import json
import os
import secrets
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist"
SHOTS = Path(sys.argv[2]) if len(sys.argv) > 2 else None
HEALTH = {"status": "ok", "kv_slots": 1, "scheduler": {"active": 0, "capacity": 1, "queued": 0, "max_queue": 8, "completed": 0, "rejected": 0, "timed_out": 0, "cancelled": 0},
          "features": {"api": 1, "router": True, "model_switch": "load", "server_log": True, "presets": False, "request_log": False, "json_mode": True}}
state = {"keys": [], "mode": "router", "posts": []}      # mode: router, old (404) or scoped (403)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(DIST), **k)

    def log_message(self, *_):
        pass

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def refused(self):
        if state["mode"] == "old":
            self.reply({"error": {"message": "Not found."}}, 404)
        else:
            self.reply({"error": {"message": "The key `ci` may run models and nothing that manages the router."}}, 403)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/v1/models":
            self.reply({"data": [{"id": "gemma-4-colibri", "capabilities": ["chat"], "context_length": 32768}]})
        elif path == "/health":
            self.reply(HEALTH)
        elif path == "/v1/keys":
            if state["mode"] != "router":
                return self.refused()
            self.reply({"object": "list", "path": "C:\\setup\\api-keys.json", "problem": None, "groups": ["web", "files", "git"],
                        "data": [{"name": k["name"], "tools": k["tools"], "created": 1764900000} for k in state["keys"]]})
        elif path in ("/experts", "/profile", "/v1/requests", "/v1/models/installed", "/v1/presets", "/v1/models/settings", "/v1/logs", "/v1/tools"):
            self.reply({"data": [], "enabled": False})
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        path = self.path.split("?")[0]
        state["posts"].append((path, body))
        if path == "/v1/keys":
            name, tools = body.get("name"), body.get("tools")
            if any(k["name"].lower() == str(name).lower() for k in state["keys"]):
                return self.reply({"error": {"message": f"a key called {name} exists already (remove it first)"}}, 400)
            if not isinstance(tools, list) or "write" in tools:
                return self.reply({"error": {"message": "`write` changes things and asks a person first"}}, 400)
            token = "coli-" + secrets.token_urlsafe(32)
            state["keys"].append({"name": name, "tools": sorted(tools)})
            self.reply({"status": "created", "key": token, "name": name, "tools": sorted(tools)})
        elif path == "/v1/keys/delete":
            before = len(state["keys"])
            state["keys"] = [k for k in state["keys"] if k["name"] != body.get("name")]
            if len(state["keys"]) == before:
                return self.reply({"error": {"message": "No key is called that."}}, 404)
            self.reply({"status": "removed", "name": body.get("name")})
        else:
            self.reply({})


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}"
errors = []
results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def open_system(browser, theme="dark"):
    context = browser.new_context(viewport={"width": 1280, "height": 1400}, locale="en-US", reduced_motion="reduce")
    context.add_init_script(f"""try {{ if (!sessionStorage.getItem('seeded')) {{ localStorage.clear(); localStorage.setItem('colibri.theme', {json.dumps(theme)});
        sessionStorage.setItem('seeded', '1') }} }} catch (e) {{}}""")
    page = context.new_page()
    page.set_default_timeout(15000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    expect(page.locator(".model-button")).to_contain_text("gemma-4-colibri")
    page.get_by_role("button", name="Settings", exact=True).click()
    page.locator(".settings-tabs").get_by_role("button", name="System", exact=True).click()
    return context, page


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"], executable_path=os.environ.get("CHROME_PATH") or None)

    # a router without keys, and a page that holds a key of its own, have no section
    for mode in ("old", "scoped"):
        state.update(mode=mode, keys=[])
        context, page = open_system(browser)
        page.wait_for_timeout(800)
        check(f"no section for a router that answers {'404' if mode == 'old' else '403'}", page.locator(".api-keys").count() == 0)
        context.close()

    state.update(mode="router", keys=[], posts=[])
    context, page = open_system(browser)
    section = page.locator(".api-keys")
    expect(section).to_be_visible()
    check("it says there are none and offers the form", "No keys of their own yet." in section.inner_text() and section.get_by_role("button", name="Make key").is_disabled())
    check("the groups offered are Web, Files and Git, never write", [t.strip() for t in section.locator(".tools-write").all_inner_texts()] == ["Web", "Files", "Git"])

    section.get_by_label("Key name").fill("laptop")
    section.get_by_label("Web").check()
    section.get_by_label("Git").check()
    section.get_by_role("button", name="Make key").click()
    expect(section.get_by_test_id("made-key")).to_be_visible()
    shown = section.get_by_test_id("made-key").inner_text()
    check("the key is shown once, with its warning", shown.startswith("coli-") and len(shown) > 40 and "keeps only a hash" in section.inner_text(), shown[:12])
    check("the request carried the name and the ticked groups, in order", state["posts"][-1] == ("/v1/keys", {"name": "laptop", "tools": ["web", "git"]}), str(state["posts"][-1]))
    check("the list shows the new key and what it may use (the router sorts the names)", "laptop" in section.locator(".tools-folders").inner_text() and "git, web" in section.locator(".tools-folders").inner_text())
    check("the form is empty again", section.get_by_label("Key name").input_value() == "" and not section.get_by_label("Web").is_checked())
    page.reload()
    expect(page.locator(".model-button")).to_contain_text("gemma-4-colibri")
    page.get_by_role("button", name="Settings", exact=True).click()
    page.locator(".settings-tabs").get_by_role("button", name="System", exact=True).click()
    expect(page.locator(".api-keys")).to_be_visible()
    check("after a reload the key is listed and its value is gone", page.locator(".api-keys [data-testid=made-key]").count() == 0 and "laptop" in page.locator(".api-keys").inner_text())

    section = page.locator(".api-keys")
    section.get_by_label("Key name").fill("Laptop")
    section.get_by_role("button", name="Make key").click()
    expect(section.locator("[role=alert]")).to_contain_text("already")
    check("a name that is taken is refused before the router is asked", len([q for q in state["posts"] if q[0] == "/v1/keys"]) == 1)
    section.get_by_label("Key name").fill("bad name")
    section.get_by_role("button", name="Make key").click()
    expect(section.locator("[role=alert]")).to_contain_text("1 to 32")

    section.get_by_label("Key name").fill("phone")
    section.get_by_role("button", name="Make key").click()
    expect(section.get_by_test_id("made-key")).to_be_visible()
    check("a key with no groups is listed as models only", "models only" in section.locator(".tools-folders").inner_text())
    section.get_by_role("button", name="Done").click()
    check("Done takes the key off the page", section.locator("[data-testid=made-key]").count() == 0)

    section.get_by_role("button", name="Remove the key laptop").click()
    expect(section.get_by_text("Remove laptop? Whatever uses it stops working.")).to_be_visible()
    section.get_by_role("button", name="Keep").click()
    check("Keep leaves it", "laptop" in section.locator(".tools-folders").inner_text() and state["posts"][-1][0] == "/v1/keys")
    section.get_by_role("button", name="Remove the key laptop").click()
    section.get_by_role("button", name="Yes, remove the key laptop").click()
    expect(section.locator(".tools-folders")).not_to_contain_text("laptop")
    check("Remove asks, then removes it from the router", state["posts"][-1] == ("/v1/keys/delete", {"name": "laptop"}) and [k["name"] for k in state["keys"]] == ["phone"])
    context.close()

    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        for theme in ("light", "dark"):
            state.update(mode="router", keys=[{"name": "laptop", "tools": ["git", "web"]}, {"name": "phone", "tools": []}], posts=[])
            context, page = open_system(browser, theme)
            section = page.locator(".api-keys")
            expect(section).to_be_visible()
            section.get_by_label("Key name").fill("ci")
            section.get_by_label("Files").check()
            section.get_by_role("button", name="Make key").click()
            expect(section.get_by_test_id("made-key")).to_be_visible()
            section.screenshot(path=str(SHOTS / f"api_keys_{theme}.png"))
            context.close()
    browser.close()

check("no page errors", not errors, "; ".join(errors))
failed = [r for r in results if not r[1]]
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
