"""Browser check of the chat's tool-group picker, beside the Tools switch.

Run `npm run build`, then `python3 tests/tool_groups_ui.py [dist-dir] [screenshot-dir]` (needs Playwright and a Chromium; set CHROME_PATH to use another
Chromium binary, for example Edge). A local fixture server stands in for the router: it lists the built-in tools the way GET /v1/tools does (which groups
are on is set by the test) and answers a chat request after keeping its body, so the test can look at the `colibri_tools` the dashboard sends.
"""
import json
import os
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
TOOLS = [("web_fetch", "web"), ("files_read", "files"), ("files_list", "files"), ("git_log", "git"), ("files_write", "write")]
state = {"on": {"web", "files", "git", "write"}, "chats": []}


def listing():
    return {"object": "list", "path": "C:\\setup\\tools-policy.json", "problem": None,
            "policy": {"folders": [{"path": "C:\\work", "write": True}], "web": True, "allowSecrets": False, "approvalSeconds": 120, "disabled": []},
            "data": [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}},
                      "colibri": {"group": g, "read_only": g != "write", "enabled": g in state["on"]}} for n, g in TOOLS]}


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

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/v1/models":
            self.reply({"data": [{"id": "gemma-4-colibri", "capabilities": ["chat"], "context_length": 32768}]})
        elif path == "/health":
            self.reply(HEALTH)
        elif path == "/v1/tools":
            self.reply(listing())
        elif path in ("/experts", "/profile", "/v1/requests", "/v1/models/installed", "/v1/presets", "/v1/models/settings", "/v1/logs", "/v1/keys"):
            self.reply({"data": [], "enabled": False})
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.split("?")[0].endswith("/chat/completions"):
            state["chats"].append(body)
            events = [{"choices": [{"delta": {"content": "done"}}]}, {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}]
            payload = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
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


def fresh(browser, theme="dark"):
    context = browser.new_context(viewport={"width": 1280, "height": 900}, locale="en-US", reduced_motion="reduce")
    context.add_init_script(f"""try {{ if (!sessionStorage.getItem('seeded')) {{ localStorage.clear(); localStorage.setItem('colibri.model', 'gemma-4-colibri');
        localStorage.setItem('colibri.theme', {json.dumps(theme)}); sessionStorage.setItem('seeded', '1') }} }} catch (e) {{}}""")
    page = context.new_page()
    page.set_default_timeout(15000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    expect(page.locator(".model-button")).to_contain_text("gemma-4-colibri")
    return context, page


def send(page, text="hello"):
    page.get_by_placeholder("Message colibrì…").fill(text)
    before = len(state["chats"])
    page.get_by_role("button", name="Send message").click()
    expect(page.locator(".message-body").last).to_contain_text("done", timeout=15000)
    assert len(state["chats"]) == before + 1
    return state["chats"][-1]


def chip(page, name):
    return page.get_by_role("group", name="Tool groups").get_by_role("button", name=name, exact=True)


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"], executable_path=os.environ.get("CHROME_PATH") or None)

    context, page = fresh(browser)
    tools = page.get_by_role("button", name="Tools", exact=True)
    expect(tools).to_be_visible()
    check("no group chips while the Tools switch is off", page.get_by_role("group", name="Tool groups").count() == 0)
    check("with it off the request has no colibri_tools", "colibri_tools" not in send(page))

    tools.click()
    groups = page.get_by_role("group", name="Tool groups")
    expect(groups).to_be_visible()
    check("the groups the router has on are offered, in order", [t.strip() for t in groups.get_by_role("button").all_inner_texts()] == ["Web", "Files", "Git", "Write"])
    check("every group starts ticked", all(chip(page, n).get_attribute("aria-pressed") == "true" for n in ("Web", "Files", "Git", "Write")))
    check("all ticked sends true, as before", send(page).get("colibri_tools") is True)

    chip(page, "Files").click()
    check("a group turned off shows as off", chip(page, "Files").get_attribute("aria-pressed") == "false")
    check("then the request names the ticked groups", send(page).get("colibri_tools") == ["web", "git", "write"])
    chip(page, "Write").click()
    check("two off: the request follows", send(page).get("colibri_tools") == ["web", "git"])

    page.reload()
    expect(page.locator(".model-button")).to_contain_text("gemma-4-colibri")
    expect(page.get_by_role("group", name="Tool groups")).to_be_visible()
    check("the choice is remembered across a reload", chip(page, "Files").get_attribute("aria-pressed") == "false" and chip(page, "Web").get_attribute("aria-pressed") == "true")
    check("and so is what is sent", send(page).get("colibri_tools") == ["web", "git"])

    chip(page, "Git").click()
    check("only Web is left ticked", [n for n in ("Web", "Files", "Git", "Write") if chip(page, n).get_attribute("aria-pressed") == "true"] == ["Web"])
    chip(page, "Web").click()
    check("the last ticked group cannot be turned off", chip(page, "Web").get_attribute("aria-pressed") == "true" and send(page).get("colibri_tools") == ["web"])
    chip(page, "Files").click()
    chip(page, "Git").click()
    chip(page, "Write").click()
    check("ticking them all again sends true", send(page).get("colibri_tools") is True)
    context.close()

    # a router with one group on has nothing to pick
    state["on"] = {"web"}
    context, page = fresh(browser)
    page.get_by_role("button", name="Tools", exact=True).click()
    check("one group on: no picker, and the request is true", page.get_by_role("group", name="Tool groups").count() == 0 and send(page).get("colibri_tools") is True)
    context.close()

    # a group the router has off is not offered, and a stored 'off' for it costs nothing
    state["on"] = {"web", "git"}
    context, page = fresh(browser)
    page.evaluate("localStorage.setItem('colibri.toolsOff', 'files,write')")
    page.reload()
    expect(page.locator(".model-button")).to_contain_text("gemma-4-colibri")
    page.get_by_role("button", name="Tools", exact=True).click()
    groups = page.get_by_role("group", name="Tool groups")
    expect(groups).to_be_visible()
    check("only the groups that are on are offered", [t.strip() for t in groups.get_by_role("button").all_inner_texts()] == ["Web", "Git"])
    check("a stored off for a group that is not offered changes nothing", send(page).get("colibri_tools") is True)
    context.close()

    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        state["on"] = {"web", "files", "git", "write"}
        for theme in ("light", "dark"):
            context, page = fresh(browser, theme)
            page.get_by_role("button", name="Tools", exact=True).click()
            expect(page.get_by_role("group", name="Tool groups")).to_be_visible()
            chip(page, "Files").click()
            page.locator(".composer").first.screenshot(path=str(SHOTS / f"tool_groups_{theme}.png"))
            context.close()
    browser.close()

check("no page errors", not errors, "; ".join(errors))
failed = [r for r in results if not r[1]]
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
