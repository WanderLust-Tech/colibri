"""Browser check of the JoyCaption caption row's JSON chip.

Run `npm run build`, then `python3 tests/caption_ui.py [dist-dir] [screenshot-dir]` (needs Playwright and a Chromium; set CHROME_PATH
to use another Chromium binary, for example Edge). A local fixture server stands in for the gateway: it lists JoyCaption and a Gemma
model, and answers a chat request with a JSON caption after keeping the request's body, so the test can look at what the dashboard
sends. No model or credentials needed. With a screenshot directory it also writes the row in both themes.
"""
import json
import os
import struct
import sys
import tempfile
import threading
import zlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist"
SHOTS = Path(sys.argv[2]) if len(sys.argv) > 2 else None
HEALTH = {"status": "ok", "kv_slots": 1, "scheduler": {"active": 0, "capacity": 1, "queued": 0, "max_queue": 8, "completed": 0, "rejected": 0, "timed_out": 0, "cancelled": 0},
          "features": {"api": 1, "router": True, "model_switch": "load", "server_log": True, "presets": False, "request_log": False, "json_mode": True}}
ANSWER = '{"caption": "A red barn under a blue sky.", "mood": "Sunny", "tags": ["barn", "sky"]}'
requests = []


def png() -> bytes:
    """A 2x2 PNG, enough for the attach button."""
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\xc8\x20\x20" * 2 for _ in range(2))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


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
            self.reply({"data": [{"id": "joycaption-beta-one-colibri", "capabilities": ["chat"], "context_length": 8192},
                                 {"id": "gemma-4-colibri", "capabilities": ["chat"], "context_length": 32768}]})
        elif path == "/health":
            self.reply(HEALTH)
        elif path in ("/experts", "/profile", "/v1/requests", "/v1/models/installed", "/v1/presets", "/v1/models/settings", "/v1/logs"):
            self.reply({"data": [], "enabled": False})
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.split("?")[0].endswith("/chat/completions"):
            requests.append(body)
            events = [{"choices": [{"delta": {"content": ANSWER}}]},
                      {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42}}]
            data = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            payload = data.encode()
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


def fresh(browser, model, theme="dark"):
    context = browser.new_context(viewport={"width": 1280, "height": 900}, locale="en-US", reduced_motion="reduce")
    context.add_init_script(f"""try {{ if (!sessionStorage.getItem('seeded')) {{ localStorage.clear(); localStorage.setItem('colibri.model', {json.dumps(model)});
        localStorage.setItem('colibri.theme', {json.dumps(theme)}); sessionStorage.setItem('seeded', '1') }} }} catch (e) {{}}""")
    page = context.new_page()
    page.set_default_timeout(15000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    return context, page


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"], executable_path=os.environ.get("CHROME_PATH") or None)

    # a model that is not JoyCaption has no row
    context, page = fresh(browser, "gemma-4-colibri")
    expect(page.locator(".model-button")).to_contain_text("gemma-4-colibri")
    check("another model has no caption row", page.locator(".caption-modes").count() == 0)
    context.close()

    context, page = fresh(browser, "joycaption-beta-one-colibri")
    expect(page.locator(".caption-modes")).to_be_visible()
    chip = page.locator(".caption-modes").get_by_role("button", name="JSON")
    draft = page.get_by_placeholder("Message colibrì…")
    check("the JSON chip is off to begin with", chip.get_attribute("aria-pressed") == "false")

    page.locator(".caption-modes select").first.select_option("casual")
    base = draft.input_value()
    check("a picked mode writes its prompt, with no JSON sentence", base.startswith("Write a descriptive caption") and "JSON" not in base, base)

    chip.click()
    with_json = draft.input_value()
    check("the chip pressed adds the sentence naming the keys", chip.get_attribute("aria-pressed") == "true" and with_json == base + " Answer as JSON with the keys caption (the description, as asked above), mood (one or two words) and tags (an array of short strings).", with_json)
    chip.click()
    check("the chip released takes it out again", chip.get_attribute("aria-pressed") == "false" and draft.input_value() == base)

    chip.click()
    page.locator(".caption-modes select").nth(1).select_option("long")
    check("a length picked with JSON on keeps the sentence", "Answer as JSON" in draft.input_value() and "long descriptive caption" in draft.input_value())

    # what is sent: the schema, thinking off, the picture
    pic = Path(tempfile.gettempdir()) / "caption_ui.png"
    pic.write_bytes(png())
    page.locator("input[type=file][accept='image/*']").first.set_input_files(str(pic))
    page.get_by_role("button", name="Send message").click()
    expect(page.locator(".message-body").last).to_contain_text("A red barn", timeout=15000)
    body = requests[-1]
    fmt = body.get("response_format") or {}
    schema = (fmt.get("json_schema") or {}).get("schema") or {}
    check("the request carries the caption schema", fmt.get("type") == "json_schema" and fmt["json_schema"].get("name") == "caption"
          and list(schema.get("properties", {})) == ["caption", "mood", "tags"] and schema.get("required") == ["caption", "mood", "tags"], json.dumps(fmt)[:200])
    check("thinking is off for it", body.get("enable_thinking") is False)
    content = body["messages"][-1]["content"]
    check("the picture goes with it", isinstance(content, list) and any(part.get("type") == "image_url" for part in content))

    # persistence
    page.reload()
    expect(page.locator(".caption-modes")).to_be_visible()
    check("the chip is remembered", page.locator(".caption-modes").get_by_role("button", name="JSON").get_attribute("aria-pressed") == "true")

    reasoning = page.get_by_role("button", name="Reasoning")
    check("the Reasoning chip is off and disabled while JSON is on", reasoning.is_disabled() and reasoning.get_attribute("aria-pressed") == "false")

    # off: nothing but the words
    page.locator(".caption-modes").get_by_role("button", name="JSON").click()
    check("and back with the JSON chip off", not reasoning.is_disabled())
    page.get_by_placeholder("Message colibrì…").fill("Describe this.")
    page.get_by_role("button", name="Send message").click()
    expect(page.locator(".message-body").last).to_contain_text("A red barn", timeout=15000)
    check("with the chip off the request has no response_format", len(requests) >= 2 and "response_format" not in requests[-1], str(sorted(requests[-1])))
    check("with the chip off thinking is left to its own switch", "enable_thinking" in requests[-1])
    context.close()

    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        for theme in ("light", "dark"):
            context, page = fresh(browser, "joycaption-beta-one-colibri", theme)
            expect(page.locator(".caption-modes")).to_be_visible()
            page.locator(".caption-modes select").first.select_option("casual")
            page.locator(".caption-modes").get_by_role("button", name="JSON").click()
            page.locator(".composer").first.screenshot(path=str(SHOTS / f"caption_json_{theme}.png"))
            context.close()
    browser.close()

check("no page errors", not errors, "; ".join(errors))
failed = [r for r in results if not r[1]]
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
