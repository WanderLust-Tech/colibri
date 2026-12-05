"""Browser check of the Time shift control of an image model that has one (Z-Image).

Run `npm run build`, then `python3 tests/image_shift_ui.py [dist-dir] [screenshot-dir]` (needs Playwright and a Chromium; set CHROME_PATH to use another
Chromium binary, for example Edge). A local fixture server stands in for the router: it lists a Z-Image-like model (with `image.shift`: default 3, 1 to 10)
and a Qwen-Image-like one (without), and answers a streamed image request after keeping its body, so the test can see what the dashboard sends. The picture
it answers is a 1x1 PNG, and its `colibri` block says the shift it was asked for, as the real engine does.
"""
import base64
import json
import os
import struct
import sys
import threading
import time
import zlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist"
SHOTS = Path(sys.argv[2]) if len(sys.argv) > 2 else None
HEALTH = {"status": "ok", "kv_slots": 1, "scheduler": {"active": 0, "capacity": 1, "queued": 0, "max_queue": 8, "completed": 0, "rejected": 0, "timed_out": 0, "cancelled": 0},
          "features": {"api": 1, "router": True, "model_switch": "load", "server_log": True, "presets": False, "request_log": False, "json_mode": True}}
requests = []


def png_b64():
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = b"\x00" + b"\xc8\x20\x20"
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")).decode()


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
            self.reply({"data": [
                {"id": "z-image-turbo-colibri", "capabilities": ["image_generation"], "image": {"default_width": 768, "default_height": 768, "default_steps": 8,
                 "min_side": 256, "max_side": 2048, "multiple": 16, "shift": {"default": 3, "min": 1, "max": 10}}},
                {"id": "qwen-image-2.1-colibri", "capabilities": ["image_generation"], "image": {"default_width": 768, "default_height": 512, "default_steps": 8,
                 "min_side": 256, "max_side": 2048, "multiple": 32}}]})
        elif path == "/health":
            self.reply(HEALTH)
        elif path in ("/experts", "/profile", "/v1/requests", "/v1/models/installed", "/v1/presets", "/v1/models/settings", "/v1/logs", "/v1/keys", "/v1/tools"):
            self.reply({"data": [], "enabled": False})
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.split("?")[0].endswith("/images/generations"):
            requests.append(body)
            size = str(body.get("size", "768x768")).split("x")
            colibri = {"width": int(size[0]), "height": int(size[1]), "seed": body.get("seed", 1), "steps": body.get("steps", 8)}
            if body["model"].startswith("z-image"):
                colibri["shift"] = body.get("shift", 3)                  # the engine says the one it used
            done = {"created": 1, "data": [{"b64_json": png_b64()}], "colibri": colibri}
            payload = ("event: image_generation.completed\ndata: " + json.dumps(done) + "\n\ndata: [DONE]\n\n").encode()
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


def fresh(browser, model, theme="dark", seed=None):
    context = browser.new_context(viewport={"width": 1280, "height": 900}, locale="en-US", reduced_motion="reduce")
    extra = f"localStorage.setItem('colibri.imageShift', {json.dumps(seed)});" if seed is not None else ""
    context.add_init_script(f"""try {{ if (!sessionStorage.getItem('seeded')) {{ localStorage.clear(); localStorage.setItem('colibri.model', {json.dumps(model)});
        localStorage.setItem('colibri.theme', {json.dumps(theme)}); localStorage.setItem('colibri.imageSteps', '2'); {extra} sessionStorage.setItem('seeded', '1') }} }} catch (e) {{}}""")
    page = context.new_page()
    page.set_default_timeout(15000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    expect(page.locator(".model-button")).to_contain_text(model)
    return context, page


def draw(page, text="a fox"):
    """Generate one picture and return the request the server saw for it. Waits for a NEW picture (the count goes up) and for the request, not for 'an image is visible'."""
    import time
    page.get_by_placeholder("Describe the image to generate…").fill(text)
    before, shown = len(requests), page.locator(".image-turn img").count()
    page.get_by_role("button", name="Generate image").click()
    expect(page.locator(".image-turn img")).to_have_count(shown + 1, timeout=15000)
    for _ in range(100):
        if len(requests) == before + 1:
            break
        time.sleep(0.05)
    assert len(requests) == before + 1, (before, len(requests))
    return requests[-1]


def shift_input(page):
    return page.get_by_label("Time shift", exact=True)


def meta(page):
    return page.locator(".image-meta").last.inner_text()


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"], executable_path=os.environ.get("CHROME_PATH") or None)

    context, page = fresh(browser, "z-image-turbo-colibri")
    box = shift_input(page)
    expect(box).to_be_visible()
    check("a model with a shift has the control, showing the model's own", box.input_value() == "3")
    check("no reset while it is the model's own", page.get_by_role("button", name="Back to this model's own shift (3)").count() == 0)
    first = draw(page)
    check("untouched: the request has no shift", "shift" not in first, str(sorted(first)))
    check("and the picture's line has none", "shift" not in meta(page).lower())

    box.fill("5")
    check("typing a valid value shows the reset", page.get_by_role("button", name="Back to this model's own shift (3)").count() == 1)
    second = draw(page)
    check("the request carries it", second.get("shift") == 5, str(second.get("shift")))
    check("and the picture says so", "shift 5" in meta(page), meta(page))
    page.get_by_role("button", name="New seed").last.click()
    expect(page.locator(".image-turn img")).to_have_count(3, timeout=15000)
    while len(requests) < 3:
        time.sleep(0.05)
    check("again keeps the shift, with a new seed", requests[-1].get("shift") == 5 and requests[-1]["seed"] != second["seed"], str(requests[-1].get("shift")))

    box.fill("20"); box.blur()
    check("a value past the range is held at the top of it", box.input_value() == "10")
    check("and is what is sent", draw(page).get("shift") == 10)
    box.fill("2.46"); box.blur()
    check("a value is rounded to a tenth", box.input_value() == "2.5")
    check("and sent so", draw(page).get("shift") == 2.5)
    box.fill("3"); box.blur()
    check("typing the model's own value is no shift", draw(page).get("shift") is None and page.get_by_role("button", name="Back to this model's own shift (3)").count() == 0)
    box.fill("7"); box.blur()
    page.get_by_role("button", name="Back to this model's own shift (3)").click()
    check("the reset button goes back to the model's own", box.input_value() == "3" and "shift" not in draw(page))
    box.fill(""); box.blur()
    check("an empty field is the model's own too", box.input_value() == "3")
    box.fill("6"); box.blur()
    page.reload()
    expect(page.locator(".model-button")).to_contain_text("z-image-turbo-colibri")
    check("a value typed here is written down and comes back after a reload", shift_input(page).input_value() == "6", shift_input(page).input_value())
    context.close()

    # remembered across a reload
    context, page = fresh(browser, "z-image-turbo-colibri", seed="6.5")
    check("the choice is remembered", shift_input(page).input_value() == "6.5")
    check("and sent after a reload", draw(page).get("shift") == 6.5)
    # a model with no shift: no control, and the remembered shift is not sent
    page.get_by_role("button", name="z-image-turbo-colibri").first.click() if False else None
    context.close()
    context, page = fresh(browser, "qwen-image-2.1-colibri", seed="6.5")
    expect(page.get_by_label("Seed", exact=True)).to_be_visible()          # the image controls are up (the model list has come in), so an absent chip means something
    check("a model without a shift has no control", page.get_by_label("Time shift", exact=True).count() == 0)
    check("and never gets one, whatever was remembered", "shift" not in draw(page))
    context.close()

    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        for theme in ("light", "dark"):
            context, page = fresh(browser, "z-image-turbo-colibri", theme, seed="5")
            expect(shift_input(page)).to_be_visible()
            draw(page)
            page.locator(".composer").first.screenshot(path=str(SHOTS / f"image_shift_{theme}.png"))
            context.close()
    browser.close()

check("no page errors", not errors, "; ".join(errors))
failed = [r for r in results if not r[1]]
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
