"""Z-Image's time shift through the Python layers: the request rules, the engine client, POST /v1/images/generations (plain and streamed), the model listing and the
PNG's metadata. The engine is tools/qwenimage_stub.py with QWENIMAGE_STUB_SHIFT=1, which says what Z-Image's engine says in READY (`shift`: default 3, 1 to 10),
takes `shift` in GEN, draws a different picture for a different value and reports the one used; without the knob it is a model with no shift (Qwen-Image's).
The C engine's own handling is zimage.c's (the oracle and the serve test of tests/test_zimage_engine_serve.py)."""
import base64
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import image_engine as ie  # noqa: E402
import media_meta  # noqa: E402
from test_qwen_image_gateway import GatewayHarness, MODEL_ID, png_pixels  # noqa: E402

SHIFT = {"default": 3, "min": 1, "max": 10}
INFO = dict(ie.DEFAULT_INFO, shift=dict(SHIFT))


class RequestRulesTest(unittest.TestCase):
    def test_no_shift_is_none_whatever_the_model(self):
        self.assertIsNone(ie.image_request({"prompt": "a cat"}, INFO)["shift"])
        self.assertIsNone(ie.image_request({"prompt": "a cat"}, ie.DEFAULT_INFO)["shift"])
        self.assertIsNone(ie.image_request({"prompt": "a cat", "shift": None}, ie.DEFAULT_INFO)["shift"])

    def test_the_range_is_the_engines_and_includes_both_ends(self):
        for shift in (1, 1.0, 2.5, 3, 3.0, 9.99, 10, 10.0):
            with self.subTest(shift=shift):
                got = ie.image_request({"prompt": "a cat", "shift": shift}, INFO)["shift"]
                self.assertEqual((got, type(got)), (float(shift), float))
        narrow = dict(INFO, shift={"default": 2, "min": 1.5, "max": 4})
        self.assertEqual(ie.image_request({"prompt": "a cat", "shift": 4}, narrow)["shift"], 4.0)
        with self.assertRaises(ie.ImageRequestError):
            ie.image_request({"prompt": "a cat", "shift": 5}, narrow)

    def test_what_is_not_a_number_in_range_names_itself(self):
        for shift in (0, 0.99, 10.01, 11, -3, True, False, "3", "abc", [3], {"a": 1}, math.nan, math.inf, -math.inf):
            with self.subTest(shift=shift), self.assertRaises(ie.ImageRequestError) as caught:
                ie.image_request({"prompt": "a cat", "shift": shift}, INFO)
            self.assertEqual(caught.exception.param, "shift")
            self.assertIn("between 1 and 10", str(caught.exception))
            self.assertIn("3", str(caught.exception))                 # the model's own is said

    def test_a_model_without_a_shift_says_so(self):
        with self.assertRaises(ie.ImageRequestError) as caught:
            ie.image_request({"prompt": "a cat", "shift": 3}, ie.DEFAULT_INFO)
        self.assertEqual(caught.exception.param, "shift")
        self.assertIn("only Z-Image", str(caught.exception))


class EngineClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gw = GatewayHarness(QWENIMAGE_STUB_SHIFT=1)
        cls.engine = cls.gw.engine

    @classmethod
    def tearDownClass(cls):
        cls.gw.close()

    def test_ready_carries_the_range(self):
        self.assertEqual(self.engine.info["shift"], SHIFT)

    def test_generate_sends_the_shift_and_reports_the_one_used(self):
        default = self.engine.generate("a cat", 256, 256, 2, 5)
        self.assertEqual(default["shift"], 3, "no shift asked: the engine's own is reported")
        five = self.engine.generate("a cat", 256, 256, 2, 5, shift=5.0)
        self.assertEqual(five["shift"], 5)
        self.assertNotEqual(five["rgba"], default["rgba"])
        three = self.engine.generate("a cat", 256, 256, 2, 5, shift=3.0)
        self.assertEqual(three["rgba"], default["rgba"], "the model's own value is the default picture")
        self.assertEqual(self.engine.generate("a cat", 256, 256, 2, 5, shift=5.0)["rgba"], five["rgba"])

    def test_the_engine_refuses_a_value_the_gateway_would_have_refused_and_stays_usable(self):
        with self.assertRaises(ie.ImageEngineError) as caught:
            self.engine.generate("a cat", 256, 256, 2, 5, shift=11)
        self.assertIn("shift must be between 1 and 10", str(caught.exception))
        self.assertEqual(self.engine.generate("a cat", 256, 256, 2, 5)["shift"], 3)


class GatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gw = GatewayHarness(QWENIMAGE_STUB_SHIFT=1)

    @classmethod
    def tearDownClass(cls):
        cls.gw.close()

    def draw(self, **extra):
        status, _h, raw = self.gw.generate(prompt="a red fox", size="256x256", seed=7, steps=2, **extra)
        return status, json.loads(raw)

    def test_the_listing_says_what_the_model_takes(self):
        status, _h, raw = self.gw.request("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["data"][0]["image"]["shift"], SHIFT)
        status, _h, raw = self.gw.request(f"/v1/models/{MODEL_ID}")
        self.assertEqual(json.loads(raw)["image"]["shift"], SHIFT)

    def test_a_shift_changes_the_picture_and_is_in_the_answer(self):
        status, default = self.draw()
        self.assertEqual(status, 200, default)
        self.assertEqual(default["colibri"]["shift"], 3)
        status, five = self.draw(shift=5)
        self.assertEqual((status, five["colibri"]["shift"]), (200, 5))
        self.assertNotEqual(png_pixels(five["data"][0]["b64_json"])[3], png_pixels(default["data"][0]["b64_json"])[3])
        status, three = self.draw(shift=3)
        self.assertEqual(status, 200)
        self.assertEqual(png_pixels(three["data"][0]["b64_json"])[3], png_pixels(default["data"][0]["b64_json"])[3],
                         "the model's own value draws the default picture")
        self.assertEqual(png_pixels(five["data"][0]["b64_json"])[:3], (256, 256, 4))

    def test_a_fractional_shift_is_kept(self):
        status, body = self.draw(shift=2.5)
        self.assertEqual((status, body["colibri"]["shift"]), (200, 2.5))

    def test_the_picture_carries_the_shift_that_made_it(self):
        status, body = self.draw(shift=6.5)
        self.assertEqual(status, 200, body)
        meta = media_meta.read_png(base64.b64decode(body["data"][0]["b64_json"]))
        self.assertEqual(meta["shift"], 6.5)
        self.assertEqual(meta["seed"], 7)
        status, default = self.draw()
        self.assertEqual(media_meta.read_png(base64.b64decode(default["data"][0]["b64_json"]))["shift"], 3,
                         "what was used is recorded even when nobody asked")

    def test_a_streamed_picture_has_it_too(self):
        status, _h, events = self.gw.stream(prompt="a red fox", size="256x256", seed=7, steps=2, shift=4)
        self.assertEqual(status, 200)
        done = [data for name, data in events if name == "image_generation.completed"][0]
        self.assertEqual(done["colibri"]["shift"], 4)
        self.assertEqual(media_meta.read_png(base64.b64decode(done["data"][0]["b64_json"]))["shift"], 4)

    def test_a_bad_shift_is_a_400_naming_it_and_the_next_request_works(self):
        for shift in (0.5, 11, "3", True, [3], {"x": 1}):
            with self.subTest(shift=shift):
                status, body = self.draw(shift=shift)
                self.assertEqual(status, 400, body)
                self.assertEqual(body["error"]["param"], "shift")
                self.assertIn("between 1 and 10", body["error"]["message"])
        status, body = self.draw(shift=None)
        self.assertEqual((status, body["colibri"]["shift"]), (200, 3), "null is the same as leaving it out")
        self.assertEqual(self.draw()[0], 200)


class ModelWithoutShiftTest(unittest.TestCase):
    """Qwen-Image's engine has no time shift: the field is refused, and the listing does not offer it."""

    @classmethod
    def setUpClass(cls):
        cls.gw = GatewayHarness()

    @classmethod
    def tearDownClass(cls):
        cls.gw.close()

    def test_the_listing_has_no_shift(self):
        status, _h, raw = self.gw.request("/v1/models")
        self.assertNotIn("shift", json.loads(raw)["data"][0]["image"])

    def test_the_field_is_refused_with_the_reason(self):
        status, _h, raw = self.gw.generate(prompt="a red fox", size="256x256", seed=7, steps=2, shift=3)
        self.assertEqual(status, 400, raw)
        error = json.loads(raw)["error"]
        self.assertEqual(error["param"], "shift")
        self.assertIn("only Z-Image", error["message"])

    def test_no_shift_means_no_shift_in_the_answer_or_the_file(self):
        status, _h, raw = self.gw.generate(prompt="a red fox", size="256x256", seed=7, steps=2)
        self.assertEqual(status, 200, raw)
        body = json.loads(raw)
        self.assertNotIn("shift", body["colibri"])
        self.assertNotIn("shift", media_meta.read_png(base64.b64decode(body["data"][0]["b64_json"])))


class CliTest(unittest.TestCase):
    """`coli run --shift`, `coli chat --shift` and /shift in the image chat, as a person runs them, against the stub with a shift."""

    def setUp(self):
        import tempfile
        from qwen_image_fixture import STUB, make_fake_pipeline, stub_env
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = make_fake_pipeline(Path(self.tmp.name) / "z-image")
        self.images = Path(self.tmp.name) / "images"
        self.env = stub_env(0.0, QWENIMAGE_STUB_SHIFT=1, COLI_ENGINE=str(STUB), COLI_IMAGE_DIR=str(self.images))
        self.plain = stub_env(0.0, COLI_ENGINE=str(STUB), COLI_IMAGE_DIR=str(self.images))
        for env in (self.env, self.plain):
            for key in ("COLI_MODEL", "COLI_COLOR", "COLI_API_KEY"):
                env.pop(key, None)

    def run_coli(self, args, env=None, stdin=None):
        import subprocess
        cli = Path(__file__).resolve().parent.parent / "coli"
        return subprocess.run([sys.executable, str(cli), *args], env=env or self.env, input=stdin, capture_output=True, text=True, timeout=120,
                              cwd=str(cli.parent))

    def pixels(self, path):
        return ie.decode_png(Path(path).read_bytes())[3]

    def run_png(self, *flags, name="a.png"):
        out = Path(self.tmp.name) / name
        result = self.run_coli(["run", "--model", self.model, "--size", "256x256", "--steps", "2", "--seed", "5", "--out", str(out), *flags, "a red fox"])
        return result, out

    def test_run_takes_a_shift(self):
        default_result, default_png = self.run_png(name="default.png")
        self.assertEqual(default_result.returncode, 0, default_result.stderr)
        five_result, five_png = self.run_png("--shift", "5", name="five.png")
        self.assertEqual(five_result.returncode, 0, five_result.stderr)
        three_result, three_png = self.run_png("--shift", "3", name="three.png")
        self.assertEqual(three_result.returncode, 0, three_result.stderr)
        self.assertNotEqual(self.pixels(five_png), self.pixels(default_png))
        self.assertEqual(self.pixels(three_png), self.pixels(default_png), "the model's own value is the default picture")

    def test_run_refuses_a_shift_out_of_range_and_one_the_model_does_not_have(self):
        result, out = self.run_png("--shift", "11")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(out.exists())
        self.assertIn("--shift", result.stderr + result.stdout)
        self.assertIn("between 1 and 10", result.stderr + result.stdout)
        for bad in ("0.5", "-2"):
            self.assertNotEqual(self.run_png("--shift", bad)[0].returncode, 0, bad)
        # a model with no shift (Qwen-Image's engine): the flag is refused with the reason
        out = Path(self.tmp.name) / "q.png"
        result = self.run_coli(["run", "--model", self.model, "--size", "256x256", "--steps", "2", "--shift", "3", "--out", str(out), "a red fox"], env=self.plain)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("only Z-Image", result.stderr + result.stdout)

    def test_the_image_chat_has_a_shift_command(self):
        script = "/size 256x256\n/steps 2\n/seed 7\na fox\n/shift 6\na fox\n/shift 99\n/shift abc\n/shift default\na fox\n:q\n"
        result = self.run_coli(["chat", "--model", self.model, "--no-attach"], stdin=script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("time shift 6", result.stdout)
        self.assertIn("between 1 and 10", result.stdout)
        self.assertIn("the model's own time shift", result.stdout)
        self.assertIn("/shift", result.stdout)                      # offered in the opening line, for a model that has one
        saved = sorted(self.images.glob("*.png"))
        self.assertEqual(len(saved), 3, [p.name for p in saved])
        first, second, third = (self.pixels(p) for p in sorted(saved, key=lambda p: p.stat().st_mtime_ns))
        self.assertNotEqual(first, second, "the shift changed the picture")
        self.assertEqual(first, third, "/shift default is back to the model's own")

    def test_chat_takes_the_flag_and_a_model_without_a_shift_does_not_offer_the_command(self):
        result = self.run_coli(["chat", "--model", self.model, "--no-attach", "--shift", "4"], stdin="/size 256x256\n/steps 2\n/seed 7\na fox\n:q\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(self.images.glob("*.png"))), 1)
        plain = self.run_coli(["chat", "--model", self.model, "--no-attach"], env=self.plain, stdin="/shift 3\n:q\n")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertNotIn("/shift ·", plain.stdout)
        self.assertIn("only Z-Image", plain.stdout)

    def test_an_attached_chat_sends_it_to_the_server(self):
        import threading
        from openai_server import APIServer
        from qwen_image_fixture import STUB, stub_env
        engine = ie.ImageEngine(STUB, self.model, env=stub_env(0.0, QWENIMAGE_STUB_SHIFT=1), on_log=lambda _m: None)
        server = APIServer(("127.0.0.1", 0), engine, "z-image-turbo-colibri", None, 16)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.scheduler.close(), server.shutdown(), server.server_close(), engine.close(timeout=5)))
        base = f"http://127.0.0.1:{server.server_port}"
        script = "/size 256x256\n/steps 2\n/seed 7\na fox\n/shift 6\na fox\n:q\n"
        result = self.run_coli(["chat", "--attach", base], stdin=script)
        self.assertEqual(result.returncode, 0, result.stderr)
        saved = sorted(self.images.glob("*.png"), key=lambda p: p.stat().st_mtime_ns)
        self.assertEqual(len(saved), 2, result.stdout)
        self.assertNotEqual(self.pixels(saved[0]), self.pixels(saved[1]), "the second picture had the shift")


if __name__ == "__main__":
    unittest.main()
