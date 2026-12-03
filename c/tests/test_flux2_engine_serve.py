"""The real flux2 engine behind image_engine.ImageEngine, on the tiny fixture.

The gateway and TUI tests run against tools/qwenimage_stub.py; this one holds the C engine to the same protocol:
frames of the right size, the same seed giving the same bytes, a refused size or a CANCEL leaving the engine ready for
the next request, and EOF as a clean exit.

Needs FLUX2_TINY (a directory written by tools/make_flux2_tiny.py) and the engine built (make flux2); skipped
otherwise.
  FLUX2_TINY=/path/tiny python3 -m unittest -v tests.test_flux2_engine_serve"""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import image_engine  # noqa: E402

TINY = os.environ.get("FLUX2_TINY")
ENGINE = HERE / ("flux2.exe" if sys.platform == "win32" else "flux2")


@unittest.skipUnless(TINY and ENGINE.exists(), "needs FLUX2_TINY and a built flux2")
class RealEngineServe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = []
        cls.engine = image_engine.ImageEngine(ENGINE, TINY, load_timeout=300,
                                              on_log=cls.logs.append, on_stderr=cls.logs.append)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def generate(self, seed, width=256, height=256, **kw):
        return self.engine.generate("a red fox in the snow", width, height, 2, seed, **kw)

    def test_ready_says_what_the_engine_takes(self):
        info = self.engine.info
        self.assertEqual(info["model"], "flux2-klein")
        self.assertEqual((info["multiple"], info["min_side"], info["max_side"]), (16, 256, 2048))
        self.assertTrue(self.engine.can_edit)
        self.assertEqual(info["max_edit_images"], image_engine.MAX_EDIT_IMAGES)
        self.assertEqual(info["ref_resolution"], {"default": 768, "min": 256, "max": 1024})

    def test_image_frame_and_determinism(self):
        first = self.generate(7)
        self.assertEqual((first["width"], first["height"], first["channels"]), (256, 256, 4))
        self.assertEqual(len(first["rgba"]), 256 * 256 * 4)
        self.assertEqual(first["seed"], 7)
        self.assertEqual(self.generate(7)["rgba"], first["rgba"], "same seed, different bytes")
        self.assertNotEqual(self.generate(8)["rgba"], first["rgba"], "the seed changed nothing")

    def test_sizes_are_multiples_of_16_not_32(self):
        odd = self.generate(3, width=272, height=256)        # 17 x 16 cells of 16: a multiple of 16, not of 32
        self.assertEqual((odd["width"], odd["height"]), (272, 256))
        self.assertEqual(len(odd["rgba"]), 272 * 256 * 4)
        padded = self.generate(3, width=288, height=272)     # 18 x 17 = 306 image tokens, no padding: the sequence is as long as the picture
        self.assertEqual(len(padded["rgba"]), 288 * 272 * 4)

    def test_refused_size_keeps_the_engine(self):
        with self.assertRaises(image_engine.ImageEngineError):
            self.generate(1, width=300)            # not a multiple of 16
        self.assertEqual(len(self.generate(1)["rgba"]), 256 * 256 * 4)

    def test_cancel_keeps_the_engine(self):
        with self.assertRaises(image_engine.ImageCancelled):
            self.engine.generate("a fox", 512, 512, 100, 2, cancelled=lambda: True)
        self.assertEqual(len(self.generate(2)["rgba"]), 256 * 256 * 4)

    def test_cancel_pipelined_with_its_gen(self):
        self.engine._send("GEN", {"id": "c1", "prompt": "x", "width": 256, "height": 256, "steps": 2})
        self.engine._send("CANCEL", {"id": "c1"})
        self.assertEqual(self._final("c1"), "cancelled")

    def test_abandoned_request_does_not_swallow_the_next(self):
        def boom(frame):
            if frame.get("stage") == "denoise":
                raise ConnectionResetError("client went away")
        with self.assertRaises(ConnectionResetError):
            self.engine.generate("a fox", 512, 512, 6, 1, on_progress=boom)
        self.assertEqual(len(self.generate(5)["rgba"]), 256 * 256 * 4)

    def test_engine_refuses_what_it_cannot_do(self):
        for steps in (0, 201):
            with self.assertRaises(image_engine.ImageEngineError):
                self.engine._send("GEN", {"id": "raw", "prompt": "x", "width": 256, "height": 256, "steps": steps})
                raise image_engine.ImageEngineError(self._final("raw"))
        self.assertEqual(len(self.generate(6)["rgba"]), 256 * 256 * 4)

    def test_one_step_is_allowed(self):
        # a one-step schedule has nothing to divide by zero: the distilled klein takes a single step
        self.engine._send("GEN", {"id": "one", "prompt": "a fox", "width": 256, "height": 256, "steps": 1, "seed": 1})
        while True:
            kind, body, payload = self.engine.events.get(timeout=60)
            if body.get("id") == "one" and kind in ("IMAGE", "ERROR"):
                self.assertEqual(kind, "IMAGE", body)
                break

    # -- editing ------------------------------------------------------------
    @staticmethod
    def picture(width, height, phase=0):
        """A smooth RGBA gradient with a clear corner, as the {"width","height","rgba"} an edit takes."""
        px = bytearray(width * height * 4)
        for y in range(height):
            for x in range(width):
                i = (y * width + x) * 4
                px[i:i + 4] = bytes(((x * 255 // width + phase) & 255, (y * 255 // height + 2 * phase) & 255,
                                     (x + y + phase) * 255 // (width + height) & 255,
                                     0 if x < width // 4 and y < height // 4 else 255))
        return {"width": width, "height": height, "rgba": bytes(px)}

    def edit(self, seed, pictures, width=None, height=None, **kw):
        return self.engine.generate("make it purple", width, height, 2, seed, images=pictures, **kw)

    def test_edit_frame_determinism_and_inputs(self):
        pic = self.picture(256, 256)
        first = self.edit(7, [pic])
        # no size: the first picture's, cut to a multiple of 16 (here 256 x 256 already)
        self.assertEqual((first["width"], first["height"], first["channels"]), (256, 256, 4))
        self.assertEqual(len(first["rgba"]), 256 * 256 * 4)
        self.assertEqual(self.edit(7, [pic])["rgba"], first["rgba"], "same seed and picture, different bytes")
        self.assertNotEqual(self.edit(8, [pic])["rgba"], first["rgba"], "the seed changed nothing")
        self.assertNotEqual(self.edit(7, [self.picture(256, 256, phase=90)])["rgba"], first["rgba"],
                            "the picture changed nothing")
        # an edit is not a plain generation, and a plain one still works afterwards
        self.assertNotEqual(self.generate(7)["rgba"], first["rgba"])
        self.assertEqual(len(self.generate(7)["rgba"]), 256 * 256 * 4)

    def test_edit_size_follows_the_first_picture(self):
        # Flux2KleinPipeline takes `height = height or image_height` in a loop: the first picture sets the size
        got = self.edit(3, [self.picture(272, 256), self.picture(256, 320, 40)])
        self.assertEqual((got["width"], got["height"]), (272, 256))
        cut = self.edit(3, [self.picture(283, 301)])            # 283 x 301: each side cut to a multiple of 16
        self.assertEqual((cut["width"], cut["height"]), (272, 288))

    def test_edit_two_pictures_and_a_given_size(self):
        got = self.edit(3, [self.picture(200, 300), self.picture(300, 200, 40)], width=320, height=256)
        self.assertEqual((got["width"], got["height"]), (320, 256))
        self.assertEqual(len(got["rgba"]), 320 * 256 * 4)

    def test_ref_resolution_changes_the_references(self):
        pic = self.picture(512, 512)
        full = self.edit(4, [pic], 256, 256)
        small = self.edit(4, [pic], 256, 256, ref_resolution=256)
        self.assertNotEqual(full["rgba"], small["rgba"], "ref_resolution changed nothing")

    def test_edit_refusals_keep_the_engine(self):
        import base64
        good = base64.b64encode(self.picture(64, 64)["rgba"]).decode()

        def refused(images, extra=None, pattern=None):
            self.engine._send("GEN", {"id": "bad", "prompt": "x", "steps": 2, "width": 256, "height": 256,
                                      "images": images, **(extra or {})})
            message = self._final("bad")
            if pattern:
                self.assertRegex(message, pattern)

        refused([{"width": 64, "height": 64, "data": good[:-4]}], pattern="does not decode")      # short
        refused([{"width": 64, "height": 64, "data": "not base64!"}], pattern="does not decode")
        refused([{"width": 65, "height": 64, "data": good}], pattern="does not decode")           # wrong size
        refused([{"width": 0, "height": 64, "data": good}], pattern="needs width and height")
        refused([{"width": 64, "height": 64}], pattern="needs width and height")
        refused([], pattern="1 to 4")
        refused([{"width": 64, "height": 64, "data": good}] * 5, pattern="1 to 4")
        refused([{"width": 64, "height": 64, "data": good}], {"ref_resolution": 100}, pattern="ref_resolution")
        refused([{"width": 64, "height": 64, "data": good}], {"ref_resolution": 2048}, pattern="ref_resolution")
        refused([{"width": 64, "height": 64, "data": good}], {"width": 300, "height": 256}, pattern="multiple of 16")
        refused([{"width": 4096, "height": 8, "data": good}], pattern="needs width and height|does not decode")
        small = base64.b64encode(self.picture(48, 64)["rgba"]).decode()
        refused([{"width": 48, "height": 64, "data": small}], pattern="picture 1.*at least 64")
        thin = base64.b64encode(self.picture(1000, 100)["rgba"]).decode()      # 10:1, the pipeline refuses over 8:1
        refused([{"width": 1000, "height": 100, "data": thin}], pattern="picture 1.*times the shorter")
        self.assertEqual(len(self.generate(9)["rgba"]), 256 * 256 * 4)

    def test_too_many_reference_tokens_is_refused(self):
        # four pictures worked at 1024 x 1024 make 4 x 4096 tokens: past the engine's limit before any work is done
        import base64
        big = base64.b64encode(bytes(1024 * 1024 * 4)).decode()
        self.engine._send("GEN", {"id": "rows", "prompt": "x", "steps": 2, "width": 256, "height": 256, "ref_resolution": 1024,
                                  "images": [{"width": 1024, "height": 1024, "data": big}] * 4})
        self.assertRegex(self._final("rows"), "image tokens")
        self.assertEqual(len(self.generate(9)["rgba"]), 256 * 256 * 4)

    def _final(self, rid):
        while True:
            kind, body, _payload = self.engine.events.get(timeout=60)
            if body.get("id") == rid and kind in ("IMAGE", "ERROR"):
                self.assertEqual(kind, "ERROR", body)
                return body.get("message")

    def test_progress_counts_completed_steps(self):
        seen = []
        self.generate(4, on_progress=lambda frame: seen.append((frame.get("stage"), frame.get("step"))))
        self.assertIn(("encode", 0), seen)
        self.assertIn(("denoise", 0), seen)
        self.assertIn(("decode", 2), seen)


@unittest.skipUnless(TINY and ENGINE.exists(), "needs FLUX2_TINY and a built flux2")
class RealEngineExit(unittest.TestCase):
    def test_eof_is_a_clean_exit(self):
        engine = image_engine.ImageEngine(ENGINE, TINY, load_timeout=300, on_log=lambda m: None,
                                          on_stderr=lambda m: None)
        engine.close()
        self.assertEqual(engine.process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
