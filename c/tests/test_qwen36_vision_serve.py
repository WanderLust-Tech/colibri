"""Images through qwen36's serve protocol (#1757): IMAGE frame, tower, generation.

The CLI oracle (tools/make_qwen36_vl_tiny.py, ./qwen36 cap 8 ref.json) holds the
engine token for token to transformers. This holds the SERVE path to that same
answer: the prompt goes in as text, the image as the IMAGE frame the gateway
sends, and the bytes that come back must be the reference's tokens decoded.
Then the refusals: patches that do not fit the grid, and placeholders that do
not match it. And a text-only turn still works after an image.

  QWEN36_VL_TINY=<converted container> QWEN36_VL_REF=<fixture>/ref.json \\
      python3 -m unittest tests.test_qwen36_vision_serve
"""
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ENGINE = (Path(os.environ["QWEN36_ENGINE"]) if os.environ.get("QWEN36_ENGINE")
          else HERE / ("qwen36.exe" if os.name == "nt" else "qwen36"))
FIXTURE = os.environ.get("QWEN36_VL_TINY")
REF = os.environ.get("QWEN36_VL_REF")
IMAGE_PAD, START, END = b"<|image_pad|>", b"<|vision_start|>", b"<|vision_end|>"


def expected_bytes(tokenizer, ids):
    """The bytes the engine sends for `ids` with this fixture's tokenizer."""
    by_id = {v: k for k, v in tokenizer["model"]["vocab"].items()}
    specials = {t["id"]: t["content"] for t in tokenizer["added_tokens"]}
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    unmap, spare = {}, 0
    for b in range(256):
        if b in direct:
            unmap[chr(b)] = b
        else:
            unmap[chr(256 + spare)] = b
            spare += 1
    out = b""
    for i in ids:
        if i in specials:
            out += specials[i].encode()
        else:
            out += bytes(unmap[c] for c in by_id[i])
    return out


class Qwen36VisionServe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (FIXTURE and REF and ENGINE.is_file()):
            raise unittest.SkipTest("QWEN36_VL_TINY / QWEN36_VL_REF not set, or qwen36 not built")
        cls.ref = json.loads(Path(REF).read_text())
        cls.tokenizer = json.loads((Path(FIXTURE) / "tokenizer.json").read_text())

    def start(self, snap, slots=1, extra=None, log=None):
        """`extra`: more environment for the engine; `log`: a file for its stderr."""
        env = dict(os.environ, SNAP=str(snap), SERVE="1", COLI_DENSE_I8="0",
                   OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", KV_SLOTS=str(slots), **(extra or {}))
        err = open(log, "wb") if log else subprocess.DEVNULL
        p = subprocess.Popen([str(ENGINE), "1", "8"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, env=env)
        def stop():
            p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()
            if log:
                err.close()
        self.addCleanup(stop)
        while b"READY" not in p.stdout.readline():
            pass
        return p

    def turn(self, p, rid, prompt, patches=None, grid=(0, 0), max_new=16):
        if patches is not None:
            blob = struct.pack(f"<{len(patches)}f", *patches)
            p.stdin.write(f"IMAGE {rid} {len(blob)} {grid[0]} {grid[1]}\n".encode() + blob + b"\n")
        p.stdin.write(f"SUBMIT {rid} 0 {len(prompt)} {max_new} 0.0 1.0\n".encode() + prompt + b"\n")
        p.stdin.flush()
        got = b""
        while True:
            line = p.stdout.readline().decode("utf-8", "replace").strip("\r\n\x01")
            if not line:
                return "EOF", got
            if line.startswith(f"DATA {rid} "):
                n = int(line.split()[2])
                got += p.stdout.read(n + 1)[:n]
            elif line.startswith(f"DONE {rid}") or line.startswith(f"ERROR {rid}"):
                return line, got

    def prompt(self):
        ids = self.ref["prompt_ids"]
        tokens = ids.count(300)
        return bytes([1, 2, 3]) + START + IMAGE_PAD * tokens + END + bytes([4, 5, 6])

    def test_serve_gives_the_oracle_tokens(self):
        p = self.start(FIXTURE)
        image = self.ref["image"]
        verdict, got = self.turn(p, "a", self.prompt(), image["patches"], (image["grid_h"], image["grid_w"]))
        self.assertTrue(verdict.startswith("DONE"), verdict)
        want = expected_bytes(self.tokenizer, self.ref["full_ids"][len(self.ref["prompt_ids"]):])
        self.assertEqual(got, want)
        # a different picture must change the answer, or the tower's rows are lost
        verdict, other = self.turn(p, "b", self.prompt(), [-v for v in image["patches"]],
                                   (image["grid_h"], image["grid_w"]))
        self.assertTrue(verdict.startswith("DONE"), verdict)
        self.assertNotEqual(other, got)
        # and the turn after an image is text only again
        verdict, _ = self.turn(p, "c", bytes([3, 4, 5]))
        self.assertTrue(verdict.startswith("DONE"), verdict)

    def test_several_conversations_with_an_image(self):
        """KV_SLOTS=3: an image turn decodes in the same steps as two text turns, and
        each gives what it gives alone: the image turn's decode rows sit at its own rope
        positions (pos + rope_delta), the others' at theirs."""
        texts = [bytes([3, 4, 5, 6]), bytes([7, 8, 9])]
        p = self.start(FIXTURE)
        alone = []
        for i, text in enumerate(texts):
            verdict, got = self.turn(p, f"t{i}", text)
            self.assertTrue(verdict.startswith("DONE"), verdict)
            alone.append(got)
        p = self.start(FIXTURE, slots=3)
        image, prompt = self.ref["image"], self.prompt()
        blob = struct.pack(f"<{len(image['patches'])}f", *image["patches"])
        w = f"SUBMIT m0 0 {len(texts[0])} 16 0.0 1.0\n".encode() + texts[0] + b"\n"
        w += f"IMAGE m1 {len(blob)} {image['grid_h']} {image['grid_w']}\n".encode() + blob + b"\n"
        w += f"SUBMIT m1 1 {len(prompt)} 16 0.0 1.0\n".encode() + prompt + b"\n"
        w += f"SUBMIT m2 2 {len(texts[1])} 16 0.0 1.0\n".encode() + texts[1] + b"\n"
        p.stdin.write(w)
        p.stdin.flush()
        got, ended = {"m0": b"", "m1": b"", "m2": b""}, {}
        while len(ended) < 3:
            line = p.stdout.readline().decode("utf-8", "replace").strip("\r\n\x01")
            self.assertTrue(line, "the engine closed its output")
            parts = line.split()
            if parts[0] == "DATA":
                n = int(parts[2])
                got[parts[1]] += p.stdout.read(n + 1)[:n]
            elif parts[0] in ("DONE", "ERROR"):
                ended[parts[1]] = line
        for rid in got:
            self.assertTrue(ended[rid].startswith("DONE"), ended[rid])
        want = expected_bytes(self.tokenizer, self.ref["full_ids"][len(self.ref["prompt_ids"]):])
        self.assertEqual(got["m1"], want)
        self.assertEqual(got["m0"], alone[0])
        self.assertEqual(got["m2"], alone[1])

    # ---- the same picture, turn after turn (a chat resends its screenshot every time) ----

    def log_file(self):
        f = tempfile.NamedTemporaryFile(suffix=".log", delete=False)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def picture_chat(self, extra=None, first_new=1):
        """The conversation: a turn with the picture, then the same prompt grown by a few bytes with the
        same picture. Returns the warm engine, what a cold engine answers to the grown prompt, what the
        warm one answered, and the warm engine's stderr file."""
        image = self.ref["image"]
        grid = (image["grid_h"], image["grid_w"])
        prompt = self.prompt()
        longer = prompt + bytes([7, 8, 9])
        cold = self.start(FIXTURE)
        verdict, want = self.turn(cold, "w", longer, image["patches"], grid)
        self.assertTrue(verdict.startswith("DONE"), verdict)
        log = self.log_file()
        p = self.start(FIXTURE, extra=dict({"COLI_PREFIX_LOG": "1"}, **(extra or {})), log=log)
        verdict, _ = self.turn(p, "a", prompt, image["patches"], grid, max_new=first_new)
        self.assertTrue(verdict.startswith("DONE"), verdict)
        verdict, got = self.turn(p, "b", longer, image["patches"], grid)
        self.assertTrue(verdict.startswith("DONE"), verdict)
        return p, want, got, log

    def test_the_same_picture_is_read_once_and_its_state_reused(self):
        p, want, got, log = self.picture_chat()
        self.assertEqual(got, want)                       # reuse changes the time and nothing else
        err = Path(log).read_text(errors="replace")
        self.assertEqual(err.count("the tower"), 1, err)  # the second turn did not run the tower again
        self.assertIn("read before", err)
        self.assertIn("[PREFIX] reusing", err)            # and read only what follows the held prompt

    def test_the_prompt_end_snapshot_serves_a_picture_too(self):
        """A reply of 16 tokens was fed back, so the next prompt diverges from the held state right
        after the prompt: the snapshot at the prompt's end is what a chat resumes from."""
        p, want, got, log = self.picture_chat(first_new=16)
        self.assertEqual(got, want)
        err = Path(log).read_text(errors="replace")
        self.assertIn("resuming from the prompt-end snapshot", err)
        self.assertEqual(err.count("the tower"), 1, err)

    def test_another_picture_does_not_get_the_state_of_the_first(self):
        image = self.ref["image"]
        grid = (image["grid_h"], image["grid_w"])
        other = [-v for v in image["patches"]]
        longer = self.prompt() + bytes([7, 8, 9])
        cold = self.start(FIXTURE)
        _, want_first = self.turn(cold, "w", longer, image["patches"], grid)
        cold = self.start(FIXTURE)
        _, want_other = self.turn(cold, "w", longer, other, grid)
        self.assertNotEqual(want_first, want_other)       # or this proves nothing
        log = self.log_file()
        p = self.start(FIXTURE, extra={"COLI_PREFIX_LOG": "1"}, log=log)
        self.turn(p, "a", self.prompt(), image["patches"], grid, max_new=1)
        _, got = self.turn(p, "b", longer, other, grid)
        self.assertEqual(got, want_other)                 # not the first picture's answer
        err = Path(log).read_text(errors="replace")
        self.assertEqual(err.count("the tower"), 2, err)  # a picture never seen runs the tower
        self.assertNotIn("[PREFIX] reusing", err)         # and the first picture's state is not its own

    def test_the_same_patches_at_another_grid_are_another_picture(self):
        """The tower's rows depend on the grid as much as on the bytes (the rope, the merge): the
        hash that names a picture holds both, or a picture sent at 2 x 16 patches would get the rows
        made for 4 x 8 (the same 8 tokens after the merge, the same bytes, another picture)."""
        image = self.ref["image"]
        grid = (image["grid_h"], image["grid_w"])
        turned = (grid[0] // 2, grid[1] * 2)
        prompt = self.prompt()
        cold = self.start(FIXTURE)
        _, want_first = self.turn(cold, "w", prompt, image["patches"], grid)
        cold = self.start(FIXTURE)
        _, want_turned = self.turn(cold, "w", prompt, image["patches"], turned)
        self.assertNotEqual(want_first, want_turned)      # or this proves nothing
        log = self.log_file()
        p = self.start(FIXTURE, extra={"COLI_PREFIX_LOG": "1"}, log=log)
        self.turn(p, "a", prompt, image["patches"], grid)
        _, got = self.turn(p, "b", prompt, image["patches"], turned)
        self.assertEqual(got, want_turned)
        err = Path(log).read_text(errors="replace")
        self.assertEqual(err.count("the tower"), 2, err)

    def test_the_rows_outlive_a_text_turn_in_between(self):
        image = self.ref["image"]
        grid = (image["grid_h"], image["grid_w"])
        longer = self.prompt() + bytes([7, 8, 9])
        cold = self.start(FIXTURE)
        _, want = self.turn(cold, "w", longer, image["patches"], grid)
        log = self.log_file()
        p = self.start(FIXTURE, extra={"COLI_PREFIX_LOG": "1"}, log=log)
        self.turn(p, "a", self.prompt(), image["patches"], grid)
        verdict, _ = self.turn(p, "t", bytes([3, 4, 5]))               # the held state is the text's now
        self.assertTrue(verdict.startswith("DONE"), verdict)
        _, got = self.turn(p, "b", longer, image["patches"], grid)
        self.assertEqual(got, want)
        err = Path(log).read_text(errors="replace")
        self.assertEqual(err.count("the tower"), 1, err)               # the picture's rows were still held
        self.assertIn("read before", err)

    def test_the_old_rule_is_one_switch_away(self):
        """Q36_VIS_REUSE=0: a state that holds a picture is not reused (the tower's rows still are)."""
        p, want, got, log = self.picture_chat(extra={"Q36_VIS_REUSE": "0"})
        self.assertEqual(got, want)
        err = Path(log).read_text(errors="replace")
        self.assertNotIn("[PREFIX] reusing", err)
        self.assertIn("tainted", err)

    def test_no_cache_runs_the_tower_every_turn(self):
        p, want, got, log = self.picture_chat(extra={"Q36_VIS_CACHE": "0"})
        self.assertEqual(got, want)
        err = Path(log).read_text(errors="replace")
        self.assertEqual(err.count("the tower"), 2, err)
        self.assertNotIn("read before", err)

    def test_refusals(self):
        p = self.start(FIXTURE)
        image = self.ref["image"]
        grid = (image["grid_h"], image["grid_w"])
        verdict, _ = self.turn(p, "d", self.prompt(), image["patches"][:-8], grid)
        self.assertIn("BAD_IMAGE", verdict)
        short = bytes([1]) + START + IMAGE_PAD * 3 + END
        verdict, _ = self.turn(p, "e", short, image["patches"], grid)
        self.assertIn("BAD_IMAGE", verdict)
        verdict, _ = self.turn(p, "f", bytes([3, 4, 5]))
        self.assertTrue(verdict.startswith("DONE"), verdict)


if __name__ == "__main__":
    unittest.main()
