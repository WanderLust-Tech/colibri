"""The joycaption engine (joycaption.c) behind the gateway's own Engine class, on the tiny fixture.

    JOYCAPTION_TINY=/path/to/tiny python -m unittest -v tests.test_joycaption_engine_serve

Needs JOYCAPTION_TINY (a directory written by tools/make_llava_tiny.py) and the engine built (make joycaption); skipped
otherwise. The numbers are held to transformers by the engine's own oracle (`joycaption --model DIR --ref DIR/ref`, run by CI);
this holds the serve protocol: the handshake and its CAPS line, a greedy reply that does not change, a picture that changes the
reply and a different picture another one, KV reuse when a turn extends the last, a refused picture or placeholder count that
leaves the engine ready, two conversations, and EOF as a clean exit."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
TINY = os.environ.get("JOYCAPTION_TINY")
ENGINE = HERE / ("joycaption.exe" if sys.platform == "win32" else "joycaption")

SYSTEM = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
          "Today Date: 26 July 2024\n\n")
CUE = "<|start_header_id|>assistant<|end_header_id|>\n\n"
IMAGE = "<|reserved_special_token_69|>"
TOKENS = 16                      # the tiny tower: (60 // 14) ** 2


def prompt(text, picture=False):
    marks = "<|reserved_special_token_70|>" + IMAGE * TOKENS + "<|reserved_special_token_71|>" if picture else ""
    return SYSTEM + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + marks + text + "<|eot_id|>" + CUE


def picture(seed=0):
    return (bytes((i * 7 + seed * 53) % 256 for i in range(60 * 60 * 3)), 4, 4)


@unittest.skipUnless(TINY and ENGINE.exists(), "needs JOYCAPTION_TINY and a built joycaption")
class EngineServe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import openai_server
        cls.openai_server = openai_server
        with patch("openai_server.ARCH", "joycaption"):
            cls.engine = openai_server.Engine(ENGINE, TINY, cap=0, kv_slots=2,
                                              env=dict(os.environ, OMP_NUM_THREADS="2", CTX="1024", JC_BITS="16"))

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def ask(self, text, tokens=8, image=None, slot=0, picture_in_prompt=None):
        out = []
        pic = image is not None if picture_in_prompt is None else picture_in_prompt
        stats = self.engine.generate(prompt(text, pic), tokens, 0.0, 1.0, out.append, cache_slot=slot, image=image)
        return "".join(out), stats

    def test_the_handshake_says_what_was_loaded(self):
        self.assertIs(self.engine.vision, True)
        self.assertEqual(self.engine.caps.get("img_tokens"), str(TOKENS))
        self.assertEqual(self.engine.caps.get("ctx"), "1024")

    def test_a_greedy_reply_is_stable(self):
        first, stats = self.ask("the snow showed the sneer")
        self.assertGreater(stats["completion_tokens"], 0)
        self.assertEqual(self.ask("the snow showed the sneer")[0], first)

    def test_a_picture_changes_the_reply_and_another_picture_another_one(self):
        plain, _ = self.ask("describe", tokens=12)
        one, stats = self.ask("describe", tokens=12, image=picture(0))
        self.assertGreater(stats["prompt_tokens"], TOKENS)
        self.assertEqual(self.ask("describe", tokens=12, image=picture(0))[0], one)
        self.assertNotEqual(one, plain)
        self.assertNotEqual(self.ask("describe", tokens=12, image=picture(1))[0], one)

    def test_a_turn_that_extends_the_last_reuses_its_state(self):
        _, first = self.ask("count the words", image=picture(2))
        again, second = self.ask("count the words", image=picture(2))
        self.assertGreater(second.get("cached_tokens") or 0, first["prompt_tokens"] // 2)
        # the same words after another picture keep what comes before the picture and nothing from it on
        _, other = self.ask("count the words", image=picture(3))
        kept = other.get("cached_tokens") or 0
        self.assertLess(kept, second["cached_tokens"])
        self.assertLessEqual(kept + TOKENS, other["prompt_tokens"])

    def test_a_refused_picture_leaves_the_engine_ready(self):
        APIError = self.openai_server.APIError
        with self.assertRaises((APIError, RuntimeError)):
            self.ask("x", image=(b"short", 4, 4))                       # not 60 x 60 x 3 bytes
        with self.assertRaises((APIError, RuntimeError)):
            self.ask("x", image=picture(0), picture_in_prompt=False)    # a picture, but no placeholders in the prompt
        with self.assertRaises((APIError, RuntimeError)):
            self.ask("x", image=None, picture_in_prompt=True)           # placeholders, but no picture
        self.assertGreater(self.ask("still ready")[1]["completion_tokens"], 0)

    def test_two_conversations_do_not_mix(self):
        a, _ = self.ask("one", slot=0)
        b, _ = self.ask("two", slot=1)
        self.assertEqual(self.ask("one", slot=0)[0], a)
        self.assertEqual(self.ask("two", slot=1)[0], b)

    def test_a_prompt_that_does_not_fit_is_refused(self):
        APIError = self.openai_server.APIError
        with self.assertRaises((APIError, RuntimeError)):
            self.ask("word " * 600, tokens=8)
        self.assertGreater(self.ask("fits")[1]["completion_tokens"], 0)


@unittest.skipUnless(TINY and ENGINE.exists() and os.environ.get("COLI_VULKAN") == "1",
                     "needs COLI_VULKAN=1 (a card), JOYCAPTION_TINY and a VK build of joycaption")
class EngineChain(unittest.TestCase):
    """The layers on the device (joycaption_chain.h) against the CPU path (JC_VK_CHAIN=0), same prompts, greedy: the same
    words. The tiny model's logits differ in the last bits between the two, never enough to change a greedy choice here."""

    @classmethod
    def setUpClass(cls):
        import openai_server
        cls.engines = {}
        for name, chain in (("chain", "1"), ("cpu", "0")):
            with patch("openai_server.ARCH", "joycaption"):
                cls.engines[name] = openai_server.Engine(
                    ENGINE, TINY, cap=0, kv_slots=2,
                    env=dict(os.environ, OMP_NUM_THREADS="2", CTX="4096", JC_BITS="16", JC_VK_CHAIN=chain))

    @classmethod
    def tearDownClass(cls):
        for engine in cls.engines.values():
            engine.close()

    def ask(self, name, text, tokens=12, image=None, slot=0):
        out = []
        stats = self.engines[name].generate(prompt(text, image is not None), tokens, 0.0, 1.0, out.append, cache_slot=slot, image=image)
        return "".join(out), stats

    def test_the_same_words_with_a_picture_and_without(self):
        for image in (None, picture(1)):
            self.assertEqual(self.ask("chain", "describe the snow", image=image)[0], self.ask("cpu", "describe the snow", image=image)[0])

    def test_a_conversation_that_outgrows_the_mirror(self):
        # the mirror grows in steps of 2048 positions: a prompt a little under one step, and an answer that crosses it
        long_text = "the snow showed the sneer " * 175                     # about 2050 tokens with the template (the toy tokenizer merges little)
        chain = self.ask("chain", long_text, tokens=40)
        self.assertEqual(chain[0], self.ask("cpu", long_text, tokens=40)[0])
        self.assertGreater(chain[1]["prompt_tokens"] + chain[1]["completion_tokens"], 2048)

    def test_two_conversations_take_the_mirror_in_turn_and_a_turn_extends_the_last(self):
        a1 = self.ask("chain", "first conversation", slot=0)[0]
        b1 = self.ask("chain", "second conversation", slot=1)[0]
        self.assertEqual(self.ask("chain", "first conversation", slot=0)[0], a1)       # the mirror was the other one's: uploaded again
        self.assertEqual(self.ask("chain", "second conversation", slot=1)[0], b1)
        self.assertEqual(a1, self.ask("cpu", "first conversation", slot=0)[0])


@unittest.skipUnless(TINY and ENGINE.exists(), "needs JOYCAPTION_TINY and a built joycaption")
class EngineExit(unittest.TestCase):
    def test_eof_is_a_clean_exit(self):
        import openai_server
        with patch("openai_server.ARCH", "joycaption"):
            engine = openai_server.Engine(ENGINE, TINY, cap=0, env=dict(os.environ, OMP_NUM_THREADS="2", CTX="256", JC_BITS="16"))
        engine.close()
        self.assertEqual(engine.process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
