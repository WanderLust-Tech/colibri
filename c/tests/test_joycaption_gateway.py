"""JoyCaption through the gateway: what the engine is sent for a request, and what is refused.

    python -m unittest tests.test_joycaption_gateway

The engine is a double (the real one is tests/test_joycaption_engine_serve.py's subject): what is checked here is the prompt
the gateway builds (Llama 3 turns, the picture's markers and as many placeholders as the engine says a picture makes), the
picture the engine is handed (RGB bytes of a 384 x 384 picture, a 27 x 27 grid), and the refusals."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from test_openai_server import ScriptedEngine, _error_body, _post_chat, _spawn_test_server  # noqa: E402

try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:                                   # pragma: no cover
    HAVE_PIL = False


def data_uri(width, height, colour=(200, 30, 30)):
    import base64
    import io
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class PictureEngine(ScriptedEngine):
    """An engine that says it loaded a vision tower, and keeps the pictures it is handed."""
    model_dir = None

    def __init__(self, *args, vision=True, tokens="729", **kw):
        super().__init__(*args, **kw)
        self.vision = vision
        self.caps = {"vision": "1" if vision else "0", "img_tokens": tokens, "max_images": "8", "grammar": "1"}
        self.grammar = True
        self.images = []

    def generate(self, *args, image=None, **kw):
        self.images.append(image)
        return super().generate(*args, image=image, **kw)


@unittest.skipUnless(HAVE_PIL, "needs Pillow")
class Gateway(unittest.TestCase):
    def setUp(self):
        patcher = patch("openai_server.ARCH", "joycaption")
        patcher.start()
        self.addCleanup(patcher.stop)

    def server(self, **kw):
        self.engine = PictureEngine(chunks=["A red ", "square."], supports_logprobs_echo=False, supports_tok_ids=False, **kw)
        return _spawn_test_server(self, self.engine)

    def chat(self, base, content, **body):
        body.setdefault("model", "test-model")
        body.setdefault("messages", [{"role": "user", "content": content}])
        with _post_chat(base, body) as response:
            return json.load(response)

    def test_a_picture_becomes_markers_placeholders_and_an_image_frame(self):
        base = self.server()
        reply = self.chat(base, [{"type": "text", "text": "Write a long descriptive caption for this image."},
                                 {"type": "image_url", "image_url": {"url": data_uri(96, 48)}}])
        self.assertEqual(reply["choices"][0]["message"]["content"], "A red square.")
        prompt = self.engine.calls[0][0]
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                                          "Cutting Knowledge Date: December 2023\nToday Date: 26 July 2024\n\n"))
        self.assertIn("<|start_header_id|>user<|end_header_id|>\n\n<|reserved_special_token_70|>"
                      + "<|reserved_special_token_69|>" * 729 + "<|reserved_special_token_71|>"
                      "Write a long descriptive caption for this image.<|eot_id|>", prompt)
        self.assertTrue(prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n"))
        rgb, grid_h, grid_w = self.engine.images[0]
        self.assertEqual((len(rgb), grid_h, grid_w), (384 * 384 * 3, 27, 27))
        self.assertEqual(set(rgb[i:i + 3] for i in range(0, len(rgb), 3)), {bytes((200, 30, 30))})

    def test_the_engines_own_token_count_decides_the_placeholders(self):
        base = self.server(tokens="16")
        self.chat(base, [{"type": "image_url", "image_url": {"url": data_uri(40, 40)}}, {"type": "text", "text": "Caption it."}])
        self.assertEqual(self.engine.calls[0][0].count("<|reserved_special_token_69|>"), 16)

    def test_a_text_only_request_sends_no_picture(self):
        base = self.server()
        reply = self.chat(base, "Say hi.", messages=[{"role": "system", "content": "Be brief."},
                                                     {"role": "user", "content": "Say hi."}])
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        prompt = self.engine.calls[0][0]
        self.assertIn("Be brief.<|eot_id|>", prompt)
        self.assertNotIn("reserved_special_token", prompt)
        self.assertEqual(self.engine.images, [None])

    def test_several_pictures_in_one_message_are_sent_in_order_each_with_its_markers(self):
        base = self.server(tokens="16")
        red, blue = (200, 30, 30), (20, 40, 220)
        self.chat(base, [{"type": "text", "text": "Which of the two is bluer?"},
                         {"type": "image_url", "image_url": {"url": data_uri(40, 40, red)}},
                         {"type": "image_url", "image_url": {"url": data_uri(40, 40, blue)}}])
        prompt = self.engine.calls[0][0]
        block = "<|reserved_special_token_70|>" + "<|reserved_special_token_69|>" * 16 + "<|reserved_special_token_71|>"
        self.assertIn("<|end_header_id|>" + chr(10) * 2 + block + block + "Which of the two is bluer?<|eot_id|>", prompt)
        images = self.engine.images[0]
        self.assertEqual(len(images), 2)
        colours = [set(rgb[i:i + 3] for i in range(0, len(rgb), 3)) for rgb, _, _ in images]
        self.assertEqual(colours, [{bytes(red)}, {bytes(blue)}])

    def test_pictures_in_different_turns_go_to_the_engine_in_the_order_of_the_turns(self):
        base = self.server(tokens="16")
        red, blue = (200, 30, 30), (20, 40, 220)
        self.chat(base, None, messages=[
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_uri(40, 40, red)}}, {"type": "text", "text": "Caption it."}]},
            {"role": "assistant", "content": "A red square."},
            {"role": "user", "content": [{"type": "text", "text": "And this?"}, {"type": "image_url", "image_url": {"url": data_uri(40, 40, blue)}}]}])
        prompt = self.engine.calls[0][0]
        self.assertEqual(prompt.count("<|reserved_special_token_70|>"), 2)
        self.assertEqual(prompt.count("<|reserved_special_token_69|>"), 32)
        self.assertLess(prompt.index("A red square."), prompt.rindex("<|reserved_special_token_70|>"))
        colours = [set(rgb[i:i + 3] for i in range(0, len(rgb), 3)) for rgb, _, _ in self.engine.images[0]]
        self.assertEqual(colours, [{bytes(red)}, {bytes(blue)}])

    def test_a_json_schema_reaches_the_engine_as_a_grammar_with_pictures_and_without(self):
        base = self.server(tokens="16")
        schema = {"type": "json_schema", "json_schema": {"name": "c", "schema": {
            "type": "object", "properties": {"caption": {"type": "string"}}, "required": ["caption"]}}}
        self.chat(base, [{"type": "text", "text": "Caption it as JSON."}, {"type": "image_url", "image_url": {"url": data_uri(40, 40)}}],
                  response_format=schema)
        self.chat(base, "Say hi as JSON.", response_format={"type": "json_object"})
        self.assertIn('"caption"', self.engine.calls[0][5])
        self.assertTrue(self.engine.calls[1][5])
        self.assertIsNotNone(self.engine.images[0])

    def test_json_mode_is_refused_by_an_engine_that_does_not_constrain(self):
        base = self.server(tokens="16")
        self.engine.grammar = False
        status, error = _error_body(self, lambda: self.chat(base, "hi", response_format={"type": "json_object"}))
        self.assertEqual((status, error["code"]), (400, "unsupported_parameter"))

    def test_refusals(self):
        base = self.server()
        pic = {"type": "image_url", "image_url": {"url": data_uri(20, 20)}}
        status, error = _error_body(self, lambda: self.chat(base, [pic] * 9))
        self.assertEqual((status, error["code"]), (400, "too_many_images"))
        bad = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}      # past the limit, no picture is even decoded
        status, error = _error_body(self, lambda: self.chat(base, [bad] * 9))
        self.assertEqual((status, error["code"]), (400, "too_many_images"))
        status, error = _error_body(self, lambda: self.chat(
            base, None, messages=[{"role": "assistant", "content": [pic]}, {"role": "user", "content": "a"}]))
        self.assertEqual((status, error["code"]), (400, "unsupported_content_order"))
        status, error = _error_body(self, lambda: self.chat(base, "hi", tools=[{"type": "function", "function": {
            "name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]))
        self.assertEqual((status, error["code"]), (400, "unsupported_parameter"))
        status, error = _error_body(self, lambda: self.chat(base, [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64,AAAA"}}]))
        self.assertEqual((status, error["code"]), (400, "invalid_image"))
        self.assertEqual(self.engine.calls, [])                    # none of them reached the engine

    def test_an_engine_without_its_tower_refuses_a_picture_by_name(self):
        base = self.server(vision=False)
        status, error = _error_body(self, lambda: self.chat(base, [{"type": "image_url", "image_url": {"url": data_uri(20, 20)}}]))
        self.assertEqual(status, 400)
        self.assertIn("vision tower", error["message"])

    def test_the_model_card_lists_image_input(self):
        from urllib.request import Request, urlopen
        for vision, want in ((True, True), (False, False)):
            base = self.server(vision=vision)
            with urlopen(Request(base + "/v1/models", headers={"Authorization": "Bearer secret"}), timeout=5) as response:
                card = json.load(response)["data"][0]
            self.assertEqual("image" in card["input_modalities"], want, card)


if __name__ == "__main__":
    unittest.main()
