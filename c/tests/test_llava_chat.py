"""JoyCaption's chat template and picture preprocessor (llava_chat.py, tools/llava_image.py).

    python -m unittest tests.test_llava_chat

tests/llava_chat_golden.json holds what the release's own chat_template.json renders (transformers' apply_chat_template on
fancyfeast/llama-joycaption-beta-one-hf-llava, with the processor's expansion of the picture token to three tokens instead of
729 and the BOS the tokenizer adds written out): our renderer must write the same bytes for a request with a picture in its first
user turn. How the file was made: tools/make_llava_chat_golden.py. The picture preprocessing was held to
SiglipImageProcessor's pixel_values with a max difference of 0 on nine pictures (RGB, RGBA, palette, grey, odd sizes)."""
import io
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "tools"))
import llava_chat  # noqa: E402

try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:                                   # pragma: no cover
    HAVE_PIL = False

GOLDEN = json.loads((HERE / "llava_chat_golden.json").read_text(encoding="utf-8"))


def with_picture(messages, tokens=3, every_user_turn=False):
    out = [dict(m) for m in messages]
    users = [i for i, m in enumerate(out) if m["role"] == "user"]
    for i in users if every_user_turn else users[:1]:
        out[i]["content"] = [{"type": "image_url", "image_url": {"url": "x"}, "_soft_tokens": tokens},
                             {"type": "text", "text": messages[i]["content"]}]
    return out


class Template(unittest.TestCase):
    def test_a_picture_turn_is_the_releases_template_byte_for_byte(self):
        for case in GOLDEN:
            every = case.get("every_user_turn", False)
            self.assertEqual(llava_chat.render(with_picture(case["messages"], every_user_turn=every)), case["hf"], case["messages"])

    def test_the_picture_token_count_is_the_engines(self):
        text = llava_chat.render(with_picture(GOLDEN[0]["messages"], tokens=729))
        self.assertEqual(text.count(llava_chat.IMAGE_TOKEN), 729)
        self.assertIn(llava_chat.IMAGE_BEGIN + llava_chat.IMAGE_TOKEN * 729 + llava_chat.IMAGE_END, text)

    def test_no_picture_means_no_markers(self):
        text = llava_chat.render([{"role": "user", "content": "hello"}])
        self.assertNotIn("reserved_special_token", text)
        self.assertTrue(text.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date"))
        self.assertTrue(text.endswith("<|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|>"
                                      "<|start_header_id|>assistant<|end_header_id|>\n\n"))

    def test_the_cue_can_be_left_off_and_history_is_plain_turns(self):
        messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "A cat."}, {"role": "user", "content": "more"}]
        text = llava_chat.render(messages, add_generation_prompt=False)
        self.assertTrue(text.endswith("<|start_header_id|>assistant<|end_header_id|>\n\nA cat.<|eot_id|>"
                                      "<|start_header_id|>user<|end_header_id|>\n\nmore<|eot_id|>"))

    def test_a_pictures_text_parts_are_joined_and_the_users_own_picture_token_is_dropped(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "  Caption "}, {"type": "image_url", "_soft_tokens": 2},
                                                 {"type": "text", "text": llava_chat.IMAGE_TOKEN + "this"}]}]
        text = llava_chat.render(messages)
        self.assertIn(llava_chat.IMAGE_END + "Caption this<|eot_id|>", text)
        self.assertEqual(text.count(llava_chat.IMAGE_TOKEN), 2)

    def test_several_pictures_in_a_message_each_get_their_markers_in_order_before_the_words(self):
        small, large = {"type": "image_url", "_soft_tokens": 2}, {"type": "image_url", "_soft_tokens": 3}
        text = llava_chat.render([{"role": "user", "content": [{"type": "text", "text": "Compare them."}, small, large]}])
        block = lambda n: llava_chat.IMAGE_BEGIN + llava_chat.IMAGE_TOKEN * n + llava_chat.IMAGE_END
        self.assertIn("<|end_header_id|>" + chr(10) * 2 + block(2) + block(3) + "Compare them.<|eot_id|>", text)

    def test_a_picture_in_a_later_turn_is_read_where_that_turn_begins(self):
        pic = {"type": "image_url", "_soft_tokens": 2}
        messages = [{"role": "user", "content": [pic, {"type": "text", "text": "One."}]}, {"role": "assistant", "content": "A cat."},
                    {"role": "user", "content": "Why?"}, {"role": "assistant", "content": "Fur."},
                    {"role": "user", "content": [{"type": "text", "text": "And this?"}, pic]}]
        text = llava_chat.render(messages)
        self.assertEqual(text.count(llava_chat.IMAGE_BEGIN), 2)
        self.assertIn("Why?<|eot_id|>", text)                    # a turn with no picture carries no markers
        self.assertTrue(text.index("Why?") > text.index(llava_chat.IMAGE_END) and
                        text.rindex(llava_chat.IMAGE_BEGIN) > text.index("Fur."))

    def test_the_users_own_picture_token_is_dropped_with_or_without_a_picture(self):
        text = llava_chat.render([{"role": "user", "content": "a" + llava_chat.IMAGE_TOKEN + "b"}])
        self.assertNotIn(llava_chat.IMAGE_TOKEN, text)
        self.assertIn("ab<|eot_id|>", text)

    def test_the_most_it_takes_is_rendered(self):
        pic = {"type": "image_url", "_soft_tokens": 2}
        text = llava_chat.render([{"role": "user", "content": [pic] * llava_chat.MAX_PICTURES}])
        self.assertEqual(text.count(llava_chat.IMAGE_BEGIN), llava_chat.MAX_PICTURES)

    def test_the_limit_is_the_engines(self):
        import re
        source = (HERE.parent / "joycaption.c").read_text(encoding="utf-8")
        self.assertEqual(llava_chat.MAX_PICTURES, int(re.search(r"#define MAX_PICS (\d+)", source).group(1)))

    def test_what_it_refuses(self):
        pic = {"type": "image_url", "_soft_tokens": 3}
        for bad, code in (
                ([{"role": "user", "content": [pic] * (llava_chat.MAX_PICTURES + 1)}], "too_many_images"),
                ([{"role": "user", "content": [pic]}, {"role": "assistant", "content": "b"},
                  {"role": "user", "content": [pic] * llava_chat.MAX_PICTURES}], "too_many_images"),
                ([{"role": "assistant", "content": [pic]}], "unsupported_content_order"),
                ([{"role": "system", "content": [pic]}, {"role": "user", "content": "x"}], "unsupported_content_order"),
                ([{"role": "tool", "content": "x"}], "invalid_request"),
                ([], "invalid_request")):
            with self.assertRaises(llava_chat.ChatError) as caught:
                llava_chat.render(bad)
            self.assertEqual(caught.exception.code, code, bad)


@unittest.skipUnless(HAVE_PIL, "needs Pillow")
class Preprocess(unittest.TestCase):
    @staticmethod
    def png(image):
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()

    def test_any_size_becomes_384_squared_rgb(self):
        import llava_image
        for size in ((640, 480), (10, 10), (33, 1000), (384, 384)):
            rgb, grid_h, grid_w = llava_image.preprocess(self.png(Image.new("RGB", size, (200, 30, 30))))
            self.assertEqual((len(rgb), grid_h, grid_w), (384 * 384 * 3, 27, 27))
            self.assertEqual(set(rgb[i:i + 3] for i in range(0, len(rgb), 3)), {bytes((200, 30, 30))})   # a flat colour stays flat

    def test_alpha_is_composited_onto_white_as_the_processor_does(self):
        import llava_image
        rgb, _, _ = llava_image.preprocess(self.png(Image.new("RGBA", (50, 50), (0, 0, 0, 0))))
        self.assertEqual(rgb[:3], bytes((255, 255, 255)))
        rgb, _, _ = llava_image.preprocess(self.png(Image.new("RGBA", (50, 50), (10, 20, 30, 255))))
        self.assertEqual(rgb[:3], bytes((10, 20, 30)))

    def test_grey_and_palette_pictures_are_read(self):
        import llava_image
        rgb, _, _ = llava_image.preprocess(self.png(Image.new("L", (40, 30), 77)))
        self.assertEqual(rgb[:3], bytes((77, 77, 77)))
        llava_image.preprocess(self.png(Image.new("P", (40, 30), 3)))

    def test_what_is_not_a_picture_is_refused(self):
        import llava_image
        with self.assertRaises(ValueError):
            llava_image.preprocess(b"not a picture")


if __name__ == "__main__":
    unittest.main()
