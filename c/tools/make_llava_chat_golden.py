#!/usr/bin/env python3
"""Write tests/llava_chat_golden.json: what JoyCaption's own chat_template.json renders (transformers' apply_chat_template on the
real checkpoint's processor), with the picture token expanded to three tokens and the BOS the tokenizer adds written out, for a
few conversations. tests/test_llava_chat.py holds llava_chat.render to it byte for byte.

    python3 tools/make_llava_chat_golden.py MODEL_DIR > tests/llava_chat_golden.json

MODEL_DIR is a download of fancyfeast/llama-joycaption-beta-one-hf-llava (only the small files are read)."""
import json
import sys

from transformers import AutoProcessor

CASES = [
    [{"role": "system", "content": "You are a helpful image captioner."},
     {"role": "user", "content": "Write a long descriptive caption for this image in a formal tone."}],
    [{"role": "user", "content": "  Describe it.  "}],
    [{"role": "user", "content": "Caption <|reserved_special_token_69|> this"}],
    [{"role": "system", "content": ""},
     {"role": "user", "content": "Generate only comma-separated Danbooru tags (lowercase_underscores).\n\nNo extra text."}],
    [{"role": "user", "content": "x\ny\n\nz"}],
]
IMAGE = "<|reserved_special_token_69|>"

proc = AutoProcessor.from_pretrained(sys.argv[1])
out = []
for messages in CASES:
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    out.append({"messages": messages, "hf": "<|begin_of_text|>" + text.replace(IMAGE, IMAGE * 3)})
print(json.dumps(out, ensure_ascii=False, indent=1))
