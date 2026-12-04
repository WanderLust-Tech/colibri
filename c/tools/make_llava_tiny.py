#!/usr/bin/env python3
"""A tiny random LLaVA (SigLIP vision tower + MLP projector + Llama) and its float32 reference from transformers.

    python3 tools/make_llava_tiny.py OUTDIR

Writes OUTDIR in the layout of fancyfeast/llama-joycaption-beta-one-hf-llava (config.json, sharded bf16 safetensors with
an index, tokenizer.json, chat_template.json, the processor files) with the real classes at toy widths, then runs the
reference and leaves OUTDIR/ref/ref.safetensors (+ picture.png, ref.json) for the C engine's oracle:

    COLI_IMG_BITS=16 ./joycaption --model OUTDIR --ref OUTDIR/ref

What is tiny and what is not (every width differs from the real model on purpose, so a hard-coded 4096, 1152 or 128
anywhere shows up):
  vision      SiglipVisionModel, 4 layers (the model reads hidden_states[-2], so the last one must not matter), hidden 32,
              2 heads, MLP 64, 60x60 pictures in 14x14 patches = 4 x 4 = 16 tokens (60 = 4 x 14 + 4: the convolution drops the
              remainder, as the real 384 = 27 x 14 + 6 does), gelu_pytorch_tanh, layer-norm eps 1e-6,
              random norm scales and biases and position embeddings
  projector   Linear(32, 64) + GELU + Linear(64, 64), both with biases
  text        LlamaForCausalLM, hidden 64, 3 layers, GQA 4/2, head_dim 16, MLP 128, rope_theta 500 with the llama3 scaling
              (factor 8, original 64: all three regimes of the frequency ramp occur), untied head, vocab 300
  tokenizer   byte-level BPE over the 256 bytes with a few merges, the Llama 3 split pattern, Llama 3's specials under their
              names (begin_of_text, header ids, eot, reserved 69/70/71 for the picture) and Llama 3's BOS post-processor
Every weight is random (seeded). The reference is float32 on the bf16-rounded weights, so with COLI_IMG_BITS=16 the engine
computes on exactly those and each stage must match to summation order.

Reference stack: transformers >= 5, torch 2.x (CPU), tokenizers, safetensors, numpy, Pillow."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

SEED = 20261204
VOCAB = 300
IMAGE_TOKEN = "<|reserved_special_token_69|>"
IMAGE_ID = 276
MERGES = [("Ġ", "t"), ("h", "e"), ("i", "n"), ("Ġt", "he"), ("o", "w"), ("Ġ", "s"), ("Ġs", "n"), ("Ġsn", "ow"),
          ("e", "d"), ("Ġ", "a"), ("r", "e"), ("Ċ", "Ċ")]
SPECIALS = {"<|begin_of_text|>": 270, "<|end_of_text|>": 271, "<|start_header_id|>": 272, "<|end_header_id|>": 273,
            "<|eot_id|>": 274, "<|reserved_special_token_70|>": 275, IMAGE_TOKEN: IMAGE_ID,
            "<|reserved_special_token_71|>": 277, "<|eom_id|>": 278}
SPLIT_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# JoyCaption's own chat template: a system turn with a fixed date, then the first user turn carries the picture's markers
# (begin 70, the picture 69, end 71) whether or not a picture is sent.
CHAT_TEMPLATE = ("{%- if not date_string is defined %}\n    {%- set date_string = \"26 July 2024\" %}\n{%- endif %}\n\n"
                 "{#- This block extracts the system message, so we can slot it into the right place. #}\n"
                 "{%- if messages[0]['role'] == 'system' %}\n    {%- set system_message = messages[0]['content'] %}\n"
                 "    {%- set messages = messages[1:] %}\n{%- else %}\n    {%- set system_message = \"\" %}\n{%- endif %}\n\n"
                 "{#- System message + builtin tools #}\n{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}\n"
                 "{{- \"Cutting Knowledge Date: December 2023\\n\" }}\n{{- \"Today Date: \" + date_string + \"\\n\\n\" }}\n"
                 "{{- system_message }}\n{{- \"<|eot_id|>\" }}\n\n\n{%- set first_user_message = True %}\n"
                 "{%- for message in messages %}\n    {%- if first_user_message and message['role'] == 'user' %}\n"
                 "\t\t{%- set first_user_message = False %}\n"
                 "\t    {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n<|reserved_special_token_70|>"
                 "<|reserved_special_token_69|><|reserved_special_token_71|>'+ message['content']"
                 ".replace('<|reserved_special_token_69|>', '').lstrip() + '<|eot_id|>' }}\n\t{%- else %}\n"
                 "        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] + "
                 "'<|eot_id|>' }}\n\t{%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n"
                 "    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n{%- endif %}\n")
PROMPT = "Write a long descriptive caption for this image in a formal tone."
SYSTEM = "You are a helpful image captioner."
TOK_CASES = ["Hello, world!", "  leading and trailing  ", "line one\nline two\n\nline four", "numbers 1234567 and 3.14159",
             "it's we're they'd I'll you've she'll", "tabs\tand   spaces", "snow showed the sneer, then he sowed",
             "unicode: éè 中文 \U0001f600 café", "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>",
             "", "a", "  ", "\n\n\n", "the the the the"]


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [(b, chr(c)) for b, c in zip(bs, cs)]


def write_tokenizer(out: Path):
    vocab = {ch: i for i, (_, ch) in enumerate(bytes_to_unicode())}
    for a, b in MERGES:
        vocab[a + b] = len(vocab)
    assert len(vocab) <= 270
    while len(vocab) < 270:      # unused entries, so the specials start right after the vocabulary as Llama 3's do
        vocab["Ġ#unused%d" % len(vocab)] = len(vocab)
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for t, i in SPECIALS.items()]
    byte_level = {"add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT_REGEX}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", **byte_level}]},
        "post_processor": {"type": "Sequence", "processors": [
            {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
            {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                                                      {"Sequence": {"id": "A", "type_id": 0}}],
             "pair": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                      {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
             "special_tokens": {"<|begin_of_text|>": {"id": "<|begin_of_text|>", "ids": [270], "tokens": ["<|begin_of_text|>"]}}}]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": [[a, b] for a, b in MERGES]},
    }
    (out / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|begin_of_text|>", "clean_up_tokenization_spaces": True, "eos_token": "<|eot_id|>",
        "extra_special_tokens": {}, "model_input_names": ["input_ids", "attention_mask"], "model_max_length": 131072,
        "processor_class": "LlavaProcessor", "tokenizer_class": "PreTrainedTokenizer"}, indent=2), encoding="utf-8")
    (out / "special_tokens_map.json").write_text(json.dumps({"bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>"}), encoding="utf-8")
    (out / "chat_template.json").write_text(json.dumps({"chat_template": CHAT_TEMPLATE}, indent=2), encoding="utf-8")
    (out / "processor_config.json").write_text(json.dumps({
        "image_token": IMAGE_TOKEN, "num_additional_image_tokens": 1, "patch_size": 14,
        "processor_class": "LlavaProcessor", "vision_feature_select_strategy": "default"}, indent=2), encoding="utf-8")
    (out / "preprocessor_config.json").write_text(json.dumps({
        "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
        "image_mean": [0.5, 0.5, 0.5], "image_processor_type": "SiglipImageProcessor", "image_std": [0.5, 0.5, 0.5],
        "processor_class": "LlavaProcessor", "resample": 1, "rescale_factor": 0.00392156862745098,
        "size": {"height": 60, "width": 60}}, indent=2), encoding="utf-8")


def randomize(module, seed):
    """Seeded weights that keep activations around one: matrices 1/sqrt(fan_in), norm scales 1 + noise, biases small."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if "embed_tokens" in name or "position_embedding" in name:
                v = torch.randn(p.shape, generator=g) * (1.0 if "embed_tokens" in name else 0.5)
            elif p.ndim >= 2:
                v = torch.randn(p.shape, generator=g) / math.sqrt(p[0].numel())
            elif "norm" in name and name.endswith("weight"):
                v = 1.0 + 0.2 * torch.randn(p.shape, generator=g)
            else:
                v = 0.1 * torch.randn(p.shape, generator=g)
            p.copy_(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from safetensors.torch import save_file
    from transformers import (AutoProcessor, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration, SiglipVisionConfig)

    write_tokenizer(out)
    vis = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, image_size=60,
                             patch_size=14, num_channels=3, layer_norm_eps=1e-6, hidden_act="gelu_pytorch_tanh")
    txt = LlamaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, hidden_act="silu", max_position_embeddings=512, rms_norm_eps=1e-5,
                      rope_parameters={"rope_type": "llama3", "rope_theta": 500.0, "factor": 8.0, "low_freq_factor": 1.0,
                                       "high_freq_factor": 4.0, "original_max_position_embeddings": 64},
                      tie_word_embeddings=False, bos_token_id=270, eos_token_id=[271, 278, 274], attention_bias=False,
                      mlp_bias=False)
    cfg = LlavaConfig(vision_config=vis, text_config=txt, image_token_index=IMAGE_ID, projector_hidden_act="gelu",
                      vision_feature_select_strategy="full", vision_feature_layer=-2, multimodal_projector_bias=True,
                      image_seq_length=16, tie_word_embeddings=False)
    model = LlavaForConditionalGeneration(cfg)
    randomize(model, SEED)
    model = model.to(torch.bfloat16)
    model.save_pretrained(out, max_shard_size="60KB", safe_serialization=True)
    (out / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 270, "eos_token_id": [271, 278, 274], "do_sample": True, "temperature": 0.6, "top_p": 0.9}), encoding="utf-8")

    # ---- the reference: float32 on the bf16-rounded weights
    # the reference runs on what is on disk, as the engine reads it: transformers' in-memory config (the rope parameters in
    # particular) is not guaranteed to be what it saves
    del model
    model = LlavaForConditionalGeneration.from_pretrained(out, dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(out)
    ref = out / "ref"
    ref.mkdir(exist_ok=True)
    tensors = {}

    def keep(name, value):
        tensors[name] = torch.as_tensor(np.ascontiguousarray(value)).contiguous()

    # a picture of another size and aspect than the tower's, with smooth content
    rng = np.random.RandomState(SEED)
    low = (rng.rand(9, 12, 3) * 255).astype(np.uint8)
    pic = Image.fromarray(low, "RGB").resize((100, 76), Image.BICUBIC)
    pic.save(ref / "picture.png")
    convo = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}]
    text = proc.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
    (ref / "prompt_text.txt").write_bytes(text.encode("utf-8"))
    inputs = proc(text=[text], images=[pic], return_tensors="pt")
    ids = inputs["input_ids"][0]
    assert int((ids == IMAGE_ID).sum()) == 16, "the picture must expand to 16 placeholders"
    keep("pixel_values", inputs["pixel_values"][0].numpy())
    keep("input_ids", ids.numpy().astype(np.int64))

    with torch.no_grad():
        feats = model.model.vision_tower(inputs["pixel_values"], output_hidden_states=True)
        hs = feats.hidden_states
        keep("vis_embeddings", hs[0][0].numpy())
        keep("vis_layer0", hs[1][0].numpy())
        keep("vis_m2", hs[-2][0].numpy())                     # what the model takes: the output of the second-to-last layer
        proj = model.model.multi_modal_projector(hs[-2])
        keep("proj", proj[0].numpy())
        out_full = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                         pixel_values=inputs["pixel_values"], output_hidden_states=True)
        keep("logits", out_full.logits[0].numpy())             # every position
        keep("hidden_last", out_full.hidden_states[-1][0].numpy())
        # greedy continuation, then the same sequence in one teacher-forced pass: the logits a decode with a KV cache must give
        gen = model.generate(**inputs, max_new_tokens=10, min_new_tokens=10, do_sample=False)
        new = gen[0, ids.shape[0]:]
        keep("gen_ids", new.numpy().astype(np.int64))
        full_ids = gen[:, :]
        tf = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), pixel_values=inputs["pixel_values"])
        keep("logits_gen", tf.logits[0, ids.shape[0] - 1:-1].numpy())   # the logits that chose each generated token
        # text only: no picture in the prompt (the first user turn has the template's markers but no 69 expansion)
        convo2 = [{"role": "user", "content": "the snow showed the sneer"}]
        text2 = proc.apply_chat_template(convo2, tokenize=False, add_generation_prompt=True)
        text2 = text2.replace(IMAGE_TOKEN, "")                  # no picture: the engine sees no placeholder
        ids2 = proc.tokenizer(text2, return_tensors="pt")["input_ids"]
        (ref / "prompt_text_only.txt").write_bytes(text2.encode("utf-8"))
        cap = {}
        lyr0 = model.model.language_model.layers[0]
        h1 = lyr0.self_attn.register_forward_hook(lambda mod, a, o: cap.__setitem__("attn", (o[0] if isinstance(o, tuple) else o)[0].numpy().copy()))
        h2 = lyr0.mlp.register_forward_hook(lambda mod, a, o: cap.__setitem__("mlp", o[0].numpy().copy()))
        out2 = model(input_ids=ids2, attention_mask=torch.ones_like(ids2), output_hidden_states=True)
        h1.remove(); h2.remove()
        keep("text_l0_attn", cap["attn"]); keep("text_l0_mlp", cap["mlp"])
        for li, hsl in enumerate(out2.hidden_states[:-1]):      # the embeddings, then each layer's output (the last entry is normed)
            keep(f"text_hs{li}", hsl[0].numpy())
        keep("ids_text", ids2[0].numpy().astype(np.int64))
        keep("logits_text", out2.logits[0].numpy())
        # two pictures in two turns (the oracle's multi-picture stage): the processor expands each marker block to 16 placeholders
        low2 = (np.random.RandomState(SEED + 1).rand(7, 9, 3) * 255).astype(np.uint8)
        pic2 = Image.fromarray(low2, "RGB").resize((64, 80), Image.BICUBIC)
        convo3 = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT},
                  {"role": "assistant", "content": "the snow showed the sneer"}, {"role": "user", "content": "and this one"}]
        text3 = proc.apply_chat_template(convo3, tokenize=False, add_generation_prompt=True)
        in3 = proc(text=[text3], images=[pic, pic2], return_tensors="pt")
        ids3 = in3["input_ids"][0]
        assert int((ids3 == IMAGE_ID).sum()) == 32, "two pictures must make 32 placeholders"
        keep("pixel_values_multi", in3["pixel_values"].numpy())            # [2, 3, H, W]
        keep("input_ids_multi", ids3.numpy().astype(np.int64))
        out3 = model(**in3)
        keep("logits_multi", out3.logits[0].numpy())
        gen3 = model.generate(**in3, max_new_tokens=6, min_new_tokens=6, do_sample=False)
        new3 = gen3[0, ids3.shape[0]:]
        keep("gen_ids_multi", new3.numpy().astype(np.int64))
        tf3 = model(input_ids=gen3, attention_mask=torch.ones_like(gen3), pixel_values=in3["pixel_values"])
        keep("logits_gen_multi", tf3.logits[0, ids3.shape[0] - 1:-1].numpy())
    # tokenizer cases (BOS is added by the post-processor; the engine is handed rendered text that carries its own)
    cases = []
    for s in TOK_CASES:
        cases.append({"text": s, "ids": proc.tokenizer(s, add_special_tokens=False)["input_ids"]})
    meta = {"prompt": PROMPT, "system": SYSTEM, "image_token_id": IMAGE_ID, "n_image_tokens": 16, "tok_cases": cases,
            "n_prompt": int(ids.shape[0]), "n_gen": int(new.shape[0])}
    (ref / "ref.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    save_file(tensors, str(ref / "ref.safetensors"))
    print(f"tiny LLaVA and its reference in {out} ({len(tensors)} tensors, {ids.shape[0]} prompt tokens)")


if __name__ == "__main__":
    main()
