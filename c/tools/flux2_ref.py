#!/usr/bin/env python3
"""A reference run of FLUX.2 klein through diffusers on the CPU, saving what the C engine (flux2.c) must reproduce.

    python tools/flux2_ref.py MODEL_DIR OUT_DIR [SIZE|WxH] [STEPS] [PROMPT] [--refs=N] [--bf16-loop] [--no-fp32-dit] [--text-only] [--te-bf16]

Needs torch (CPU is enough), diffusers >= 0.43 with Flux2KleinPipeline, transformers, safetensors, numpy and Pillow,
and the checkpoint (black-forest-labs/FLUX.2-klein-9B or -4B, or the tiny one from tools/make_flux2_tiny.py).
It writes OUT_DIR/ref.safetensors and OUT_DIR/image.png (what the pipeline made).

Stages, each saved on its own so the engine's check can start every stage from the reference input:
  1. the prompt through the chat template and the Qwen3 encoder in float32: the ids (all 512 padded positions), the
     attention mask, and the stacked hidden states after layers 9, 18 and 27, (512, 3 x hidden)
  2. the denoising loop from fixed noise (float32, or bfloat16 with --bf16-loop): the packed latent after every step,
     the sigmas and timesteps and the mu the pipeline computed
  3. one transformer evaluation in float32 at step 0, with taps: the timestep embedding, the three shared modulations,
     the embedded image and text rows, every double block's two streams, the first and last single block, the output
  4. the VAE decode of the final latent in float32
  5. with --refs=N: N small reference pictures (pixels as the pipeline preprocesses them), their VAE encodings (the
     packed, batch-norm-normalised tokens and their position ids), and the editing loop from the same noise: the packed
     latent after every step (edit_latent_stepK), the decoder input and the decoded picture (edit_*)
"""
import gc
import os
import sys
import time

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
FLAGS = [a for a in sys.argv[1:] if a.startswith("--")]
if len(args) < 2:
    sys.exit(__doc__)
MODEL, OUT = args[0], args[1]
SIZE_TEXT = args[2] if len(args) > 2 else "256"
WIDTH, HEIGHT = (int(v) for v in (SIZE_TEXT.split("x") if "x" in SIZE_TEXT else (SIZE_TEXT, SIZE_TEXT)))
STEPS = int(args[3]) if len(args) > 3 else 4
PROMPT = args[4] if len(args) > 4 else "A small red lighthouse on a rocky cliff at dusk, calm sea, soft orange sky, photograph"
NREFS = next((int(f.split("=")[1]) for f in FLAGS if f.startswith("--refs=")), 0)
BF16_LOOP = "--bf16-loop" in FLAGS
SKIP_FP32 = "--no-fp32-dit" in FLAGS
TE_BF16 = "--te-bf16" in FLAGS       # load the text encoder in bfloat16 (the 9B in float32 needs 32 GB of RAM)
TEXT_ONLY = "--text-only" in FLAGS   # stop after stage 1 (the transformer and the VAE need not exist yet)
SEED = 42
os.makedirs(OUT, exist_ok=True)

import torch
from PIL import Image
from safetensors.numpy import save_file

torch.set_num_threads(os.cpu_count() or 8)
t0 = time.time()
tensors = {}


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def keep(name, array):
    a = np.ascontiguousarray(array.astype(np.float32) if array.dtype == np.float64 else array)
    tensors[name] = a


# ---- 1. the text encoder, float32 ----
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
from transformers import AutoTokenizer, Qwen3ForCausalLM

tok = AutoTokenizer.from_pretrained(os.path.join(MODEL, "tokenizer"))
text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
with open(os.path.join(OUT, "prompt_text.txt"), "w", encoding="utf-8", newline="") as f:
    f.write(text)
enc = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
keep("ids", enc.input_ids[0].numpy().astype(np.int64))
keep("mask", enc.attention_mask[0].numpy().astype(np.int64))
log(f"prompt: {int(enc.attention_mask.sum())} real tokens of {enc.input_ids.shape[1]}, padding side {tok.padding_side}")
te = Qwen3ForCausalLM.from_pretrained(os.path.join(MODEL, "text_encoder"), dtype=torch.bfloat16 if TE_BF16 else torch.float32)
te.eval()
with torch.no_grad():
    embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(te, tok, PROMPT, dtype=torch.float32, device=torch.device("cpu"))
keep("embeds", embeds[0].numpy())
log(f"embeds {tuple(embeds.shape)}")
del te
gc.collect()
if TEXT_ONLY:
    save_file(tensors, os.path.join(OUT, "ref.safetensors"))
    log(f"saved {OUT}/ref.safetensors (the prompt stage only)")
    sys.exit(0)

# ---- 2. the denoising loop ----
loop_dtype = torch.bfloat16 if BF16_LOOP else torch.float32
vae32 = AutoencoderKLFlux2.from_pretrained(os.path.join(MODEL, "vae"), torch_dtype=torch.float32)
pipe = Flux2KleinPipeline.from_pretrained(MODEL, text_encoder=None, tokenizer=None, vae=vae32, torch_dtype=loop_dtype)
cin = pipe.transformer.config.in_channels
lat_shape = (1, cin, HEIGHT // 16, WIDTH // 16)
init = torch.randn(lat_shape, generator=torch.Generator().manual_seed(SEED), dtype=torch.float32)
keep("init_latent", init.numpy())

images = None
if NREFS:
    rng = np.random.RandomState(SEED)
    images = []
    for k in range(NREFS):
        w, h = (HEIGHT, WIDTH) if k else (WIDTH, HEIGHT)   # the second reference has another aspect
        w, h = max(64, w // 16 * 16), max(64, h // 16 * 16)   # the pipeline refuses pictures under 64 px
        base = rng.rand(h // 8, w // 8, 3)
        img = Image.fromarray((np.kron(base, np.ones((8, 8, 1))) * 255).astype(np.uint8)).convert("RGB")
        img.save(os.path.join(OUT, f"ref_picture{k}.png"))
        images.append(img)
    log(f"{NREFS} reference pictures")

steps = {}


def on_step(p, i, t, kw):
    steps[i] = kw["latents"].detach().clone().float().numpy()
    log(f"step {i} t={float(t):.2f}")
    return kw


lat = pipe(prompt=None, prompt_embeds=embeds.to(loop_dtype), image=None, height=HEIGHT, width=WIDTH,
           num_inference_steps=STEPS, guidance_scale=1.0, latents=init.to(loop_dtype), output_type="latent",
           callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"]).images
final = lat.float().numpy()
keep("decoder_in", final)   # what the VAE decodes (unpacked, de-normalised, unpatchified)
for i, a in steps.items():
    keep(f"latent_step{i}", a)
keep("sigmas", pipe.scheduler.sigmas.float().numpy())
keep("timesteps", pipe.scheduler.timesteps.float().numpy())
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

keep("mu", np.array([compute_empirical_mu(image_seq_len=(HEIGHT // 16) * (WIDTH // 16), num_steps=STEPS)], np.float32))
log("loop done")

# ---- 3. one float32 evaluation of the transformer at step 0, with taps ----
if not NREFS:
    del pipe   # the real transformer is big: only one copy at a time (the editing run below still needs the pipeline)
    gc.collect()
if not SKIP_FP32:
    tr = Flux2Transformer2DModel.from_pretrained(os.path.join(MODEL, "transformer"), torch_dtype=torch.float32)
    tr.eval()
    taps = {}

    def tap(name, pick=None):
        def hook(mod, inp, out):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for j, o in enumerate(outs):
                if pick is not None and j not in pick:
                    continue
                taps[f"{name}{'' if len(outs) == 1 else '_' + str(j)}"] = o.detach().float()[0].numpy().copy()
        return hook

    tr.time_guidance_embed.register_forward_hook(tap("dit_temb"))
    tr.double_stream_modulation_img.register_forward_hook(tap("dit_mod_img"))
    tr.double_stream_modulation_txt.register_forward_hook(tap("dit_mod_txt"))
    tr.single_stream_modulation.register_forward_hook(tap("dit_mod_single"))
    tr.x_embedder.register_forward_hook(tap("dit_x_embed"))
    tr.context_embedder.register_forward_hook(tap("dit_ctx_embed"))
    for i, blk in enumerate(tr.transformer_blocks):   # (encoder_hidden_states, hidden_states)
        blk.register_forward_hook(tap(f"dit_double{i}"))
    n_single = len(tr.single_transformer_blocks)
    for i in sorted({0, n_single - 1}):
        tr.single_transformer_blocks[i].register_forward_hook(tap(f"dit_single{i}"))
    tr.norm_out.register_forward_hook(tap("dit_norm_out"))

    ids_t = Flux2KleinPipeline._prepare_text_ids(embeds)
    lat_ids = Flux2KleinPipeline._prepare_latent_ids(init)
    packed = Flux2KleinPipeline._pack_latents(init)
    keep("text_ids", ids_t[0].numpy().astype(np.int64))
    keep("img_ids", lat_ids[0].numpy().astype(np.int64))
    ts0 = float(tensors["timesteps"][0])
    with torch.no_grad():
        o = tr(hidden_states=packed, timestep=torch.tensor([ts0 / 1000.0]), guidance=None, encoder_hidden_states=embeds,
               txt_ids=ids_t, img_ids=lat_ids, return_dict=False)[0]
    keep("dit_pred0", o[0].float().numpy())
    for k, v in taps.items():
        keep(k, v)
    del tr
    gc.collect()
    log("float32 transformer evaluation done")

# ---- 4. the VAE, float32 ----
# the pipeline's "latent" output is already unpacked, de-normalised and unpatchified: the decoder's input
z = torch.from_numpy(final)
with torch.no_grad():
    img = vae32.decode(z, return_dict=False)[0]
keep("decoded", img.float().numpy())
arr = ((img[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
Image.fromarray(arr).save(os.path.join(OUT, "image.png"))

# ---- 5. the reference pictures' encodings ----
if NREFS:
    cond = []
    for img_ in images:
        w, h = img_.size
        m = 16
        w, h = w // m * m, h // m * m
        cond.append(pipe.image_processor.preprocess(img_, height=h, width=w, resize_mode="crop"))
    with torch.no_grad():
        ref_tokens, ref_ids = pipe.prepare_image_latents(images=cond, batch_size=1, generator=None,
                                                           device=torch.device("cpu"), dtype=torch.float32)
    steps.clear()
    edit = pipe(prompt=None, prompt_embeds=embeds.to(loop_dtype), image=images, height=HEIGHT, width=WIDTH,
                num_inference_steps=STEPS, guidance_scale=1.0, latents=init.to(loop_dtype), output_type="latent",
                callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"]).images
    for i, a in steps.items():
        keep(f"edit_latent_step{i}", a)
    keep("edit_decoder_in", edit.float().numpy())
    with torch.no_grad():
        keep("edit_decoded", vae32.decode(edit.float(), return_dict=False)[0].float().numpy())
    keep("ref_tokens", ref_tokens[0].float().numpy())
    keep("ref_ids", ref_ids[0].numpy().astype(np.int64))
    for k, c in enumerate(cond):
        keep(f"ref_pixels{k}", c.float().numpy())
    log("reference encodings done")

    # ---- 6. a picture of any size into the encoder's input: what Flux2KleinPipeline.__call__ does to each `image` (shrink to
    # the 1024 x 1024 area when larger, sides cut to multiples of 16 around the centre, [-1, 1]); the engine's ref_prepare
    # must match it. The pictures are smooth with an alpha channel that varies, so the premultiplied resize is exercised.
    prng = np.random.RandomState(SEED + 1)
    for j, (pw, ph, alpha) in enumerate([(130, 75, False), (1300, 1100, True), (97, 211, True), (64, 512, False)]):
        low = (prng.rand(ph // 20 + 2, pw // 20 + 2, 4) * 255).astype(np.uint8)
        src = np.asarray(Image.fromarray(low, "RGBA").resize((pw, ph), Image.BICUBIC)).copy()
        src[..., 3] = (128 + np.linspace(0, 127, pw)[None, :].repeat(ph, 0)).astype(np.uint8) if alpha else 255
        im = Image.fromarray(src, "RGBA")
        iw, ih = im.size
        if iw * ih > 1024 * 1024:
            im = pipe.image_processor._resize_to_target_area(im, 1024 * 1024)
            iw, ih = im.size
        iw, ih = iw // 16 * 16, ih // 16 * 16
        out = pipe.image_processor.preprocess(im, height=ih, width=iw, resize_mode="crop")
        keep(f"prep_src{j}", src.astype(np.float32))
        keep(f"prep_out{j}", out.float().numpy())
    log("picture preparation done")

save_file(tensors, os.path.join(OUT, "ref.safetensors"))
log(f"saved {OUT}/ref.safetensors ({len(tensors)} tensors) and image.png")
