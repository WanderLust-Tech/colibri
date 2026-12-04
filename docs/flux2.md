# FLUX.2 klein (working notes, in progress)

Status: **2026-12-03: text to picture and editing with reference pictures work, on the CPU and on the Vulkan card, through the
router, the installer, `coli run` and the dashboard** (`c/flux2.c`, F0 to F6 below), 4B and 9B, held to diffusers stage by stage.
This file is the spec the port is built and tested against; it is
read from the diffusers 0.43 source (`pipeline_flux2_klein.py`, `transformer_flux2.py`) and the model folders'
`config.json` files, not from memory. Target: `black-forest-labs/FLUX.2-klein-9B` (FLUX Non-Commercial licence,
gated: a Hugging Face token that has accepted the licence). The same code must also run `FLUX.2-klein-4B`
(Apache-2.0, not gated), which is the quick fixture.

| | klein 9B | klein 4B |
|---|---|---|
| transformer | 8 double blocks + 24 single blocks, 32 heads x 128 = 4096 wide, 16.9 GB bf16 | 5 + 20, 24 x 128 = 3072 wide, 7.2 GB |
| text encoder | Qwen3 8B-class (hidden 4096, 36 layers, 12288 FFN), 15.3 GB | Qwen3 4B-class (hidden 2560, 36 layers, 9728 FFN, tied head), 7.5 GB |
| `joint_attention_dim` | 12288 = 3 x 4096 | 7680 = 3 x 2560 |
| VAE | `AutoencoderKLFlux2`, 32 latent channels, 0.16 GB | the same |
| steps / guidance | 4 steps, no guidance (`is_distilled`, `guidance_embeds: false`) | the same |
| other | 4 steps; `Flux2KleinPipeline`; text to picture and 1..n reference pictures | the same |

## The pipeline, as the engine has to do it

1. **Prompt.** One user turn through the Qwen3 chat template with `add_generation_prompt=True`,
   `enable_thinking=False`; tokenised and **padded to exactly 512 tokens** (`padding="max_length"`, truncated at 512).
   The attention mask is passed to the encoder. Run the encoder and keep the hidden states after layers **9, 18 and 27**
   (`hidden_states[9]`, `[18]`, `[27]`, where `[0]` is the embedding output). Stack them and merge into one vector per
   token: `(512, 3 x hidden)`. Layers 28 to 36 and the LM head are never used, so the engine need not load them.
   All 512 positions go to the transformer, padding included (the pipeline passes no text mask).
2. **Latents.** Noise has shape `(128, H/16, W/16)` (32 VAE channels x a 2x2 patch). Size must be a multiple of 16
   (VAE factor 8 x patch 2). Tokens are the `H/16 x W/16` grid flattened row-major, 128 channels each; 1024x1024 is 4096
   image tokens. Position ids are 4-D `(t, h, w, l)`: image `(0, row, col, 0)`; text `(0, 0, 0, i)` for i in 0..511;
   reference picture k (k = 0, 1, ...) uses `t = 10 + 10 k`.
3. **Schedule.** `sigmas = linspace(1, 1/n, n)`, then the empirical `mu` from the image token count (constants in
   `compute_empirical_mu`: a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666; above 4300 tokens it is
   `a2 x len + b2`, else interpolated by step count between the 10-step and 200-step lines), then the exponential time
   shift `sigma' = e^mu / (e^mu + (1/sigma - 1))`, a final 0 appended. Euler: `x += (sigma_next - sigma) x v`.
   The transformer gets `t / 1000` and multiplies by 1000 itself.
4. **Transformer** (`Flux2Transformer2DModel`), no biases anywhere:
   - `temb`: 256-wide sinusoidal embedding of the timestep (flip sin/cos, shift 0), then Linear-SiLU-Linear to the model
     width. No guidance input for klein.
   - Three **shared** modulation projections, computed once and reused by every block: `double_stream_modulation_img` and
     `_txt` (each SiLU then Linear to 6 x width: shift/scale/gate for attention and for the MLP) and
     `single_stream_modulation` (3 x width).
   - `x_embedder` (128 to width) on the image tokens; `context_embedder` (3 x hidden to width) on the text tokens.
   - 4-axis RoPE: axes `[32, 32, 32, 32]`, theta 2000, real cos/sin with each frequency repeated for adjacent pairs
     (`repeat_interleave_real`), one axis per id component; text and image tables concatenated text first.
   - **Double blocks:** LayerNorm (no affine) then `(1 + scale) x norm + shift` per stream; separate q/k/v for image and
     text streams, RMSNorm on q and k per head (eps 1e-6), rotary, **one joint attention over [text, image]**; output
     projections per stream, gated residual; then per stream LayerNorm + modulation, SwiGLU FFN (width x 3, `linear_in` makes
     2 x inner and the activation is `silu(first half) x second half`), gated residual.
   - **Single blocks** over `[text, image]` concatenated: LayerNorm + modulation, ONE fused projection to
     `3 x width (q, k, v) + 2 x 3 x width (SwiGLU)`, q/k RMSNorm, rotary, attention, SwiGLU on the MLP part, concat
     attention output and MLP output, one fused output projection, gated residual.
   - Final: drop the text tokens, `norm_out` (adaptive LayerNorm from `temb`; check the scale/shift order against the
     weights), `proj_out` to 128 channels.
5. **Reference pictures (editing).** Each reference must be at least 64 pixels on both sides and at most 8:1; one larger than
   1024x1024 total area is shrunk to it (Lanczos, the sides truncated: `int(w x sqrt(area / (w x h)))`, never enlarged), then each
   side is cut down to a multiple of 16 around the centre (a crop, not a resize), the alpha channel is dropped and the pixels go
   to [-1, 1]. The VAE encodes it (the posterior's mode, not a sample; the encoder's 64 channels are the mean and the
   log-variance, `quant_conv` applied), the mean is patchified 2x2, **normalised with the VAE's batch-norm statistics**
   (`(x - running_mean) / sqrt(running_var + 1e-4)`), packed like the noise, and its tokens are appended after the image
   tokens in every step; only the first `H/16 x W/16` output tokens are used. Positions use the `t` offsets above. The
   schedule's `mu` counts the picture's own tokens only. With no `height` and `width`, the output takes the size of the
   **first** picture (the pipeline's loop is `height = height or image_height`, so the first one sets it and the rest leave it).
6. **Decode.** Unpack, undo the normalisation (`x x std + mean`), unpatchify (128 channels to 32 channels at twice the
   size), VAE decode in float32.

## What is new against the engines already here

- The text encoder is a plain Qwen3 stack (as in Z-Image, and `qwen3embed`), but the output is three stacked intermediate
  layers and the whole 512 padded sequence; the engine stops at layer 27.
- A 32-channel VAE with batch-norm latent statistics, a 2x2 latent patch, and (for editing) the encoder.
- The transformer blocks above: shared modulation, joint double blocks, fused single blocks, 4-axis RoPE.
- Reference tokens with their own position offsets.

## Using it

```
coli model install flux2-klein-4b        # Apache-2.0, 16 GB
coli model install flux2-klein-9b        # non-commercial, 35 GB; needs a Hugging Face token that has accepted the terms
coli run --model ~/colibri-models/flux2-klein-9b --size 1024x1024 "a red fox in the snow"
```

The 9B's repository is gated: accept its terms on huggingface.co, make a read token, and put it in `HF_TOKEN` or
`~/.cache/huggingface/token` (the installer reads both and sends it to huggingface.co only). A folder made by hand needs a
`colibri-model-id.txt` (`flux2-klein-9b-colibri`, then a display name) if two klein folders are installed, because both are one pipeline
class and would otherwise get the family's one id; the installer writes it.

Through the router, a klein model is `flux2-klein-9b-colibri` or `flux2-klein-4b-colibri` on `POST /v1/images/generations`
(`size`, `steps`, `seed`; the default is 1024x1024 in 4 steps), and the dashboard lists it with the other picture models. The
distilled klein is run without guidance: more than 4 steps is slower and no better, and there is no negative prompt. Sizes are
multiples of 16 from 256 to 2048. The router runs it on the card when `--gpu auto` finds room (about 14 GB for the 9B, 6 GB for the 4B,
plus a picture's buffers) and on the CPU otherwise.

Editing is `POST /v1/images/edits` on a klein model, the same request as Qwen-Image's (`image` as one or more files in a
multipart request or as data URLs in JSON, up to 4; `prompt`, `seed`, `steps`, optional `size`, optional `ref_resolution`), and the
dashboard's attach button appears when a klein model is selected. See [Editing](#editing-f6) below for the rules; the short
version is that the output takes the first picture's size unless you give one, and that a reference costs time (every reference
token is attended to by every other token in every step).

Settings, all environment variables of the engine: `COLI_IMG_BITS=8|16|32` (weight storage, default int8 rows),
`COLI_IMG_TE=resident|stage` (keep the text encoder loaded: the serve default), `FLUX2_ATTN=f32|coop` (the attention is flash attention on the matrix units by default; `coop` the older two-pass kernel, `f32` the f32 one),
`FLUX2_VAE_CPU=1` (encode and decode on the CPU), `FLUX2_PROF=1`, `COLI_VK_CHAIN=0` (no chain: the matrices go to the card one by one).

## Order of work

1. **F0 fixtures.** `tools/make_flux2_tiny.py`: a random tiny pipeline in the checkpoint's layout and a float32
   reference of every stage from diffusers (prompt embeddings, one transformer call, the schedule, the decode).
2. **F1 text encoder** (layers 0..27, three taps) against the reference.
3. **F2 transformer** on the CPU against the reference, then the loop and schedule.
4. **F3 VAE decoder** (32 channels, batch-norm) and the first full picture on the tiny fixture, then on the real 4B and 9B.
5. **F4 the card** (the Vulkan chain, as for Z-Image and Qwen-Image), measured on the 5090.
6. **F5 the surfaces:** `coli run`, the gateway (`/v1/images/generations`), the router, the model installer and its
   catalog entry (the 9B needs the token), the dashboard, the VS Code extension's model list.
7. **F6 reference pictures (done 2026-12-03):** the VAE encoder, the reference tokens, `/v1/images/edits`, the dashboard attach
   button. See [Editing](#editing-f6).

Checks at every stage: the engine's tensors against diffusers on the tiny fixture within a stated tolerance, mutations of
the engine caught by the tests, and the real checkpoints held to the pipeline the way the Z-Image and Qwen-Image ports were.

## Download

`FLUX.2-klein-9B` is in `~/colibri-models/flux2-klein-9b` (the folder layout of the repo: `transformer/`, `text_encoder/`,
`tokenizer/`, `vae/`, `scheduler/`; the repo's single-file copy of the transformer at the root is not needed). About 35 GB (the 4B: 16 GB).

## Measured so far (2026-12-03, CPU only, int8 weights, 24-core i9, 512x512, 4 steps)

| | klein 4B | klein 9B |
|---|---|---|
| text encoder (27 layers, 512 tokens) | 6.9 s | 12.4 s |
| 4 denoising steps | 38.6 s | 83.3 s |
| VAE decode | 2.9 s | 2.9 s |
| resident (encoder / transformer) | 2.7 / 3.7 GB | 5.2 / 8.8 GB |

On the real 4B against a float32 diffusers reference (bf16 weights as stored, f32 activations): text encoder 9e-7,
every transformer tap 2e-7 to 2e-6, the four loop steps 1e-7 to 4e-6, the VAE decode 6e-7. On the tiny fixture the same
checks run in CI-sized time with 40 mutations of the engine all caught except the layer-norm eps (below what the toy
activations can show). The 9B text encoder was compared with a bfloat16 torch run only (a float32 copy needs 32 GB of
RAM): 4e-3 on the real rows, 4e-2 on the padding rows, which is the bf16 reference's own noise (the 4B shows 9e-7 on
both against float32).

## On the card (2026-12-03, RTX 5090, COLI_VULKAN=1, int8 weights, 1024x1024, 4 steps, warm)

The whole transformer step is one chain on the device (`flux2_chain.h`; the text encoder's matrices go to the card one by
one, and the VAE decoder runs on it too (`flux2_vae_vk.h`, with a new GroupNorm op, `shaders/chain_gn.comp`). Build the
engine with `make flux2 VK=1`; run with `COLI_VULKAN=1`. The text encoder can stay loaded between pictures
(`COLI_IMG_TE=resident`, or `--repeat N`, which keeps it).

| | klein 4B | klein 9B |
|---|---|---|
| prompt through the encoder | 1.3 s | 1.4 s |
| 4 denoising steps | 13.6 s | 24 s |
| with `FLUX2_ATTN=coop` (before the slicing fix, below) | 9.6 s | 18.4 s |
| VAE decode | 2.1 s | 2.1 s |
| first picture of a process (loads everything) | about 30 s | about 56 s |
| on the CPU for comparison (512x512) | 49 s | 99 s |

The table above was measured with the attention in slices of 64 rows (the Windows default of `COLI_VK_ATTN_SLICE`, 2^30, written for a
150K-token chat on Qwen3.6): a 1024x1024 step's attention was 72 submissions a block of 24 workgroups each on a card of 170
multiprocessors, so the f32 kernel (116 ms a block) and the two-pass matrix kernel (75 ms) ran at a seventh of their speed. A discrete
GPU now takes the step's attention whole (`vkc_attn_full_slice`: 2^36 positions x rows x heads x head width, 0.3 s of the f32 kernel on a
card that does one TFLOP/s; an integrated GPU, or an explicit `COLI_VK_ATTN_SLICE`, keeps its budget), and the default kernel is flash
attention, `chain_attn_fa.comp`: one pass over the keys, a subgroup owning 16 query rows for the whole walk, Q in registers, K and V staged
as f16 (converted once a call by `chain_attn_cvt.comp`), the running maximum moved only when a row passes it by more than 2^8 (the
accumulators are not addressable per row, so a rescale goes through shared memory and is rare). At 4608 tokens, 24 heads of 128, in isolation
(`COLI_VK_CHAIN_BENCH=attn tests/test_vk_chain`): f32 kernel 16.4 ms (16 TFLOP/s), two-pass matrix kernel 6.4 ms (41), flash 2.1 ms (122),
a 9B-shaped 32 heads 3.0 ms (115). Its f16 operands give the f32 kernel's result to about 2e-4 relative (the picture 59 to 66 dB from the f32
one on Z-Image and Qwen-Image, see [zimage.md](zimage.md) and [qwen-image.md](qwen-image.md)). **Not re-measured on the real klein
models** (both were uninstalled, so only the tiny fixture, head width 32, ran the new path: the oracle agrees with diffusers to the same
numbers as with the f32 kernel, 17 serve tests pass on the card). `COLI_VK_CHAIN_PROF=1` prints where the device time goes.

On the real 4B (float32 diffusers reference, bf16 weights as stored): the four loop steps agree to 7.5e-6 and the VAE
decode to 6e-7 with the chain and the device VAE; the tiny fixture agrees to the CPU's rounding. The VAE decode of 1024x1024
went from 11.9 s to 2.4 s. 23 mutations of the device code and its glue were run against the oracle on the card (a wrong
modulation offset, a swapped gate and up half, a missing bias, a wrong GroupNorm group, ...); 22 are caught, and the one it
cannot see is an epsilon of 1e-6 left out of a normalisation.

## Editing (F6)

Built 2026-12-03 and held to diffusers the way the rest of the port is. A request with pictures (`GEN` with `images` on the
engine's line protocol, `POST /v1/images/edits` on the gateway) goes: prompt through the text encoder as always, every picture
through `ref_prepare` (the pipeline's resize, crop and normalisation) and the VAE encoder into reference tokens with their
position ids, then the same loop as text to picture with the reference tokens riding along in every step.

**What a request may say.** Up to 4 pictures (the gateway shrinks one over 2048 pixels a side or 4 MP before the engine sees it,
which the pipeline would not do: send what you want worked on). Each picture is at least 64 pixels a side and at most 8:1, as the
pipeline checks. `ref_resolution` (256 to 1024, default 768) is the most pixels a reference is worked at, as the side of a square:
a larger picture is shrunk to that area, a smaller one is never enlarged, and each side is then cut down to a multiple of 16
around the centre. At 1024 this is exactly the pipeline's own rule (its constant is 1024 x 1024); 768 is the default because of the
cost below. With no `size`, the output has the first picture's size after that cut, as the pipeline does (Qwen-Image's engine takes
the last picture's; this one follows its own pipeline). A `size` of your own may differ from the pictures'. The picture's tokens and
the references' together are limited to 16384, which four references at 1024 would pass: the engine says so before it starts.
Alpha is dropped, as PIL's `convert("RGB")` does. There is no mask and no inpainting: the references are context, not canvas.

**What it costs.** Each reference adds `(side / 16)^2` tokens to every step (a 768 x 768 picture is 2304, a 1024 x 1024 one 4096),
and the attention, 80 to 90% of the device time, grows with the square of the whole sequence (text 512 + the picture's own +
the references'). On the RTX 5090, the 4B, 4 steps, `FLUX2_ATTN=coop` and the 64-row slices of the note above, the card shared with other work while these were taken
(so a clean card is faster):

| output / reference | tokens in a step | the picture |
|---|---|---|
| 512 x 512, one reference at 512 | 512 + 1024 + 1024 | about 8 s |
| 768 x 768, one reference at 768 | 512 + 2304 + 2304 | about 16 s |
| 1024 x 1024, one reference at 1024 | 512 + 4096 + 4096 | about 80 s (16 s a step, the attention 15.6 of the 16.9 s) |

The f32 attention kernel (the default) takes about twice that at 1024. Text to picture at 1024 x 1024 is 4608 tokens and 2 to 3 s a
step, so the step time rises faster than the token count: the attention kernel is the thing to improve (a flash-attention shader
for this shape is the note above), and the cost of editing at full size comes from it. Encoding a 1024 x 1024 reference takes about 4 s
on the card (about 10 s on the CPU: the mid block's attention over 16384 pixels runs on the CPU either way).

**On the card.** The encoder is the decoder's blocks walked the other way and runs through the same device ops (`flux2_vae_vk.h`,
`fve_encode`): `conv_in`, four down blocks of two residual blocks, a stride-2 convolution after the first three, the mid block
(its attention on the CPU, as the decoder's), GroupNorm, `conv_out` and `quant_conv`. The stride-2 convolution needed its own tap
shader, `shaders/chain_vae_s2.comp` (the diffusers encoder pads one zero row and column at the bottom and right and convolves with
stride 2 and no padding): a new file beside `chain_vae.comp`, which is untouched, with `vkc_vae_s2` in `vk_chain.c`. `fc_step`
already took reference rows (`Nl` rows through the blocks, `Ni` predicted), so the chain needed only its buffers keyed on both.

**Held to diffusers (`tools/flux2_ref.py --refs=2`, `--ref` oracle, tiny fixture, CI).** The reference dump now carries: two reference
pictures of different aspect and their encodings (`ref_tokens`, `ref_ids`), the editing loop from the same noise after every step
(`edit_latent_stepK`), its decoder input and decoded picture, and four pictures of other sizes with what the pipeline's
preprocessing makes of them (`prep_src` / `prep_out`: 130x75, 1300x1100 that must be shrunk, 97x211 and 64x512, with an alpha
channel that varies). The engine's checks, in float32-equivalent mode: the encoder's tokens 6e-7, the position ids identical, the
editing loop's steps 4e-8 to 3e-6 from the reference's tokens and from the engine's own, the engine's real sampler
(`flux2_sample`, what a request runs) 3e-6, the edited decode 1e-6, and the preparation **exactly equal** to the pipeline's output (0
error on all four, the resize included: `qwenimage_resize.h`, ported from Pillow). The same on the card, with the encoder on the
device (rel 5e-7). 26 mutations of the editing code (a wrong `t` offset, rows and columns swapped, the second picture overwriting
the first, no batch-norm, the log-variance half, symmetric padding on the downsample, a skipped residual block, a crop from the
corner, a rounded instead of truncated shrink, the schedule counting the references, ...) are all caught by the oracle. The serve
tests (`tests/test_flux2_engine_serve.py`) cover the frames, determinism, the size rule, `ref_resolution`, the refusals (short or
malformed data, too small, too thin, too many tokens, too many pictures) and that a refused request leaves the engine ready.

**Not done.** No flash-attention kernel (the cost above), no key/value cache for the references (they are the same every step, but
the blocks are bidirectional, so a cache would be an approximation: the pipeline does not do it), no mask or inpainting, and the
real 9B's editing is held to the 4B's checks and to looking at the pictures, not to a float32 reference (a float32 9B is 32 GB).
