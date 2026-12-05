# Qwen-Image-2.1 on colibri

`c/qwenimage` turns a text prompt into a picture, or a picture and an
instruction into an edited one, with
[`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1), read
straight from the official diffusers checkpoint. There is no conversion step:
the engine quantizes the text encoder and the diffusion transformer to int8
while it loads them.

The same front ends as the text models reach it:

- `coli chat` is an image session: type a description, watch the progress,
  and the picture is drawn **inside the terminal**, then saved as a PNG.
- `coli run "prompt"` makes one image and writes it to a file.
- `coli serve` (and `coli web`) expose `POST /v1/images/generations`, the
  OpenAI images API, and `POST /v1/images/edits` to change a picture you give it.

<p align="center">
  <img src="media/qwen-image-web.png" width="820" alt="the web UI: the prompt, and the image colibri generated for it, with size, steps, seed and time">
</p>
<p align="center">
  <img src="media/qwen-image-tui.png" width="820" alt="coli chat: the same prompt and seed, the image drawn inside the terminal at full resolution (sixel), then saved as a PNG">
</p>

Both pictures come from the real checkpoint on an 8-core CPU server, same
prompt and seed: the web UI above, `coli chat` attached to the same server
below, as a sixel terminal shows it (the screenshot is xterm.js, the terminal
of VS Code, fed the session's own bytes; Windows Terminal 1.22 and later, foot,
WezTerm and kitty show the same picture). Terminals without graphics get half
blocks, two pixels per character.

## Download

The checkpoint is about 33 GB: a text encoder (Qwen3-VL, 17.5 GB bf16), the
diffusion transformer (14.2 GB bf16), the VAE (1.4 GB f32), the tokenizer and
the scheduler, each in its own folder.

```sh
hf download Qwen/Qwen-Image-2.1 --local-dir ~/Models/Qwen-Image-2.1
make -C c qwenimage
```

Keep the layout as downloaded: coli recognises the model from
`model_index.json` at the root of the folder, and there is no `config.json`
there to add. `coli info --model ~/Models/Qwen-Image-2.1` lists the parts it
found and their size on disk.

## RAM

The text encoder's language model and the transformer are held as int8 with
one scale per row; the text encoder's output head is never loaded, and its
vision tower only while a picture is being edited ([Editing
pictures](#editing-pictures)). On the real checkpoint `coli plan` reports (measured from the
safetensors headers):

| part | on disk | in RAM |
|---|---|---|
| text encoder | 17.5 GB bf16 | 7.6 GB int8 |
| diffusion transformer | 14.2 GB bf16 | 7.1 GB int8 |
| VAE | 1.4 GB f32 | 1.4 GB f32 |
| **all resident** | | **16.0 GB** |
| **text encoder on demand** | | **8.5 GB peak** |

With the text encoder on demand it is loaded for each prompt and freed before
denoising starts, so the peak is the larger of the two phases, at the cost of
reading it again for every prompt. Working buffers (the activations, the
VAE's full-resolution feature maps) come on top of both numbers. Measured on
the real checkpoint: `coli run` at 768x512 peaks at **9.0 GB** (the text
encoder is freed before denoising), and a `coli serve` that keeps everything
loaded holds **14.0 GB** once it is ready. The VAE's own working set at
1024x1024 is 1.9 GB on top of its weights.

```sh
coli plan --model ~/Models/Qwen-Image-2.1          # both schedules against your free RAM
coli plan --model ~/Models/Qwen-Image-2.1 --json   # the same as JSON
```

## Chat: images in the terminal

```sh
coli chat --model ~/Models/Qwen-Image-2.1
```

<p align="center">
  <img src="media/qwen-image-tui-preview.png" width="720" alt="coli chat while the image is forming: the live preview, smoothly enlarged, redrawn in place at denoising step 5 of 8">
</p>

Every line you type is a prompt. While the engine works, a status line shows
the stage (encoding the prompt, denoising step k of N, decoding) and the
elapsed time; when the engine sends previews, a small version of the picture
is redrawn in place above it. Then the final image is drawn in the terminal
and saved. Ctrl-C stops the current image (the engine finishes the step it is
on and reports it cancelled); a second Ctrl-C leaves.

Commands (TAB completes them, and the sizes after `/size`):

| command | effect |
|---|---|
| `/size WxH` | image size; `/size` alone lists the presets |
| `/steps N` | denoising steps: more is slower and usually cleaner |
| `/seed N` | fixed seed: the same prompt then gives the same image |
| `/seed random` | a new seed for every image (the default) |
| `/render MODE` | how images are drawn: `kitty`, `iterm`, `sixel`, `blocks`, `none` |
| `/save [PATH]` | a copy of the last image where you want it: a folder (the name is kept) or a file name (`.png` is added); never overwrites. Alone, it says where the image already is |
| `/help`, `/quit` | the list, and leave (`:q` works too) |

The first size, steps and seed can also be given as flags:
`coli chat --model ... --size 1024x576 --steps 12 --seed 42`.

If a `coli serve` with this model is already running on `127.0.0.1:8000`,
`coli chat` attaches to it instead of loading a second engine (the model stays
loaded after you quit). `--attach URL` picks another server, `--no-attach`
forces a private engine.

## One image from the command line

```sh
coli run --model ~/Models/Qwen-Image-2.1 --size 1024x576 --seed 42 \
  --out lighthouse.png "a lighthouse on a cliff at dusk, oil painting"
```

Without `--out` the PNG goes to the images folder. When the output is a
terminal the picture is drawn there too; when it is piped, `coli run` prints
only the path on stdout.

## Editing pictures

Qwen-Image-2.1 also edits: give it one or more pictures and an instruction, and
it draws the picture with that change. It works from your pictures as
references (the text encoder looks at them, and so does the transformer), not
by adding noise to them, so what you did not ask to change is kept. On the real
checkpoint, "make the sky a vivid purple and orange sunset" on a drawing of a
house on a hill gave back the same house, hill and sun under a new sky.

```sh
coli run --model ~/Models/Qwen-Image-2.1 --image house.png --steps 8 \
  --out sunset.png "make the sky a vivid purple and orange sunset"
```

- `--image` takes a path and repeats (up to 4 pictures). The prompt is an
  instruction about the pictures; a second picture can be a style or a subject
  to bring in ("put the cat from the second picture on the sofa").
- Unless you give `--size`, the picture comes out at the **last** picture's
  shape, at about `ref_resolution`² pixels (the pipeline's own rule).
- `--ref-resolution N` is the side, in pixels, the pictures are worked at:
  384 to 1024, default 768. The pipeline uses 1024; the default is lower
  because every reference pixel block is memory and time (below).
- In `coli chat`, `/image PATH` attaches a picture (so does dropping a file on
  the prompt), `/image` lists them, `/image clear` goes back to drawing from
  scratch, and `/size auto` returns the size to "follow the last picture".
  Attached pictures stay attached, so a result can be refined step by step.
- In the web UI, a model that edits shows an attach button next to the size;
  the pictures appear as thumbnails, the size reads "Auto (follows the
  picture)", and a result says it was edited from N pictures. "New seed" runs
  the same edit again.
- Over HTTP it is `POST /v1/images/edits` ([below](#post-v1imagesedits)).

**What it costs.** Measured on a 24-core i9 with the text encoder staged out
(`COLI_IMG_TE=stage`): a 1024x768 photo at `--ref-resolution 512` became
576x448, and the whole 8-step edit took 91 s (encode 15 s, denoise 71 s at
8.8 s a step, decode 4 s). The picture goes through the text encoder's vision
tower (1.1 GB in bf16, loaded only while an edit encodes), the VAE's encoder
and the transformer once; after that every step attends to it. Each reference
token keeps a key and a value in each of the 32 blocks, **1 MiB a token**: a
768-pixel reference is 2304 tokens (2.3 GiB), a 1024-pixel one 4096 (4 GiB),
and the engine refuses requests whose pictures add up to more than 7168. That
memory is freed when the edit ends.

**What it does not do.** There is no mask: this model edits by instruction,
not by inpainting a region. Pictures are only read from the request itself,
never fetched from a URL or a path. Seeds are the engine's own, so an edit is
not reproducible against the Python pipeline from its seed (it is
reproducible here, and the engine's results are held to the pipeline's to
within rounding when both start from the same noise: `tools/make_qwenimage_edit_e2e_ref.py`).
A picture is resized as the pipeline does it (Lanczos, to a multiple of 32);
one that rounds to nothing, such as 4000x1, is refused.

## Sizes, steps, seed

- **Size**: both sides a multiple of 32, from 256 to 2048. The engine groups
  image tokens 2x2, which is why 32 and not 16: 16:9 is 1024x576 or 512x288,
  never 768x432. The default is 768x512. The presets, the same ones the web UI
  offers, by ratio and smallest first: 1:1 512, 768, 1024 and 1536 squared;
  3:2 768x512, 1152x768, 1536x1024; 2:3 the same turned; 4:3 768x576,
  1024x768; 3:4 the same turned; 16:9 1024x576, 1536x864; 9:16 the same turned.
  A bigger picture costs more than its pixel count in time, so go up by one
  step before the largest.
- **Steps**: default 8, from 2 to 200. Eight is a good draft for photographs;
  16 gives visibly better anatomy and colour and is what text inside the
  picture needs to come out legible (compared on the reference pipeline at
  8, 16 and 30 steps; 30 adds little over 16). Time grows with the steps.
- **Seed**: an integer from 0 to 4294967295. When you do not choose one, a
  random seed is drawn and printed with the image, so any picture can be made
  again. Seeds are the engine's own: the same seed does not give the same image
  as the Python diffusers pipeline.

## Where the images go

Every image is saved as a PNG (RGBA) in `~/colibri-images`, named after the
time, the prompt and the seed:

```
~/colibri-images/20260927-153012-a-lighthouse-on-a-cliff-at-dusk-s42.png
```

`COLI_IMAGE_DIR=/some/folder` puts them elsewhere. Nothing is overwritten: a
second image with the same name gets `-2`, `-3`, ... The path is printed under
every image, and `/save PATH` in `coli chat` keeps a copy of the last one where
you choose (a Windows path such as `C:\Users\me\Desktop` works from WSL).

The server does the same for the web UI and every API client: `coli serve` and `coli web` write each finished
picture to that folder before they send it (the server's log says `[image] saved <path>`), so a render of an
hour cannot be lost to a browser tab that was put to sleep, or closed, while it ran. A failed save is logged and
the picture is still sent. `COLI_IMAGE_SAVE=0` turns this off.

The PNG also says how it was made. The server writes one `iTXt` text chunk named `colibri` before the pixels (the saved
file and the copy it sends are the same bytes): a JSON record with the prompt, size, steps, seed and model, plus `edit`
(how many pictures an edit started from, never the pictures) and `ref_resolution` for an edit. Any viewer ignores it; the
dashboard's "Open the settings of a saved picture or song" button reads it and puts the model, prompt, size, steps and seed
back, so a picture from last week can be made again or varied. `COLI_MEDIA_META=0` leaves the files plain, which is the
thing to do before sharing pictures whose prompts you would rather keep.

## Terminal support

coli picks the best way to draw that your terminal supports, and falls back to
Unicode half blocks, which work in any terminal with colour.

| terminal | how the image is drawn |
|---|---|
| kitty, Ghostty | kitty graphics protocol (full resolution, transparency) |
| iTerm2, WezTerm | iTerm2 inline images (full resolution) |
| VS Code terminal | iTerm2 inline images when `terminal.integrated.enableImages` is on, half blocks otherwise |
| Windows Terminal 1.22 or newer (also from WSL) | sixel, when the terminal reports it; half blocks otherwise |
| foot, mlterm, xterm with sixel, konsole, mintty | sixel, when the terminal reports it |
| tmux, screen | half blocks (graphics need tmux passthrough) |
| anything else with colour | half blocks, two pixels per character cell, 24-bit colour |

Sixel support is checked by asking the terminal (a device-attributes query
with a timeout of 0.4 s); a terminal that does not answer in time gets half
blocks. Override the choice with `COLI_IMAGE_PROTOCOL`:

```sh
COLI_IMAGE_PROTOCOL=sixel coli chat --model ...    # kitty | iterm | sixel | blocks | none
```

`/render` switches it inside a session. Other knobs: `COLI_IMAGE_PREVIEW=0`
turns the live preview off, and `COLI_IMAGE_MAX_PX` caps the width of a sixel
image in pixels (default 1024).

## HTTP API

`coli serve --model ~/Models/Qwen-Image-2.1` starts the gateway on
`127.0.0.1:8000`, with the same API key, CORS and Host rules as for text
models (`--api-key` or `COLI_API_KEY`).

```sh
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen-image-2.1-colibri", "prompt": "a red fox in the snow",
       "size": "1024x576", "steps": 8, "seed": 42}' \
  | python3 -c 'import sys, json, base64; d = json.load(sys.stdin);
open("fox.png", "wb").write(base64.b64decode(d["data"][0]["b64_json"])); print(d["colibri"])'
```

Request fields: `model`, `prompt`, `size` (`"WxH"`, or `width` and
`height`), `steps`, `seed`, `n` (must be 1), `response_format` (only
`b64_json`), `stream`, and `shift` for a model that has a time shift (Z-Image,
1 to 10: [zimage.md](zimage.md); the others refuse it, 400, `param: shift`). The answer:

```
{"created": <unix time>,
 "data": [{"b64_json": "<PNG, base64>", "revised_prompt": null}],
 "colibri": {"width": 1024, "height": 576, "seed": 42, "steps": 8,
             "timings": {"encode": <s>, "denoise": <s>, "decode": <s>}}}
```

`colibri` also has `shift`, the time shift used, for a model that has one. `colibri.seed` is the seed actually used, drawn by the server when the request
did not give one.

With `"stream": true` the answer is Server-Sent Events:

```
event: image_generation.progress
data: {"stage": "denoise", "step": 3, "steps": 8, "elapsed": <seconds so far>}

event: image_generation.partial_image
data: {"b64_json": "<small PNG>", "partial_image_index": 0}

event: image_generation.completed
data: {"created": ..., "data": [...], "colibri": {...}}

data: [DONE]
```

`step` counts the denoising steps already completed (0 as the first one
starts). Partial images are small previews and arrive only when the engine
sends them; `"partial_images": 0` turns them off and `"partial_images": k`
spreads at most k of them over the run. If the generation fails after the
stream has started, the stream ends with `event: error` carrying
`{"error": {"message": ..., "type": ...}}` and then `data: [DONE]`.
Closing the connection cancels the generation.

Errors are OpenAI-shaped: HTTP 400 for a bad size, an empty prompt or
`n` other than 1 (the message names the rule); 503 when the queue is full,
since the engine draws one image at a time. `GET /v1/models` marks the model
with `"capabilities": ["image_generation"]` and its size rules;
`/v1/chat/completions` answers 400 and points to the images endpoint.

### POST /v1/images/edits

The same request with pictures, answered the same way (and streamed the same way).
Either what OpenAI's SDKs send, `multipart/form-data` with the files in `image`
(or `image[]`, repeated):

```sh
curl -s http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image-2.1-colibri -F prompt='make the sky a vivid purple sunset' \
  -F image=@house.png -F steps=8 -F seed=1 \
  | python3 -c 'import sys, json, base64; d = json.load(sys.stdin);
open("sunset.png", "wb").write(base64.b64decode(d["data"][0]["b64_json"])); print(d["colibri"])'
```

or JSON, with `image` or `images` as base64, a `data:` URL, or objects carrying
`image_url` (a data URL as a string or as `{"url": ...}`). Fields besides the
pictures are those of the generations endpoint, and `size` may be left out or
`"auto"`: the engine then follows the last picture. `ref_resolution` is the
side the pictures are worked at (the range is in `/v1/models`).

Pictures: PNG (8-bit grey, RGB or RGBA) always; with [Pillow](https://pypi.org/project/pillow/)
installed also JPEG, WebP, GIF, BMP and palette or 16-bit PNG, turned upright by
their EXIF orientation. Each is limited to 2048 pixels a side and 4 megapixels:
with Pillow a larger one is shrunk to fit, without it the request is refused
and says so. A request is at most 32 MiB.

Refused with 400, naming the field: no picture, more than 4, a `mask`, an
`http(s)` URL or a `file_id` (the server fetches nothing and keeps no files),
a picture it cannot read, a `ref_resolution` outside the range, a size given
by one side only. `GET /v1/models` marks a model whose engine can edit with
`"image_edit"` among its capabilities and an `image.edit` block
(`max_images`, `max_side`, `max_pixels`, `ref_resolution`).

## Timings

Measured on a server with 8 Zen 4 cores (AVX-512, 8 OpenMP threads), 768x512,
8 steps, int8 weights:

| | per denoising step | one image |
|---|---|---|
| int8 activations in the DiT (default where VNNI exists) | 18.3 to 19.6 s | 3.4 min with `coli run` (load included), 2 min 40 s through a loaded `coli serve` |
| f32 activations (`COLI_IMG_ACT8=0`) | 34.3 s | 5.5 min with `coli run` |

- The text encoder and the prompt's side of the transformer take about 3.5 s
  on a loaded server, and nothing at all when the same prompt comes back with
  a new seed: they are computed once per prompt and kept.
- The VAE decodes 512x512 in 7 s, 768x512 in 10 to 12 s, 1024x1024 in 29 s.
- For reference, the diffusers pipeline in PyTorch runs the same step in
  17.2 s in bf16 on the same machine, and its f32 run peaked at 31.8 GB of
  RAM; colibri stays within 9 GB and needs neither Python nor torch to
  generate.
- The int8 activations are what VNNI makes fast (four multiply-adds per lane
  instead of one). They are kept out of the text encoder, whose hidden states
  carry a few very large channels that one scale per token cannot hold, and
  used only in the transformer's blocks: against the f32 reference the image
  scores 30.1 dB with them and 35.6 dB without, and by eye the two cannot be
  told apart.

On a GPU, a `make qwenimage VK=1` build with `COLI_VULKAN=1` runs the
transformer there. With the device chain (`qwenimage_chain.h`, on by default on a
discrete GPU and on a Radeon 780M, `COLI_VK_CHAIN=0` to keep it off) every block of
a step runs on the device with the image tokens resident from the input layer to
the output layer: the modulated norms, q/k/v, the per-head norms and RoPE, the
attention of the image tokens over the prompt's tokens and their own, the gated
residuals and the MLP. The prompt's keys and values go up once per prompt, the
timestep's modulation once per step, the latents up and the prediction down once
per step. Without the chain (`COLI_VK_CHAIN=0`, or a device that refuses the
chain's buffers) the matrices run there one by one and the attention on the CPU,
as before. The weights keep the storage `COLI_IMG_BITS` gave them (int8 by default,
bf16 or f32) and the activations stay f32, so `COLI_IMG_ACT8` does not apply on the
device and the result is the CPU's `COLI_IMG_ACT8=0` run up to summation order. When
the chain runs, the VAE decodes on the device too (`qwenimage_vae_vk.h`: its 3x3
convolutions as a band's taps and one GEMM, the norms, the shortcuts; the mid block's
attention over every pixel on the CPU), with the CPU's decode as the fallback. The
text encoder runs on the CPU.

A card whose free memory does not hold the transformer (it is 7.1 GB in int8: a 6 or
8 GB card) keeps the blocks that fit and uploads the others at every step, two at a
time, each going up while the block before it runs; their matrices never go through
the one-by-one path, so the device is not asked for more memory than it has. The
start says how many blocks stay (`[VK] qwenimage: 9 of 32 blocks stay on the
device`), and `COLI_VK_QI_RESIDENT=n` forces the number. On the 780M, streaming
every block costs 0.3 s on a 512x512 step (5.64 s against 5.35); a discrete card
moves them over PCIe, about 6.5 GB a step. With blocks streamed, the VAE decodes on
the CPU.

With int8 weights the attention runs on the device's matrix units (tensor cores, WMMA, XMX; cooperative
matrices at subgroups of 32 or 64) as flash attention (`chain_attn_fa.comp`: one pass over the keys,
f16 operands, the result the f32 attention's to a few parts in ten thousand) on a discrete GPU;
`COLI_VK_QI_ATTN=f32` keeps the f32 kernel, `COLI_VK_QI_ATTN=coop` the older two-pass matrix kernel. An
integrated GPU keeps the f32 kernel unless `COLI_VK_ATTN_FA=1`: the two-pass kernel was slower on the 780M
(a 1024x1024 step's attention 32.5 s against 17.9: RDNA3's matrix units are only twice its f32 rate), and the
one-pass kernel has not been measured there. On an RTX 5090, 1024x1024, a step went from 1.68 s to 0.97 s (the 4
denoising steps from 6.8 s to 3.9 s) and the picture is 66 dB from the f32 one (at most 1 of 255). The attention is
no longer cut into 64-row slices on a discrete GPU (`vkc_attn_full_slice`); a build between 2026-11-27 and this
change, with the Windows slice default of 2^30, took 4.8 s a step.

The prompt's prefix (the keys and values of the text rows, and of the reference pictures' rows in an edit, which a step's image rows
attend to) runs on the chain too (`qic_prefix_run` in `qwenimage_chain.h`), when every block is on the device: the same block over the
whole prefix at t = 0, its keys and values left in the device buffers the steps read (the first step uploads nothing) and read back to the
host's copy (the CPU step and the oracle read that). The attention is masked: a row sees the keys up to its limit. The rows of one reference
picture all see the same range, so each picture is one flash-attention call over its keys; the text rows are causal, and go through the
per-row-range kernel (`chain_enc.comp`) in one call whose other rows have an empty range. `COLI_VK_QI_PREFIX=cpu` keeps the prefix on the
CPU, `COLI_VK_QI_STEP=cpu` (a debug switch) the steps. A 768x768 edit's prefix (2336 rows through 32 blocks) was 8.5 to 10.9 s on the CPU
and is 1.1 s on an RTX 5090 (3.0 s the first time, with the buffers and pipelines), a warm edit run directly 25.7 s to 18.1 s and its first
step 0.87 to 1.36 s to 0.54 s; the picture is 68.8 dB from the CPU prefix's (at most 1 of 255). What is left of an edit's encode, from the
`edit encode:` lines on stderr: the vision tower 3.4 s (576 tokens), the text encoder 6.4 s (608 tokens), the VAE encoder 1.8 to 2.2 s.

The text encoder (Qwen3-VL's language model, 36 layers, 6.95 GB in int8) runs on the device too (`qte_run` in `qwenimage_chain.h`), the way
`c/qwen3embed.c` runs a Qwen3: one chain over the prompt's rows, a submission a layer. The M-RoPE table is built on the host from the rows'
(frame, row, column) positions, the pictures' tokens are already in the embedding rows that go up, and the vision tower's deepstack features
are added into the picture rows after the first layers (scattered into a [rows][hidden] table, one add each). The weights go up on the first
use (2.3 s for 6.47 GiB) and stay when 6 GiB remain free after them (`COLI_VK_QI_TE=keep` / `free` force it; with `free` or too little room
only an input of 256 rows or more uses the device, an edit's, since a short render prompt is cheaper on the CPU than an upload);
`COLI_VK_QI_TE=cpu` keeps it on the CPU, `COLI_VK_QI_TE_CHECK=1` runs both and prints their distance. On an RTX 5090 a 608-row edit
prompt went from 6.4 s (13 s on a busier moment) to 0.23 s, a render's encode from 1.4 s to 0.09 s, a warm 768x768 edit run directly from 18.1 s
to 14.9 s; the edit's picture is 65.9 dB from the CPU encoder's (at most 2 of 255), the renders' 64.0 and 56.8 dB. The hidden states differ from
the CPU's by 1.7e-3 relative on the real model (3.4e-7 on the tiny one, which has two pictures and deepstack): 36 layers and a few outlier channels.

The vision tower (27 blocks, 576 tokens at 768x768) runs on the device too (`qvt_run` in `qwenimage_chain.h`), the way `joycaption_vis.h` runs SigLIP's
(the same 1152-wide, 16-head, 72-wide-head shapes): the patches as the rows of the patch matrix, the position embedding (bilinear over the learned
grid) added from the host, then per block a LayerNorm with weight and bias, the fused q/k/v matmul and its bias (one `[3 hidden]` row a token), the
2-D rotary (the host's cos/sin table), the full attention (`vkc_enc_attn`), the projection, a LayerNorm and the tanh-GELU MLP, with the blocks the
deepstack reads and the last coming down as they are; the mergers (a LayerNorm over groups of four tokens, 4608 wide, and two matrices with the exact GELU between) run on the
device too since 2026-12-05 (`chain_enc.comp`'s norm takes rows up to 4608 now; four adjacent patches are one row of the tower's output, so there is no copy; `COLI_VK_QI_VIT_MERGE=cpu` keeps them on the CPU). The weights stay bf16 (1.1 GB, up once) and a server keeps the tower loaded between edits now (a load from disk was
0.5 s an edit). `COLI_VK_QI_VIT=cpu` keeps it on the CPU, `COLI_VK_QI_VIT_CHECK=1` prints the distance (7e-6 relative on the real model).
With the mergers on the device a warm vision tower takes 0.41 s, not 0.55 s (the mergers were 0.14 s on a quiet machine, 0.29 s under load), against the CPU's 7.1e-6 relative on the real model (4.6e-6 on the deepstack rows); an edit's picture differs from the
CPU-mergers one by at most 7 of 255 (63.2 dB, 7.5% of the pixels), which is the matrices' rounding carried through 8 denoising steps, and each path repeats itself bit for bit.
The VAE encoder runs on the device (`qve_encode` in `qwenimage_vae_vk.h`): the decoder's resnet and convolution helpers on the encoder's own
parameters, FLUX.2's stride-2 taps (`vkc_vae_s2`) for the down convolutions, and `chain_vae.comp`'s new mode 2 for the AvgDown3D shortcut (the pooled
input added to each down block's output); the mid block's single-head attention stays on the CPU between the two mid resnets, as in the decoder.
`COLI_VK_QI_VAEENC=cpu` keeps it on the CPU, `COLI_VK_QI_VAEENC_CHECK=1` prints the distance (2.5e-6 relative on the real model).
Run directly on an RTX 5090, a 768x768 edit of a 1024 picture, warm: vision tower 3.4 s to 0.55 s, VAE encoder 1.8 s to 0.19 s, the encode as a whole
(vision tower, text encoder 0.23 s, VAE encoder, reference prefix 1.1 s) 2.1 s, the edit 25.7 s at the start of 2026-12-04 to 7.1 s (4.3 s of it the
8 denoising steps, 0.6 s the decode); the first edit after a start pays the uploads (about 2 s for the text encoder's weights, 0.3 s the tower's, 0.7 s the
encoder's). The picture with everything on the device is 68.8 dB from the one with everything on the CPU (at most 3 of 255).
The DiT's int8 GEMMs (78% of a step, by `COLI_VK_CHAIN_PROF=2`) then got a register-blocked tile (`chain_gemm.comp`, `COLI_VK_CHAIN_GEMM_QO`, 2026-12-05; 2 token tiles a workgroup
for a day before it, 2026-12-04, then 4 again): a 1024x1024 render's 8 denoising steps 6.8 s to 5.8 s, a warm render 8.0 s to 7.0 s, the pictures bit for bit the same
([fork-changes.md](fork-changes.md) 2.56, 2.57).

Measured on a Radeon 780M (an integrated GPU sharing the RAM of the 8-core Zen 4
above), 8 steps:

| | 512x512, a step | 1024x1024, a step | 512x512, one image |
|---|---|---|---|
| CPU | 11.6 s | 67 s | 1 min 52 s |
| GPU, the matrices one by one | 11.8 s | 63 s | |
| GPU, the chain | 5.4 s | 38 s | 61 s |

The image's time with the chain: 11 s to load and encode the prompt, 42 s of
denoising, 7.5 s of VAE (6.1 s of it on the device; 8.0 s on the CPU). At 1024x1024
the VAE takes 24 s on the 780M against the CPU's 28 to 30: an integrated GPU's f32
products gain little there, a discrete card's more. Loading went from 34 s to 7.5 s in this release: four
layers at once, each matrix quantized straight from its bf16 rows
(`COLI_IMG_LOAD_THREADS` sets how many; each holds one matrix's bf16 bytes, up to
about 140 MB, while it quantizes). On a 1024x1024 step the 780M spends half the
time in the attention (the image tokens over each other, 4096 of them), the other
half in the matrices. The
matrices-one-by-one path took a 512x512 step in 4.5 s on an RTX 5060 Ti 16 GB
(#1910), the attention still on the CPU.

**A discrete card with the chain, measured (an RTX 5090 beside a Ryzen with 64 GB, 2026-11-17).** A 512x512 picture, 8 steps, seed 42,
through `coli serve`: on the card 10 s once loaded (26 s to start the server, the transformer and the text encoder), on the CPU 95 s. The
card's picture is the CPU's: the structural similarity of the two is 0.999999 and no pixel differs by more than 1 of 255. The CPU ran the
f32 path in both of its runs here (`COLI_IMG_ACT8=0` gave a byte-identical picture, so the int8-activation path was not taken on this
machine), which is the reference the device is meant to reproduce. Not measured there: a card with less room than the 7 GB transformer. (1024x1024 was measured on 2026-11-25, below.)

**Again on 2026-11-21, with an edit (same RTX 5090 and 24-core i9).** 768x512, 8 steps, seed 42, straight from the engine: denoise **6.0 s
on the card** (0.69 s a step) against 94.0 s on the CPU (11.7 s a step), the VAE decode 1.8 s against 6.4 s. The card matches the CPU's f32 path
at 84.1 dB; the CPU's *default* path (int8 activations, `COLI_IMG_ACT8`) draws a different picture from the same seed (28.8 dB against
either: here two foxes where the other two have one), so `COLI_IMG_ACT8=0` is the setting to compare with. An **edit** on the card
(a 768x512 reference at `--ref-resolution 512`, 640x416 out) took 20 s, denoise 4.5 s, against 137 s with a denoise of 111 s on the CPU in f32;
the two pictures differ by at most 1 of 255 (86.2 dB). Through `coli router` a warm 768x512 generation is 6.1 s from request to picture
(36.5 s the first time, with the load) and an edit 37 s the first time. Peak use of the card: 13.3 GB for a render, 17.9 GB for an edit.
The text encoder (6.95 GB) stays on the CPU.

**1024x1024 and the 1024 reference, on the same card (2026-11-25, through `coli router`, a warm server, seed 42, the card totals include
about 4 GB another program was already using).** A render, 8 steps: 768x512 3.6 s, 768x768 5.9 s, 1024x576 6.0 s, **1024x1024 14.3 s**
(denoise 13.1 s, 1.64 s a step, decode 1.0 s; peak 18.2 GB); 16 steps at 1024x1024 27.4 s. A step costs 2.5 times a 768x768 one for 1.8
times the pixels, since the attention over 4096 image tokens grows with the square. Looked at: eight steps at 1024x1024 are a good
picture with soft architecture and no wrong anatomy; sixteen steps give cleaner edges and a different, tidier building from the same
seed (SSIM 0.84 between the two), so for a size this large the second step up in quality is worth the time. An **edit** of that picture
("make the sky a vivid purple and orange sunset", 1024x1024 out, 8 steps, seed 7): a 768 reference took **51 s** (encode 27.6 s, denoise
22.4 s; peak 21.9 GB), a **1024 reference 93.5 s** (encode 57.0 s, denoise 35.1 s; peak 24.3 GB). Both did the edit: the sky changed
and the lighthouse, house, rocks and sea stayed where they were. The two results score 0.967 against each other, so on this picture the
1024 reference bought nothing a person can see for 1.8 times the time and 2.4 GB more of the card (the encode is the vision tower on the
CPU). One picture and one instruction: it is a check, not a study. The default of 768 stays; 1024 fits the card (4096 reference tokens,
under the 7168 the engine accepts) for a picture where fine detail in the reference has to survive.

### Checking a picture against a baseline

`python c/image_quality.py NEW.png BASELINE.png --min 0.95` scores two pictures by structural similarity (SSIM) and exits 1 under the
line. 1.0 is the same picture; the same seed on the same engine gives 1.0, the card against the CPU gave 0.999999, a different picture
gives far less. It is scikit-image's default score for a grey picture (a 7x7 uniform window, K1 0.01, K2 0.03, a range of 255; it agrees
with an independent numpy version to 1e-15), taken on the luminance of a colour picture (`--per-channel` scores red, green and blue and
keeps the lowest). Pure Python, about a second for 1024x1024; 0.95 is the line ComfyUI's own image tests use. To guard a change, keep a
picture made from a fixed prompt and seed (`size`, `steps` and `seed` in the request) as the baseline and compare the new one with it:
the check is only as good as the baseline, so make it on the engine and the settings the change is meant to leave alone.

Every stage of the engine is checked against the diffusers pipeline: on the
real checkpoint in f32 the text encoder, all eight denoising steps and the VAE
agree to about one part in a million, and of the million bytes of the final
image 13 differ, each by one. A tiny random pipeline in the same layout runs the
same comparison in CI.

## License

Qwen-Image-2.1 is released under the **Qwen Research License**: research and
other non-commercial use only. Read `LICENSE` in the checkpoint folder before
using the images or the model for anything else, and never redistribute the
weights. colibri's code is under its own license; the weights are not.
