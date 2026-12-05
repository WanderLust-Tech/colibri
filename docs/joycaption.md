# JoyCaption on colibri

`c/joycaption.c` runs [JoyCaption Beta One](https://huggingface.co/fancyfeast/llama-joycaption-beta-one-hf-llava) (fancyfeast,
[the project](https://github.com/fpgaminer/joycaption)) as plain C, from the Hugging Face checkpoint as it is: a picture in,
text out. It is an open, uncensored captioning model, trained to describe pictures for people who train image models:
long descriptions, short ones, Stable Diffusion and MidJourney prompts, Danbooru tag lists. It is a chat model with picture
input, so everything that talks to a colibri chat model (the dashboard, `coli chat`, the VS Code extension, any OpenAI client)
can use it, and a caption can be sent on to Z-Image or Qwen-Image as a prompt.

| | |
|---|---|
| model | LLaVA: a SigLIP2 so400m tower, a two-layer GELU projector, Llama 3.1 8B Instruct fine-tuned |
| size | 8.48B parameters, bf16, 17 GB on disk (4 safetensors files); 8.6 GB resident as int8 |
| licence | Llama 3.1 Community License (attribution and the acceptable-use policy apply); not gated on Hugging Face |
| picture | any size, squashed to 384 x 384 (no crop, no padding); 27 x 27 = 729 tokens |
| context | 131072 in the checkpoint; the engine's default is 8192 (`CTX`) |
| speed (RTX 5090) | a picture and a 787-token prompt read in 2.4 s from a cold start (the weights go up), the tower 0.04 s of it, then 123 tokens a second; 21 before the decode chain, 5.6 s for the prompt |
| speed (CPU, 8 performance cores) | 15 s for the same prompt, 2.6 tokens a second |

## Using it

```
coli model install joycaption-beta-one        # 17 GB from Hugging Face, no conversion
coli router --model ~/colibri-models          # or coli serve / coli chat on the folder
```

In the dashboard pick `joycaption-beta-one-colibri`, attach a picture and write what you want, or choose a **caption mode** from the row above the message box:
descriptive (formal or casual), straightforward, Stable Diffusion prompt, MidJourney prompt or Danbooru tags, and a length (any, a named one, or a word count). The picker
writes the prompt the model was trained on into the message box (below) and changes nothing else; you can edit it before sending. It appears for JoyCaption and for
presets of it, and for no other model. A **JSON** chip at the end of the row (off by default, remembered by the browser) asks for the answer as an object of `caption`, `mood`
and `tags`: it adds a sentence naming those keys to the prompt the picker writes, and sends the request with `response_format` set to that schema and thinking off (the engine refuses a grammar
with thinking on), so what comes back is valid JSON of that shape ([json-mode.md](json-mode.md)). Through the API it is an
ordinary chat request with an `image_url` part:

```
curl localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{
  "model": "joycaption-beta-one-colibri", "temperature": 0.6, "top_p": 0.9, "max_tokens": 512,
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Write a long descriptive caption for this image in a formal tone."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}]}'
```

The model's own defaults are temperature 0.6 and top_p 0.9 (the engine uses what the request says; the dashboard's are its own).
The gateway needs Pillow for the picture (`pip install pillow`).

### What to ask (the prompts the model was trained on)

The mode is the wording of the prompt. `{word_count}` and `{length}` are optional (`short`, `medium-length`, `long`, ...).

| mode | prompt |
|---|---|
| descriptive | `Write a long detailed description for this image.` / `Write a descriptive caption for this image in a casual tone.` / `... in {word_count} words or less.` |
| straightforward | `Write a straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.` |
| Stable Diffusion prompt | `Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.` |
| MidJourney prompt | `Write a MidJourney prompt for this image.` |
| Danbooru tags | `Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: artist:, copyright:, character:, meta:, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text.` |

The descriptive and straightforward modes are the stable ones; the others glitch now and then (the project says so). The full list is
in the [JoyCaption README](https://github.com/fpgaminer/joycaption#how-to-prompt-joycaption).

### What the gateway does with a request

- The chat template is the release's own (`llava_chat.py`): Llama 3 turns under a system turn with a fixed date; a picture's
  markers and its 729 tokens go at the start of the user message that holds it, wherever the picture is among the parts. A request
  with no system message gets an empty one, as the release's template does.
- **Up to 8 pictures** (the engine's `MAX_PICS`, in its `CAPS` line as `max_images`), in user messages: in one message, or one to a later
  turn. Each picture gets its own markers, in the order the pictures came, ahead of that message's words; the engine reads each through
  the tower once and keeps its rows keyed by the picture. More than 8 is a 400 (`too_many_images`) before any picture is decoded, and a
  picture in a system or assistant message a 400 (`unsupported_content_order`). **The model was trained on one picture a conversation**
  (see "Several pictures, and JSON mode" below for what it does with more).
- A request **with no picture** is a plain Llama 3 conversation: the template inserts the picture's markers whatever the
  request, because the model only ever saw captioning, but markers that promise a picture that is not there are a worse prompt
  than none. The model can chat this way; it is a captioner first.
- **JSON mode**: `response_format` of `json_object`, `json_schema` or `gbnf` limits the answer to the grammar, as on Gemma 4 and Qwen3.6
  ([json-mode.md](json-mode.md)): the engine's `CAPS` line says `grammar=1`, the grammar travels on `SUBMIT` after the prompt, and
  only tokens that keep the answer inside it are chosen (`constrain.h`; the vocabulary is built from the tokenizer, the end-of-turn
  tokens end the answer only where the grammar can, special tokens are never chosen). It works with a picture and with several.
- No tools and no thinking: a request with `tools` is refused (400, `unsupported_parameter`).
- A picture is prepared by `tools/llava_image.py`: converted to RGB (through RGBA, composited onto white, as the processor does),
  squashed to 384 x 384 with Pillow's Lanczos, sent to the engine as 442,368 bytes. The engine does the last step, `(x/255 - 0.5)/0.5`.

## How it is built

The checkpoint is read where it lies (sharded safetensors, no conversion step) and the layouts of both generations of
`transformers` exports are accepted (`language_model.model.` / `model.language_model.`, `vision_tower.vision_model.` /
`vision_tower.`).

- **Vision tower**: the 14 x 14 patch convolution as a matrix over the patches (the picture's last 6 of 384 pixels are dropped:
  `384 = 27 x 14 + 6`, the convolution has no padding), learned positions, 26 of the 27 pre-norm layers (the model reads
  `hidden_states[-2]`, so the last layer, the final norm and the pooling head are never used) of full attention (16 heads of 72) and a
  GELU(tanh) MLP, every linear biased. f32 weights: 0.4 B parameters, and the picture's features want the precision. With `COLI_VULKAN=1` the whole
  tower and the projector run on the card as one chain (`joycaption_vis.h`, the decision engines' encoder ops: LayerNorm with weight and bias, the matmuls
  with `vkc_enc_bias` for the biases and the GELU, the attention of every row over every row with 72-wide heads, the residuals): 0.04 s a picture against
  1.1 s on the CPU, the rows agreeing to 3e-6. Only the patches go up and the projected rows come down. `JC_VK_CHAIN=0` keeps it on the CPU.
- **Projector**: Linear, exact GELU, Linear, to 4096.
- **Language model**: Llama 3.1: 32 layers, 32 heads over 8 KV heads of 128, SwiGLU 14336, RMSNorm 1e-5, RoPE (rotate-half form) with the
  `llama3` frequency scaling (factor 8, low 1, high 4, original 8192, theta 500000), an untied head over 128256 tokens. Int8 rows with
  one scale each (`JC_BITS=16` keeps bf16, `32` f32). With `COLI_VULKAN=1` the layers run on the card as **a chain** (`joycaption_chain.h`, the
  dense chain of the speech and planner engines: norm, q/k/v, RoPE, the new keys and values into the device's cache, attention over it, o, the
  residual, norm, gate, up, SwiGLU, down, residual, layer after layer with the residual stream never leaving the device, then the final norm
  and the head): a prompt chunk of 256 rows or a decode row alike, the tiled GEMM doing the prompt. Only the embedding rows go up and the
  logits come down. The keys and values are f32; the host's cache stays canonical (every step copies its new rows back), and the device
  holds a mirror for the one conversation it last served, uploaded from the host when another conversation takes it and grown in steps of
  2048 positions, so prefix reuse, a rewind and the CPU path see what they always saw. `JC_VK_CHAIN=0` (or `COLI_VK_CHAIN=0`) keeps the
  matrices going to the card one by one. A step the chain declines (no room for the mirror, a device lost) runs on the CPU and the
  conversation goes on.
- **Serving** (`docs/serve_protocol.md`): the mux protocol of the other chat engines. `CAPS vision=1 img_tokens=729 max_images=8 grammar=1 ctx=N`; one
  `IMAGE <id> 442368 27 27` frame of RGB bytes per picture before the `SUBMIT`, in the order of the prompt's runs; each run of picture tokens must be exactly the tokens a
  picture makes, and the runs and the pictures must match in number. Every prompt row is keyed (token id, or for the picture's rows a hash of its pixels), so a conversation that
  continues keeps its KV state, a picture is kept whole or not at all, and the same words after another picture read only what
  follows the divergence. Prompt chunks of 256; a picture goes through the tower once, as its own turn of the loop.
- **Tokenizer**: `tok.h`'s byte-level BPE with Llama 3's split pattern, as the other engines use it.

Settings (environment of the engine): `JC_BITS=8|16|32`, `CTX` (context, default 8192), `KV_SLOTS` (conversations), `JC_TOP_K`,
`JC_PROF=1` (where the time goes), `COLI_KV_PREFIX=0` (no reuse), `SEED`. By hand: `joycaption --model DIR --pic IMG.rgb --prompt "..."`
(`IMG.rgb` is 384 x 384 x 3 raw bytes), and `joycaption --model DIR --ref REFDIR` for the oracle.

## Several pictures, and JSON mode

**Several pictures** work in the engine, held to transformers (below). What the *model* does with them is another matter: JoyCaption was
trained on one picture a conversation, and on the real model it does not keep two pictures apart. A lighthouse photo and a drawn red barn
under a blue sky, sent together with "describe the first picture, then the second": both answers describe a red lighthouse with a white door,
with the barn's green grass and yellow sun mixed in; swapped, the same; "which picture has a barn?" answered "neither"; "one caption that covers
both pictures" gave one caption of the lighthouse with the sun and the grass. Writing "Picture 1:" and "Picture 2:" before each picture's markers separated them a
little (the second answer got the barn's flat style and green hill, still with a lighthouse), which is not what the gateway writes: it puts a
message's pictures first, as the release's template does for one. A picture in a later turn is read, and the first turn's caption pulls the
second's towards it. So: use several pictures for one caption of a set, or to compare roughly; do not rely on it to say which picture holds what.
For separate captions, send separate conversations; the KV cache keeps nothing of the other picture.

**JSON mode** is the part that works as it does on the other engines, and it works on the real model with a picture: a schema of
`caption` (string), `mood` (string) and `tags` (array of strings) over the drawn barn answered, in 62 tokens, `{"caption": "Simple digital illustration of a
red house with a white door, green grass, blue sky, and yellow sun.", "mood": "Sunny", "tags": ["digital art", "simple illustration", "house", ...]}`; two pictures and
a schema of `first` and `second` gave both keys, parsed. Ask for the shape in the prompt as well as in the schema (the grammar decides what is allowed, the prompt what the model
means to say), and give the schema's keys names that say what goes in them.

## Held to transformers

`tools/make_llava_tiny.py` writes a random LLaVA at toy widths in the release's layout (a 4-layer SigLIP of 32 wide, 60 x 60 pictures
in 14 x 14 patches: 16 tokens and a remainder the convolution drops, the projector, a 3-layer Llama with GQA 4/2, head_dim 16 and the
llama3 rope scaling at a scale where all three regimes of the frequency ramp occur, an untied head, a toy tokenizer with Llama 3's
specials and BOS post-processor, bf16 shards with an index) and the float32 reference from `transformers` 5, computed from what is on
disk. `joycaption --model DIR --ref DIR/ref` compares every stage:

| stage | result (bf16 or f32 weights) |
|---|---|
| tokenizer, 14 strings | identical ids |
| tower: embeddings, layer 0, `hidden_states[-2]` | rel 4e-7 to 6e-7 |
| projector | rel 6e-7 |
| prefill logits, every position, picture rows from our projector | rel 6e-7 |
| the same prompt in chunks (the serve loop's way) | rel 4e-7 |
| 10 decode steps on the KV cache | rel 1e-6, greedy tokens identical |
| a prompt with no picture, with layer 0's attention and MLP on the way | rel 4e-7 |
| two pictures in two turns (the second a different size): every position's logits, in chunks that cut both pictures, 6 decode steps | rel 6e-7 to 1e-6, greedy tokens identical |
| int8 weights | logits rel 1.4e-2 (the quantization) |

It is the CI job `joycaption-tiny-check`, with 16 serve tests (`tests/test_joycaption_engine_serve.py`: the handshake, a stable greedy
reply, a picture that changes the reply and another that changes it again, two pictures (their order and each one part of the prompt), KV reuse and what a different
picture keeps, the most it takes, pictures and runs that must match, JSON inside a schema with no picture, one and two, with a grammar of the caller's own and with a sampled
answer, a grammar that does not compile, refusals that leave the engine ready, two conversations, a prompt that does not fit, EOF), the gateway tests (`tests/test_joycaption_gateway.py`)
and 40 mutations of the engine, 15 of the several-pictures and grammar code (all caught), 10 of the gateway's template and limits (all caught), 13 of the tower on the card (two survive, both equivalent: a key's bias adds one constant to a query's scores and softmax
does not see it, and the first-token drop is for a strategy the fixture does not use), 15 more of the chain (a wrong rope position, keys not rotated, the attention's base, values cached at the wrong place or
layer, SwiGLU as an add, a norm weight, the final norm's row, a dropped residual, the host's rows, the scale, a mirror upload skipped, an owner change
not noticed, a CPU step that does not lower the mirror) all caught, and the oracle and the serve tests also run on the card (`COLI_VULKAN=1`: the chain's
logits agree with transformers to 6e-7, a conversation that outgrows the mirror says what the CPU says) (a wrong rope sign, adjacent pairs, theta, each branch of the frequency ramp, the scale, causality, the
KV head map, eps, a dropped weight, the gate and up halves swapped, a skipped residual or norm, picture rows not substituted, the
tower's eps, GELU variant, feature layer, patch order, positions, head count, normalisation, projector biases and activation, the
dropped first token), all caught by the oracle but one, which is not a bug: moving every position by one changes nothing, because RoPE is relative.

On the real model (2026-12-04): the tokenizer gives HF's ids for 82 strings (unicode, digits, newlines, the specials);
the preprocessor's pixels equal `SiglipImageProcessor`'s exactly (max difference 0) on nine pictures (RGB, RGBA, palette,
grey, odd sizes); the template equals the release's byte for byte; and the engine (int8, CPU) and `transformers` (bf16) write the
same caption of a picture, word for word, over 40 greedy tokens: *"Photograph of a serene coastal scene at sunset. A red lighthouse
with a white top stands on a rocky cliff to the right, next to a small white building with a red roof. The cliff"*.

Through a scratch router (`coli router --gpu auto`) with the real model: the first chat request with a picture took 36.5 s (the engine's start, a
779-token prompt and 111 tokens), and a second instruction about the same picture, asking for Danbooru tags, 4.3 s with 761 of its 800 prompt
tokens reused (`usage.prompt_tokens_details.cached_tokens`): the picture's rows were kept.

## Not done

- The decode runs at 123 tokens a second, 8 ms a token: the weights are 8.5 GB and the card reads 1.8 TB a second, so about 5 ms is the
  floor. `COLI_VK_CHAIN_PROF=1` said where the time went: at 79 tokens a second the attention was 734 of 1,690 ms of device time (211 us a call, one workgroup per
  head walking the positions), the int8 GEMVs 586 and the prompt's GEMMs 264. The engine now sets `COLI_VK_ATTN_DEC=2` (the decode attention in blocks of
  positions, Gemma 4's), which takes the attention to 251 ms with the same caption word for word; what is left is the GEMVs, the head matmul (about 0.5 ms a token)
  and the many small submissions.
- No tools, no logprobs, no batching of conversations in one decode step (several `KV_SLOTS` take turns).
- A picture costs 729 positions: 8 of them are 5,832 of the default 8,192 (`CTX`); the context window is f32 keys and values (2 GB at 8192 tokens).
- No float32 reference of the 8.5B (it needs 34 GB of RAM): the real model is held to a bf16 `transformers` run and the tiny one to float32.
