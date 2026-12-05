# What this fork changes, and what is still planned

Written 2026-11-07 for the owner of this fork (WanderLust-Tech/colibri, used on one Windows machine). It lists
everything that differs from the checkout we started from, where each piece stands (built, merged, pushed, running),
and what is still open, including the items in [colibri-ideas.md](colibri-ideas.md). Brought up to date on 2026-11-10
(Gemma on the graphics card, video, the card-or-CPU choice, model settings, context windows, the VS Code extension), and
again on 2026-11-20 (Z-Image, the model installer, embeddings, reranking and their graphics-card path, the models page), and on 2026-11-23
(ACE-Step's guided DiTs, its planner, the add-on installs and the Music controls, and the planner, DiT and VAE on the graphics card: 2.33 to 2.36).
[models.md](models.md) lists every model and what it can do.

## 1. The baseline and how far we have moved

| | |
|---|---|
| Original checkout | `e0db083c`, upstream PR #2139 merged, 2026-10-17 (upstream v2.0.0 plus what followed) |
| Local `main` now | the tip of `main`; on 2026-11-23 the fork has all of it (`git log origin/main..main` is empty) |
| Size of the difference | 178 commits, 401 files, +100,564 / -2,329 lines (2026-11-23) |
| Remotes | `origin` = the fork (WanderLust-Tech), `upstream` = JustVugg. Nothing here is meant for upstream; no PR has been opened there |
| Upstream since then | `upstream/main` was 1,412 commits ahead of our baseline at the last fetch (2026-10-31). We have not merged any of it |
| Fork's `main` | `aac8e192`, and the docs commit after it (pushed 2026-11-25) |
| Live server | clone `C:\Users\kp-mi\colibri` at `aac8e192` (brought there by `git pull` from the fork), running `coli router` on port 8000 through `C:\Users\kp-mi\restart-colibri.ps1 -Router` (2.9 lists what that script sets); `gemma4.exe`, `qwen36.exe`, `qwen3embed.exe` and `acestep.exe` are the `VK=1` builds (`qwen36.exe` rebuilt 2026-11-25 for the performance-core team, 2.43; the other engines still carry the old thread rule until they are rebuilt) |

Where each piece stands (**local** = in local `main` only; **fork** = pushed to the fork's `main`; **live** = the code is in
the clone that serves port 8000):

| Piece | Branch(es) | Local | Fork | Live |
|---|---|---|---|---|
| Qwen-Image editing | `feat/qwenimage-vae-encoder` | yes | yes | yes |
| Dashboard: model switcher, size presets, image edit UI | same branch | yes | yes | yes |
| ACE-Step 1.5 text to music, `coli music`, music player | `feat/acestep` | yes | yes | yes |
| ACE-Step audio in (reference, cover, repaint) | `feat/acestep-audio-in` | yes | yes | yes (`acestep.exe` there was built after the merge) |
| Gateway keeps every finished picture | `fix/gateway-saves-images` | yes | yes | yes |
| Dashboard takes its key from `#key=` | on `main` | yes | yes | yes |
| `coli router`, keep-alive, `coli ps`, `coli stop MODEL` | `feat/model-router`, `feat/router-keepalive` | yes | yes | yes |
| Gateway keeps every finished song | `feat/free-pipeline-stages` | yes | yes | yes |
| Chat turn goes to the KV slot that holds it | `feat/smart-kv-slots` | yes | yes | yes (the restart script runs 1 slot, so it matters only with `-KvSlots 2` or more) |
| Gemma 4 (26B-A4B, 31B, E4B, E2B; pictures, audio, batched decode) | `feat/gemma4`, `feat/gemma4-setup` | yes | yes | yes: `gemma4.exe` built, 26B-A4B and E2B containers in `colibri-models` |
| `coli launch` | `feat/coli-launch` | yes | yes | yes |
| JSON mode (constrained `response_format` on Gemma 4 and Qwen3.6/Qwen3-Coder), with the whitespace and UTF-8 fix | `feat/json-mode`, `fix/json-whitespace` | yes (`d31c2dd6`) | yes | yes (2026-11-09): live clone at `d31c2dd6`, `gemma4.exe` and `qwen36.exe` rebuilt; checked on the real E2B, 26B and Qwen3-Coder |
| `/v1/audio/transcriptions` (speech to text on the Gemma E models) | `feat/audio-transcriptions` | yes | yes | yes (2026-11-09); the JFK clip came back word for word on the E2B |
| Named presets, request log, `coli settings` (C2, C4) | `feat/presets-settings` | yes (`05932e22`) | yes | yes (2026-11-09): live clone and router at `05932e22`, request log on at `~/colibri-requests.log` |
| Dashboard: Presets and Requests tabs, presets in the model list | `feat/web-presets` | yes (`5b000777`) | yes | yes (2026-11-09): `npm run build` in the live clone, router restarted; the new routes answer on 8000 |
| Tray icon and background service (`coli tray`, `coli service`, C3) | `feat/tray` | yes (`ecfd9219`) | yes | yes (2026-11-09): live clone at `ecfd9219`, tray started from it; router on 8000 not restarted (the tray is not part of it); the Windows sign-in entry is installed (the `Colibri tray` value under `HKCU\...\Run`, seen 2026-11-18) |
| Gemma 4 dense matrices on the Vulkan device (G2) | `396a774f` | yes | yes | yes (2026-11-10): `gemma4.exe` is the `VK=1` build; the router decides per model whether it runs on the card (2.14) |
| Gemma 4 decode chain (`gemma4_chain.h`): a decode row's layers in one submission, the head fused | `feat/gemma4-chain` | yes (`877fa6bd`) | yes | yes (2026-11-18): live clone at `877fa6bd`, `gemma4.exe` rebuilt with `VK=1`, router restarted; E2B ~109 tok/s and E4B ~80 through it (2.19) |
| Gemma 4 experts on the card (the shared expert tier, GeGLU in the device shaders) | `feat/gemma4-experts-gpu` | yes (`c54ed0e9`) | yes | yes (2026-11-18): the 26B-A4B decodes in 25 to 28 ms a token (2.20) |
| Gemma 4 video, and audio that is not WAV (G5) | `b6fae35c` | yes | yes | yes (2026-11-10): ffmpeg 9.0.2 installed with winget, `acestep_audio_tool.exe` built |
| Card or CPU by free memory (`coli router --gpu auto`), models turned off and on, `service.json` `env` | `3b4bd293` | yes | yes | yes (2026-11-10): `COLI_GPU=auto` in the restart script and in `service.json` |
| Dashboard: Runs on and Turn off/on per model | `7ae38131` | yes | yes | yes (2026-11-10): `web/dist` rebuilt in the live clone |
| `context_length` on the model card | `26af52c9` | yes | yes | yes (2026-11-10): `gemma4.exe` and `qwen36.exe` relinked, router restarted |
| Z-Image-Turbo (text to picture) | `feat/zimage` | yes (`6a506de9`) | yes | yes (2026-11-18), 2.21 |
| FLUX.2 klein 9B and 4B (text to picture and editing with reference pictures) | local main (2026-12-03) | yes (`0174bb79`) | yes | yes (2026-12-03: text to picture, then editing); both models uninstalled the same day (the user found the pictures mundane), the code stays, 2.45 |
| Z-Image's time shift (`--shift`, `/shift`, `"shift"` in a request, a chip in the dashboard; the default is the old picture bit for bit) | `main` (2026-12-05) | yes (`9d157eee`) | yes | yes (2026-12-05): `zimage.exe` and `web/dist` rebuilt (backups `.prev-shift`), router restarted, 2.64 |
| Qwen-Image's vision-tower mergers on the chain (`qvt_merge_dev`; the encoder LayerNorm up to 4608 wide); a warm tower 0.55 s to 0.41 s | `main` (2026-12-05) | yes (`06624797`) | yes | yes (2026-12-05): `qwenimage.exe` and `vk_chain.o` rebuilt (backups `.prev-merge`), router restarted, 2.63 |
| `coli run --tools` (one question to a router, the answer alone on stdout, the trace on stderr) | `main` (2026-12-05) | yes (`f36143d6`) | yes | yes (2026-12-05): live clone fast-forwarded, no build or restart, 2.62 |
| `coli chat --tools` (the router runs the tools for the terminal chat; asks before a change; `/tools`) | `main` (2026-12-05) | yes (`1e60f746`) | yes | yes (2026-12-05): live clone fast-forwarded, no build or restart, 2.61 |
| The dashboard's tool-group picker (Web, Files, Git, Write chips beside the Tools switch; `colibri_tools` as a list) | `main` (2026-12-05) | yes (`ee7eddf3`) | yes | yes (2026-12-05): `web/dist` rebuilt (backup `dist.prev-groups`), 2.60 |
| Keys of their own for the router (`coli key`, `api_keys.py`, the dashboard's API keys section; each runs models and uses only the tool groups it was given) | `main` (2026-12-05) | yes (`7ff655c3`) | yes | yes (2026-12-05): `web/dist` rebuilt (backup `dist.prev-keys`), router restarted, 2.59 |
| The dashboard's JSON chip for JoyCaption captions (`caption.ts`, `CaptionModes`, `streamChat`'s `responseFormat`) | `main` (2026-12-05) | yes (`688e6969`) | yes | yes (2026-12-05): `web/dist` rebuilt in the live clone (backup `dist.prev-json`), 2.58 |
| The register-blocked int8 GEMM (`chain_gemm.comp` QO = 2, `COLI_VK_CHAIN_GEMM_QO`; Z-Image step 0.77 to 0.68 s, Qwen-Image denoise 6.8 to 5.8 s) | `main` (2026-12-05) | yes (`b9accc9d`) | yes | yes (2026-12-05): `zimage.exe`, `qwenimage.exe`, `qwen36.exe`, `gemma4.exe` rebuilt (backups `.prev-qo`), router restarted, 2.57 |
| Diffusion steps: the int8 GEMM at two token tiles (`vkc_gemm_tt`, `COLI_VK_CHAIN_GEMM_TT`), the chain profile printed; Z-Image step 0.86 to 0.77 s | `main` (2026-12-04) | yes (`d4e610b4`) | yes | yes (2026-12-04: `vk_chain.o`, `zimage.exe`, `qwenimage.exe` rebuilt in the live clone, backups `*.prev-tt`, router restarted; through the router a warm Z-Image render 8.6 s, Qwen-Image 8.3 s, an edit's denoise 3.76 s), 2.56 |
| Z-Image's VAE mid attention on the chain (`zvv_attn`, `chain_attnf.comp` bidirectional mode; warm 1024 decode 2.16 s to 1.11 s) | `main` (2026-12-04) | yes (`a56c6e45`) | yes | yes (2026-12-04: `vk_chain.o` and `zimage.exe` rebuilt in the live clone, backups `*.prev-vaeattn`, router restarted; through the router a warm 1024 render 9.5 s, decode 1.28 s), 2.55 |
| Qwen-Image's vision tower and VAE encoder on the chain (`qvt_run`, `qve_encode`, `chain_vae.comp` mode 2; warm edit 14.9 s to 7.1 s) | `main` (2026-12-04) | yes (`307c96f8`) | yes | yes (2026-12-04: `qwenimage.exe` rebuilt, backup `qwenimage.exe.prev-vae`, router restarted; a warm 768 edit 7.2 s through the router), 2.54 |
| Qwen-Image's text encoder on the chain (`qte_run`, 6.4 s to 0.23 s for an edit's prompt) | `main` (2026-12-04) | yes (`15f2fb28`) | yes | yes (2026-12-04), 2.53 |
| Qwen-Image's prompt prefix on the chain (`qic_prefix_run`, an edit's prefix 8.5-10.9 s to 1.1 s) | `main` (2026-12-04) | yes (`1529ccca`) | yes | yes (2026-12-04), 2.52 |
| Z-Image's noise refiner on the chain (`zimage_chain.h`, steps 2.03 s to 0.89 s) | `main` (2026-12-04) | yes (`8a002a5a`) | yes | yes (2026-12-04), 2.51 |
| Z-Image's VAE decoder on the device (`zimage_vae_vk.h`) | `main` (2026-12-03) | yes (`15b46944`) | yes | yes (2026-12-03), 2.49 |
| Flash attention for Z-Image, Qwen-Image and FLUX.2 (`chain_attn_fa.comp`), and whole attention slices on a discrete GPU | `main` (2026-12-03) | yes (`32003785`) | yes | yes (2026-12-03): `vk_chain.o`, `zimage.exe`, `qwenimage.exe`, `flux2.exe` rebuilt (backups `.prev-flash`), router restarted, 2.48 |
| JoyCaption Beta One (a picture in, a caption out; `joycaption.c`, family `joycaption`), its decode chain, the tower on the card and the dashboard's caption modes | `main` (2026-12-04) | yes (`1f2555cd`) | yes | yes (2026-12-04, the faster decode 2026-12-03): `joycaption.exe` is the `VK=1` build (backups `.prev-chain`, `.prev-tower`, `.prev-attn`), `web/dist` rebuilt, router restarted; the model folder is in `colibri-models`, 2.46 (the second one: see 2.46 JoyCaption) |
| Installing and removing models while it runs (`coli model install`, router API, dashboard) | `feat/model-installer` | yes (`6b0e6432`) | yes | yes (2026-11-19), 2.22 |
| Embeddings, `/v1/embeddings` (Qwen3-Embedding) | `feat/embeddings` | yes (`a6a2407a`) | yes | yes (2026-11-20), 2.23 |
| Reranking, `/v1/rerank` (Qwen3-Reranker); shared start; `coli embed` and `coli rerank` | `feat/reranker`, `feat/rerank-prefix` | yes (`ea3f4bda`, `f29d170c`) | yes | yes (2026-11-20), 2.24, 2.25 |
| Embeddings and reranking on the card (one Vulkan frame a forward) | `feat/embed-gpu` | yes (`d94a2a1b`, LF fix `98abb119`) | yes | yes (2026-11-20): `qwen3embed.exe` is the `VK=1` build; rerankers report `device: vulkan`, 2.26 |
| Qwen3-ASR, Qwen3-TTS (cloning, streaming), the forced aligner, the voice loop | `feat/qwen3-speech` | yes | yes (`2bb8b51a`) | yes (2026-11-21), 2.31, 2.32 |
| A context window per model (H2) | `285371c0` | yes | yes | yes (2026-11-21) |
| ACE-Step guided DiTs (base, SFT) and the extract, lego and complete tasks (E4) | `feat/qwen3-speech` | yes (`0d801fbc`, `1b32b07a`) | yes | yes (2026-11-22, `a54c16d6`), 2.33 |
| ACE-Step's 5 Hz planner: the codes (E3a) and the metadata (E3b) | `feat/qwen3-speech` | yes (`ace0df14`, `b87e92a0`, `ef88997d`) | yes | yes (2026-11-22), 2.34 |
| ACE-Step add-ons in `coli model install`; the Music controls in the dashboard | `feat/qwen3-speech` | yes (`99ea6c0c`, `8873f60d`) | yes (`929ea3c1`) | yes (2026-11-22), 2.35 |
| ACE-Step's planner, DiT and VAE on the Vulkan card | `feat/qwen3-speech` | yes (`929ea3c1`, `e903d6a0`, `47d8dd3a`) | yes | yes (2026-11-22): `acestep.exe` is the `VK=1` build; a 10 s song 2.8 s warm, 2.36 |
| ACE-Step's sampler options (Heun, SDE, velocity clamp and smoothing) and their dashboard controls | `feat/qwen3-speech` | yes (`b33b4953`, `cdafc2a0`) | yes | yes (2026-11-23), 2.37 |
| ACE-Step flow-edit (a clip edited toward a new description), also on a cover's context, with its Edit mode in the dashboard; the cover strength of 0 | `feat/qwen3-speech` | yes (`0c9a7381`, `8e0c0996`, `a031254a`) | yes (2026-11-24) | yes (2026-11-23/24; `a031254a` too, with the VK `acestep.exe` rebuilt and `web/dist` rebuilt), 2.38 |
| A chat model gets the card back after a long idle (`Pool.promote`, `COLI_CARD_PROMOTE_CHAT`) | `feat/qwen3-speech` | yes (`5b14720c`) | yes | yes (2026-11-24, router restarted; `router.card_promote.chat_stops` is in `/health`; not yet seen to move a real chat model), 2.39 |
| Gemma 4's decode: the routed experts in the chain's frame, the split decode attention, the frame sent every four layers (26B-A4B 19.8 to 68.6 tok/s) | `main` | yes (`aac8e192`) | yes | yes (2026-11-25: engines rebuilt with `VK=1`, no rollback copies, router restarted; through the router a 160-token answer takes 1.3 s on the 26B-A4B and 1.0 s on Qwen3-Coder), 2.45 |
| Gemma 4's attention in registers (`chain_attnf`: 26B-A4B 7.8k tokens 9.6 s to 5.1 s, 2.2k 1.8 s to 1.25 s) | `main` | yes (`a532f360`) | yes | yes (2026-11-25: `gemma4.exe` rebuilt with `VK=1`, no rollback copy, router restarted; through the router the 26B-A4B reads 7.8k tokens in 5.5 s cold and 0.6 s on a repeat, E4B a repeat in 0.6 s, Qwen3-Coder 160 tokens in 0.7 s once on the card), 2.47 |
| Gemma 4's prompt chunks in the chain (26B-A4B 2k tokens 31 s to 1.7 s, 7k 7.9 s; E4B 7k 5.6 s), grouped GeGLU expert GEMMs | `main` | yes (`d051369d`) | yes | yes (2026-11-25: engines rebuilt with `VK=1`, no rollback copies, router restarted; through the router the 26B-A4B reads 8.7k tokens in 10 s cold and answers a repeat in 1.8 s, Qwen3-Coder 160 tokens in 0.8 s), 2.46 |
| The engine side of upstream merged (Vulkan chain with flash attention and the experts in the device frame, the Qwen engine's serve loop; the fork's JSON mode, `DEMOTE` and cached tokens ported): Qwen3-Coder 20 to 195 tok/s | `merge-upstream` | yes (`9d5b43e3`) | yes | yes (2026-11-25: live clone fast-forwarded, the nine engines rebuilt with `VK=1`, no rollback copies, router restarted; Qwen3-Coder through the router 167 tok/s), 2.44 |
| Upstream batch 3: 22 of the 142 Windows-related commits (converters, `coli stop`, `coli setup`, memory, qpack, `COLI_MMAP`, test hygiene) | `upstream-win` | yes (`82991b8a`) | yes | yes (2026-11-25, router restarted, `qwen36.exe` rebuilt; Qwen3-Coder answered after the restart), 2.43 |
| Upstream batch 2: 26 validation fixes (gateway, JSON and grammar, images, MCP, `coli`), and the WAV and image hand ports | `upstream-picks` | yes (`c402657f`) | yes | yes (2026-11-25, with batch 3's restart), 2.42 |
| Upstream batch 1: the Responses API (`responses_shim.py`, `POST /v1/responses` on the router, `coli launch codex`) | `upstream-picks` | yes (`37dfdb44`) | yes | yes (2026-11-25, router restarted; checked with Gemma 4 E2B through the router), 2.41 |
| Progress of a tool call being written, for streaming clients (`X-Colibri-Progress`, `ToolProgress`) | `feat/qwen3-speech` | yes (`1f2f7108`) | yes | yes (2026-11-25, router restarted), 2.40 |
| ACE-Step planner 0.6B/4B and SFT DiT as `coli model install` add-ons | `feat/qwen3-speech` | yes (`7438e992`) | yes | yes (2026-11-23), 2.35 |
| VS Code extension 0.14.0 (outside this repository, 2.17) | none: its own folder, no commits | n/a | n/a | the package is built and installed on this machine (0.14.0 installed 2026-11-20) |

Deployed 2026-11-07: the live clone was fast-forwarded to `main` by a local fetch, `gemma4.exe` built there, both Gemma
containers moved from `colibri-staging` to `colibri-models`, and the router restarted with `restart-colibri.ps1 -Router` (the
server was idle). A chat to the E2B through the live router answered in 4.2 s. The 31B and E4B are not installed, and no
picture or audio request has gone through the live router yet.

Deployed 2026-11-10 (the server was idle each time, and you said to): Gemma on the card and video and audio formats (VK build of
`gemma4.exe`, ffmpeg), then the card-or-CPU policy (VK build of `qwen36.exe` with the expert tier, `COLI_GPU=auto`), then
`context_length` (relink of both engines, router restart). Not installed: the 31B (its container is in `colibri-staging`).

Not in `main` as a branch: `docs/repo-deep-dive` (the repository deep-dive; its content is in `main`; the branch is still on the fork, deleted locally 2026-11-26),
and `pr-2045`, upstream's image-editing PR (deleted locally 2026-11-26; `git fetch upstream refs/pull/2045/head` gets it back; see 2.1).

## 2. What changed

### 2.1 Qwen-Image editing (`/v1/images/edits`)

Upstream PR #2045 added strength-based img2img, but its C engine never receives the picture, and Qwen-Image-2.1 edits by
reference conditioning, not by adding noise. We did not take it. We built the real thing in four steps, each held to
diffusers or transformers by an oracle:

- VAE encoder (`c/qwenimage_vae_enc.h`), the DiT's reference-image path (interleaved sequence, bidirectional image blocks,
  three-axis RoPE, t=0 modulation for reference rows), the Qwen3-VL vision tower with deepstack and M-RoPE
  (`c/qwenimage_vit.h`), and PIL-compatible Lanczos resizing (`c/qwenimage_resize.h`).
- The whole edit matches diffusers' pipeline to 1e-6 on the tiny fixture; 18 mutations of the tower are caught; the real
  tower matches transformers to 1e-5 up to 640x1024.
- Gateway `POST /v1/images/edits` (multipart or JSON; no URL fetch, file ids or masks), `coli run --image`, `/image` in the
  REPL, `READY "edit":true` in the engine protocol, the stub engine, `coli info`.
- Dashboard: an attach button, thumbnails, an "Auto" size, "edited from N", Again/Retry keep the files.
- A real edit works (sunset sky, rest unchanged): 91 s for 8 steps at 576x448 on the CPU build, 88 s on the Vulkan build.
- Docs: `docs/qwen-image.md` ("Editing pictures", "POST /v1/images/edits").

Limits: the engine takes pictures already resized to a multiple of 32 (the gateway and CLI do the resize); a prompt
containing a literal `<|image_pad|>` is refused; no real-weights DiT edit check at the pipeline's 1024 reference.

### 2.2 Dashboard

- **Model switcher** (`a0cc9ebb`, cherry-picked from `docs/repo-deep-dive`): choose the model from the page. With the router it
  shows loaded or not, a Load button, memory use, time to unload, and an Unload button, and nothing restarts. Backed by
  `c/model_switch.py` and `POST /v1/models/switch`.
- **Image sizes**: more presets, grouped by ratio, in the dashboard and `coli`.
- **Music mode**: lyrics box, length, steps, language, seed; progress with Cancel; audio player with Download WAV and New
  seed; Compose / Cover / Repaint switch.
- **`#key=` link**: the dashboard reads its API key once from the address, strips it, and keeps it in memory only.
- Translations: German, Italian, Indonesian, Chinese added for the new strings. `web/README.md` documents the lot.
- Tests: vitest suites (`api`, `images`, `music`, `storage`), Playwright scripts `web/tests/image_edit_ui.py`,
  `music_ui.py`, `router_ui.py`.

### 2.3 ACE-Step 1.5 (music)

A new engine family, `acestep`, written in C from nothing, with every stage held to upstream's own handler by an oracle
that compares tensors, and mutation tools that prove each oracle can fail:

- VAE decoder, DiT with condition encoders and the turbo sampler, Qwen3 text encoder and tokenizer, and the pipeline (the
  seed is torch's, so a seed gives the clip upstream makes). 48 kHz stereo WAV, 1 to 600 s. The base DiTs, the planner and the card paths came later (2.33 to 2.36).
- Audio in: VAE encoder, audio tokenizer, WAV and MP3 loader (bundled `c/third_party/minimp3.h`). A reference clip, a cover,
  a repaint. Twenty whole generations match upstream.
- `coli music`, `POST /v1/audio/music` (JSON, WAV, SSE progress, multipart), `coli info`, `coli plan`, `coli doctor`,
  `coli setup` (6.4 GB, 9 GB RAM), `make install` and the release archives carry the engine.
- A mutation tool for every stage (decoder, DiT, text path, pipeline, audio in); every mutant is caught except the few
  documented as equivalent in the tools.
- Docs: `docs/acestep.md`. Licence: ACE-Step is MIT (`THIRD_PARTY_NOTICES.md`).

### 2.4 The gateway keeps what it makes

- **Pictures** (`4cbf90d1`, live): every finished picture is saved to `~/colibri-images` (`COLI_IMAGE_DIR`) before it is sent;
  `COLI_IMAGE_SAVE=0` turns it off. A sleeping browser tab could otherwise lose a render.
- **Songs** (`17c7381d`, local only): the same for `~/colibri-music` (`COLI_MUSIC_DIR`, `COLI_MUSIC_SAVE=0`).

### 2.5 `coli router`: several models behind one port

Follows Ollama's scheduler. One front door checks the key once, reads each request's `model`, and sends it to that model's own
`coli serve` worker on a loopback port, started on first use and stopped after `--keep-alive` (default 10 minutes). Before a
load it compares the model's size with free memory and stops the least recently used idle model until it fits; a model that
is answering is never stopped. Only one model computes at a time (`--parallel-models` turns that off), and there is a
loaded-model limit and a queue limit. Then: `keep_alive` per request (`"10m"`, seconds, `0`, `-1`), `coli ps`,
`coli stop MODEL`, `POST /v1/models/unload`, `GET /health` with a `router` block. 62 tests with real worker processes, more
with real gateways and stub engines, 43 mutants all caught. Docs: `docs/router.md`. Live on port 8000.

### 2.6 KV slot choice (`842fc3cc`, local only)

With `--kv-slots N` above 1 a chat request goes to the slot that already holds its earlier turns; a new conversation goes to an
idle never-used slot, else the least recently used. Before, the slot came from a hash of the opening, so unrelated
conversations shared slots and a side request (a title, a summary) could throw away the cache of the conversation in progress,
which on a CPU means re-reading a long prompt for minutes. A `cache_slot` named by the client is still honoured; `GET /health`
shows what each slot holds; `coli router --kv-slots N` gives each worker as many slots as its family allows.

### 2.7 Gemma 4 (`feat/gemma4`, local only)

One engine, `c/gemma4.c`, runs the 26B-A4B (mixture of experts) and the dense 31B, E4B and E2B.

- Converter `c/tools/convert_gemma4.py` (numpy only; dense matrices int8 per row, experts int4; `--add-vision` and `--add-audio`
  give an existing container its towers), own tokenizer header, chat templates reproduced byte for byte, tool calls in Gemma's
  syntax, the thought channel as `reasoning_content`; the E models' template differs and is detected from the container.
- Pictures on all four (vision tower in C; the image processor ported byte for byte); audio on E2B and E4B (conformer in C, mel
  front end identical to the official extractor, WAV only).
- Sliding layers keep a ring, full layers keep every position: 41 KB per token on the 26B-A4B. The cache knows one picture or clip
  from another; a conversation sent again keeps what it shares with the last turn.
- Batched decode: every decoding conversation takes its step in one pass over the weights, with logits bit-identical to
  decoding alone.
- Checked against transformers on three tiny random models (text 4e-5, picture soft tokens 7e-6, clip soft tokens 2e-6), 83
  mutants (three equivalent, the rest caught), and on real weights: 26B-A4B (14.2 tok/s, picture and tools) and E2B (about
  21 tok/s, picture, JFK clip transcribed word for word, HTTP end to end). The E4B and 31B were run on real weights on 2026-11-10 (text, picture; audio on the E4B).
- Registry names the four sizes; gateway knows `gemma4_no_cue`; protocol gained an `AUDIO` frame and `BAD_AUDIO`.
- Video and audio other than WAV came later (2.14), as did the graphics card. Docs: `docs/gemma4.md`.
- The 62 GB of downloaded source checkpoints were deleted 2026-11-07; the converted containers are in
  `C:\Users\kp-mi\colibri-staging` (`gemma4-26b-a4b`, 14.8 GiB; `gemma4-e2b`, 4.8 GiB).

### 2.8 Build, CI, docs and licences

- `c/Makefile`: targets `acestep` and `gemma4`, both in `install`; `install` also ships `router.py`, `model_switch.py`,
  `music_engine.py`, `gemma4_chat.py`.
- `.github/workflows/ci.yml`: ACE-Step tiny-fixture job, Qwen-Image edit and VAE steps, Gemma 4. They have never run on GitHub
  (Actions is off on the fork, and CI does not matter here); every check was run locally.
- `family_registry.py`, `setup_catalog.py`, `doctor.py`, `coli` (about 690 lines added), `openai_server.py` (about 880),
  `image_engine.py`, `music_engine.py` (new, about 1,000), `router.py` (new, about 1,430).
- Docs: new `docs/acestep.md`, `docs/gemma4.md`, `docs/router.md`; changed `docs/api.md`, `docs/qwen-image.md`,
  `docs/api-reference/openapi.json`, `CHANGELOG.md` (an `[Unreleased]` section), `README.md` and its translations (partly),
  `site/index.html`.
- `docs/api.md` now has a second per-engine table (JSON mode, pictures in, audio in) beside the tool-calling one, and
  `c/tests/test_api_matrix_docs.py` holds both to `family_registry.py`. The registry's `tools` flag for `qwen36` was wrong
  (False) and is fixed; the test that should have caught it now probes the gateway's real dispatcher.
- Method for every new engine: a tiny random model in the real layout, an oracle against the reference library, then mutation
  testing so the oracle is known to fail when the engine is wrong.

### 2.9 Outside the repository

| What | Where |
|---|---|
| Restart script (LAN, persistent random key, `-NewKey`, `-Router`). Defaults since 2026-11-10: `-KeepAlive 30m`, `-Ctx 65536` (Qwen3.6 family, `Q36_MAXT`), `-GemmaCtx 32768` (`CTX`), `-Cap 128`, one KV slot; it also sets `COLI_GPU=auto` and `COLI_FFMPEG` | `C:\Users\kp-mi\restart-colibri.ps1` |
| Service settings (what the tray and `coli service` start with): `env` has `COLI_GPU`, `Q36_MAXT`, `CTX`, `COLI_FFMPEG` | `%LOCALAPPDATA%\colibri\service.json` |
| ffmpeg 9.0.2 (winget, user scope) | `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_*` |
| VS Code extension (source) | `C:\code\colibri-vscode-extension\colibri-agent-connector` |
| Per-model settings (turned off, where it runs) | `%LOCALAPPDATA%\colibri\model-settings.json` (docs/model-settings.md) |
| Live clone | `C:\Users\kp-mi\colibri` (rollback for the image engine: `c/qwenimage.exe.old`) |
| Installed models | `C:\Users\kp-mi\colibri-models`: `qwen-image-2.1`, `ace-step-1.5`, `qwen3-coder-30b`, `gemma4-26b-a4b`, `gemma4-e2b`, `gemma4-e4b` |
| Gemma containers (the 31B is only here, not installed) | `C:\Users\kp-mi\colibri-staging` |
| Saved pictures and songs | `~/colibri-images`, `~/colibri-music` |
| Worktrees | `D:\code\colibri-{acestep,gemma4,imgsave,json,router,router2,slots,stages,stt,vae-encoder}` |
| Reference environments | `D:\code\gemma4-venv`, `D:\code\gemma4-ref` (logs, configs, `jfk.wav`); ACE-Step and Qwen-Image reference venvs lived in a session scratchpad and may be gone (rebuild from `c/tools/requirements-*.txt`) |
| Build on this machine | PowerShell with `C:\msys64\ucrt64\bin;C:\msys64\usr\bin` first on PATH, then `make <engine> ARCH=native` (add `VK=1` for Vulkan). `make` fails from Git Bash; for Gemma use the printed gcc command |

Uncommitted in `D:\code\colibri`: 31 web files that differ only in line endings (CRLF), and `docs/colibri-ideas.md`. Left alone.

### 2.10 JSON mode (`feat/json-mode`, `fix/json-whitespace`; merged, live 2026-11-09, not pushed)

Real constrained decoding for `response_format` on Gemma 4 and Qwen3.6/Qwen3-Coder: [json-mode.md](json-mode.md).

- `c/constrain.h` masks the logits by the grammar's next byte (`c/grammar.h`'s byte-level automaton), lets the engine's sampler
  choose, checks the token byte by byte, re-samples one that fails; the end token only where the grammar can end; an engine
  that cannot go on says so, never unconstrained.
- Engines say `grammar=1` in `CAPS`, take the grammar as the seventh `SUBMIT` field, answer `BAD_GRAMMAR`, `GRAMMAR_STUCK`,
  `GRAMMAR_LOST`. The gateway refuses it with thinking, with tools, and for schemas outside `schema_gbnf.h`'s subset; registry
  flag `constrained_output`, held to the docs and the engine sources by `test_api_matrix_docs.py`.
- Checked with random-weight models (noise left alone) against Python's `json.loads` and the schema's shape; mutation-tested.
  Before this, no engine promised valid JSON, GLM-5.2's grammar being only a draft source.
- Not promised: finishing inside `max_tokens`; thrifty whitespace (a run is bounded at 20 bytes, since the first real run, on
  a Gemma E2B, showed an unbounded one eat the whole budget). Strings are valid UTF-8; `json_object` is an object. Real runs
  (2026-11-09) on the E2B, 26B-A4B and Qwen3-Coder: schema, `json_object` and `gbnf` all valid; an answer can still carry up to
  20 whitespace bytes before the object or after it (the E2B and Qwen did before, the 26B after).

### 2.11 Speech to text (`feat/audio-transcriptions`, merged and live 2026-11-09)

`POST /v1/audio/transcriptions` on a Gemma 4 E2B or E4B, in OpenAI's multipart shape ([api.md](api.md#speech-to-text-v1audiotranscriptions)).

- A WAV file of any rate is mixed to mono and resampled; one over 30 s is cut at its quietest 100 ms within the last 4 s of
  each piece (`gemma4_audio.split_clip`), each piece goes through the same chat path as an `input_audio` part, and the texts are
  joined. Silent pieces are skipped. `json`, `text` and `verbose_json` (segments are the pieces); `srt`, `vtt` and word
  timestamps are refused. 25 MB, 15 minutes. `coli router` forwards the route (its body limit follows).
- Checked with the scripted engine of `tests/test_gemma4_gateway.py` (prompt, frames, cutting, refusals), a router test, and
  9 deliberate breakages that the tests caught. On the real E2B: the 11 s JFK clip word for word in 9 s; a 44 s file in two
  pieces, cut at 26.85 s (mid-sentence: the looped clip has no pause). Quality beyond that is unmeasured.

### 2.12 Presets, request log, settings (`feat/presets-settings`, merged, pushed and live 2026-11-09)

- **Presets (C2):** `c/presets.py`, applied in `c/router.py`; `coli preset add|rm|show|list`; [presets.md](presets.md).
- **Request log (C4):** `c/request_log.py`; router and gateway lines joined by a trace id; [request-log.md](request-log.md).
- **Settings (C4):** `coli settings` over the tables of `ENVIRONMENT.md` plus a scan of the source for what is read; typo report.
- 43 new tests, 12 deliberate breakages caught. Run on a router with the real Gemma E2B (port 8010) before the deploy.
- **Dashboard (`feat/web-presets`):** Settings gets Presets (list, new, edit, delete, use) and Requests (the log, newest first);
  presets are a group in the chat's model list and choosing one starts the temperature, length, size and steps from it. New
  router routes `POST /v1/presets`, `POST /v1/presets/delete`, `GET /v1/requests`. English, German, Italian. Checked in a browser
  against a router with stub engines (`web/tests/presets_ui.py`); not yet against the live router.

### 2.13 Tray icon and background service (`feat/tray`, merged, live)

- **`c/service.py` / `coli service`:** start, stop, restart, status, link, config for `coli router` in the background: a key kept
  in `~/colibri-api-key.txt`, the router started without a window with the key in its environment, a stop that refuses while a
  request runs. The file names and defaults are those of `restart-colibri.ps1`. Settings in `service.json` (typos are errors).
- **`c/tray.py` / `coli tray`:** the notification-area icon (ctypes, nothing to install) with a menu: state, unload a loaded model,
  dashboard, copy key or link, start/stop/restart (with a "will be lost" wording while busy), logs, start with Windows (the `Run`
  key). [tray.md](tray.md)
- **`c/colibri_tray.c` / `colibri-tray.exe` (idea I9, 2026-11-26):** the same tray as a program of its own (`make colibri-tray.exe`; Win32,
  WinHTTP, the repository's `json.h`): its own icon and name in Task Manager, no Python to draw the icon or watch the server. It reads
  `service.json`, builds the same menu and icon, and leaves start, stop and restart to `coli service` (which gained `--wait`).
  `coli tray` and `coli tray --install` use it when it is built. `tests/test_tray_exe.py` holds it to `tray.py` and `service.py`
  (menu for every state, icon pixels, status, settings, a real router started and stopped through it). [tray.md](tray.md)
- 44 tests (`tests/test_service.py`): config, the command line, a fake `/health` server, the stop rules, a real router started
  and stopped on a free port, the menu and icon logic, and on Windows the window, its menu and the `Run` key. The real window was
  also run: icon added, changed and removed, a message shown. Not done: a person clicking the menu.

### 2.14 Gemma 4 on the graphics card, video and more audio (G2, G5; merged, pushed, live 2026-11-10)

- **Dense matrices on Vulkan** (`QMat.vk`, `vk_mm` in `c/gemma4.c`, built with `make gemma4 VK=1`): attention, dense MLP, towers and
  the output head go through the existing `coli_vk_matmul`; the experts of the 26B-A4B stay on the CPU. The same text as the CPU,
  1.3-3x faster on prompts and pictures, 1.4-1.9x on decoding; not bit-identical (12 batch tests that compare to the bit fail with
  it on, by design). `G4_VK_RESERVE_GB` keeps device memory free, `G4_VK_DENSE=0` keeps the matrices on the CPU. One binary runs
  either way: `COLI_VULKAN` decides. [gemma4.md](gemma4.md#vulkan-for-the-dense-matrices), [gpu-offload.md](gpu-offload.md)
- **Video:** a `video_url` file (taken apart by ffmpeg) or a `video` part with the client's own frames; up to 32 frames of 70 tokens,
  each with its `mm:ss` as Gemma4Processor writes it. The sound of a video is not read. Engine picture limit 8 to 40.
- **Audio:** MP3 through minimp3 (`make acestep_audio_tool`), FLAC, Ogg and M4A through ffmpeg (`COLI_FFMPEG`, else the PATH); the
  declared format is only a hint, the bytes are sniffed. [gemma4.md](gemma4.md#video)
- Real runs of the E4B and the 31B (G3) came first, and the Stop test's Windows fixture bug was fixed on the way.

### 2.15 Card or CPU by free memory, and models turned off (`3b4bd293`, dashboard `7ae38131`; merged, pushed, live 2026-11-10)

- **`coli router --gpu auto|on|off`** (`c/gpu.py`): when a model loads, the router decides whether its worker runs on the card, from
  `nvidia-smi`'s free memory: `COLI_GPU_RESERVE_GB` (6) is kept back and `COLI_GPU_MIN_GB` (3) more is needed. The restart script and
  `service.json` set `COLI_GPU=auto`. `coli ps` says what each model runs on; that is the router's decision, not proof (ACE-Step
  says GPU but has no Vulkan path).
- **Measured** on the 5090 with the Qwen3-Coder expert tier: a 600-token prompt 24.2 s to 12.8 s, decoding 10-13 to about 17 tok/s,
  17.3 GB of the card (Gemma E2B/E4B/26B cost 2.4/4.4/2.5 GB; the desktop alone holds about 5.5 GB). With Coder on the card the
  26B goes to the CPU. [gpu-offload.md](gpu-offload.md)
- **Models can be turned off and pinned** (`c/model_settings.py`, `model-settings.json`): `coli model enable|disable|gpu NAME`,
  `GET` and `POST /v1/models/settings`, a request for a turned-off model is a `403 model_disabled`. The dashboard's Settings > Model
  has Runs on (automatic, card, CPU) and Turn off/on. [model-settings.md](model-settings.md)
- **`env` in `service.json`** gives the tray and `coli service` the same environment the restart script sets.

### 2.16 Context windows (`26af52c9`; merged, pushed, live 2026-11-10)

- The engines (`gemma4`, `qwen36`) announce `ctx=N` in their `CAPS` line and the gateway puts it on the model card as
  `context_length`; the router keeps the card of a model that has run, so it survives an unload. A model that has not run since the
  build shows none.
- **What is served is not what the model can do.** Gemma 4 serves 8192 unless `CTX` is set (the router has no per-model `--ctx`, so
  `CTX` in its environment reaches every Gemma); the Qwen3.6 family reads `Q36_MAXT`. On this machine since 2026-11-10: Gemma
  32768 and Qwen3-Coder 65536 (checked on the cards; no 65,000-token prompt has been run through Coder). What a larger window
  costs: [gemma4.md](gemma4.md#context-window).

### 2.17 The VS Code extension, `colibri-agent-connector` 0.4.0 (outside this repository)

Its own folder (`C:\code\colibri-vscode-extension\colibri-agent-connector`, no commits). Updated for the router:

- **Start, Stop and Restart Server go through `coli service`**, as the tray does, so Restart no longer replaces a router with a
  one-model `coli serve` (`colibri.serverControl`: `auto`, `service`, `serve`); a stop that would cut a running request asks first.
- **The API key is read from the key file** `coli service` keeps, for a server on this machine; health checks now send it (without it
  a keyed server looked like "not Colibri").
- **Colibri: Models...** and a status bar item: each model's state, memory, where it runs and when it unloads; Use for chat, Load,
  Unload, Turn off/on, Run on automatic/card/CPU. Models that are turned off are left out of the chat's picker, and a loading model
  says so instead of "Thinking...".
- **`context_length` from the card** replaces learning the window from an overflow (the `colibri.contextWindow` setting still wins, so
  `0` is the right value with a router).
- 36 unit tests for the parts that do not need VS Code (`npm run test:unit`). The menu and status bar were checked against the live
  router's API, not clicked through in VS Code.

### 2.18 Router lanes, the log, the API spec and the feature list (2026-11-16; ideas from reading ComfyUI, nothing copied)

- **A chat goes ahead of waiting pictures and songs** (`X-Colibri-Priority`; [router.md](router.md#priority)). A running request is never interrupted.
- **`GET /v1/logs`**, the dashboard's Settings → Log and the extension's "Colibri: Show Router Log" (0.10.0): the last 2000 lines the
  router and its models printed, in memory only.
- **The OpenAPI spec lists every route** (`docs/api-reference/openapi.json`; it had 11 paths and the servers answer 22) and
  `c/tests/test_api_spec.py` fails when a route in `openai_server.py` or `router.py` is missing from it, when the spec keeps a route that is gone, or
  when no page under `docs/` mentions a route.
- **`features` in the authenticated `/health`** (`c/features.py`, [api.md](api.md#which-features-this-server-has)): what this server can do,
  so the dashboard hides Presets, Requests and Log against a plain `coli serve`. A server without the block keeps every page.
  The extension still asks and reads a 404 as "not here"; new features should go in the list.
- **Security headers** (`c/web_headers.py`): `nosniff` and `Referrer-Policy` on every response, a content policy and `X-Frame-Options`
  on the dashboard's files, and a 403 for a browser request to `/v1/...` that is `Sec-Fetch-Site: cross-site` from an origin that is
  not allowed. [THREAT_MODEL.md](THREAT_MODEL.md).
- **Settings inside saved media** (`c/media_meta.py`): every picture's PNG and song's WAV carries a JSON record (prompt, size, steps, seed,
  model, a song's lyrics and language) that the dashboard's "Open the settings…" button reads back into the controls
  ([qwen-image.md](qwen-image.md#where-the-images-go), [acestep.md](acestep.md)). `COLI_MEDIA_META=0` leaves the files plain.
- **Model catalogue** ([router.md](router.md#models-that-are-not-there), [model-settings.md](model-settings.md#looking-inside-a-model-and-checking-its-files)): `coli model info` and
  `coli model verify [--quick]` (`c/model_info.py`: headers only; the manifest check plus each safetensors file against its own header, which
  finds a cut-short download without a manifest); the router remembers the models it has seen, so a drive that is unplugged or a folder
  that was damaged stays on the list with the reason, and a half-downloaded model is listed with how far it got instead of silently
  skipped; `GET /v1/models/installed` carries `details` and `reload_seconds`, and the Model page shows them.
- **Who the router stops, and memory pressure** ([router.md](router.md#which-model-goes-first-and-when-memory-runs-low)): eviction scores idle time times memory
  freed over the measured time to load again (kept in `router.json`, shown as `reload_seconds`), so a model off the slow drive stays; the
  reaper reads free memory each second and stops one idle model under a floor, then waits; the router remembers the peak memory of a model
  while it answers and plans with that; and with `--gpu auto` an idle model that holds the card is stopped when the next one would
  otherwise go to the CPU (`COLI_CARD_EVICT=0` for off). From 2026-11-17 it asks that model to give the card back and keep running
  instead of stopping it ([gpu-offload.md](gpu-offload.md#giving-the-card-back): `POST /v1/demote`, a `DEMOTE` frame, qwen36 only;
  `COLI_CARD_DEMOTE=0` for off).
- **Client tags, a picture quality check** (2026-11-17): `X-Colibri-Tags` on a request, kept on its request log line and its job and
  listed by with `?tag=name:value` ([api.md](api.md#client-tags)); the dashboard tags each chat. `c/image_quality.py` scores two pictures by
  SSIM ([qwen-image.md](qwen-image.md#checking-a-picture-against-a-baseline)); it settled that Qwen-Image on the card reproduces the CPU's picture.
- **Background jobs and the Library** (`c/jobs.py`, `c/library.py`; [api.md](api.md#background-jobs), [router.md](router.md#background-jobs)):
  `Prefer: respond-async` on a picture or song request makes the router answer 202 with a job and make the render apart from the connection,
  so a closed tab no longer cancels an hour of work. `GET /v1/jobs`, `GET /v1/jobs/{id}`, `POST /v1/jobs/cancel` (one call in every state);
  one job at a time in the low-priority lane; records in `jobs.jsonl` (a job in flight at a restart comes back failed, saying so); a client
  id (`X-Colibri-Job-Id`) makes a resend the same job. `GET /v1/library` and `/v1/library/{kind}/{name}` (both servers) list and serve the
  kept files, with the size and settings read from each file's header, byte ranges and a day of caching. Dashboard: a "Keep going if I
  leave" switch in the picture and music composers, and Settings → Library with a Jobs part. Not done: thumbnails made on the server, a
  URL in the response instead of base64, delete, the extension.
- **A failed start on the card is retried on the CPU** and remembered for 30 minutes ([router.md](router.md#a-model-that-will-not-start-on-the-card)),
  unless the card was chosen (a pin, `--gpu on`).

### 2.19 Gemma 4 on the chain (`feat/gemma4-chain`, 2026-11-18; merged, pushed (`877fa6bd`) and live the same day)

- **A decode row's layers as one command buffer** ([gemma4.md](gemma4.md#the-decode-chain-gemma4_chainh), [vulkan.md](vulkan.md#gemma-4-on-the-chain-gemma4_chainh)):
  the dense models run entirely on the card from the embedding to the logits (E2B 46 ms a token on the CPU, 28 to 34 with each matrix
  a call, **5.4** on the chain; E4B 97, 40, **3.8**); the 26B-A4B crosses to the host once a layer for its routed experts (64 to 80, **51**).
  The same words as the CPU, checked on tiny models of all three kinds (`tests/test_gemma4_chain.py`), on the real E2B, E4B and 26B-A4B
  (every step compared, residual within ~7e-5 of the CPU's) and through the gateway (two conversations interleaved on two slots, one of
  2,400 tokens). A device lost mid-step hands the same step to the CPU (injected and tested).
- **Two shaders' worth of new ops in the shared chain**, which the other engines do not use: `chain_attn512.comp` (heads up to 512; a
  copy of `chain_attn.comp`, which is untouched) and `GEGLU` and `SOFTCAP` in `chain_ew.comp`; tests in `tests/test_vk_chain.c`, which
  now builds on Windows (a `setenv` shim).
- **Not done:** a prompt chunk and several conversations decoding together on the chain (the per-matrix path as before), the 26B-A4B's
  experts on the card (done in 2.20), an integrated GPU (not measured: off there), partial chains and a KV split past the
  device's budget (the mirrors are sized to the context, or the chain declines).
- Switches: `COLI_VK_CHAIN=0` off, `COLI_VK_CHAIN_CHECK=1` compares every step with the CPU's.

### 2.20 Gemma 4's routed experts on the card (`feat/gemma4-experts-gpu`, 2026-11-18; merged, pushed (`c54ed0e9`) and live the same day)

- **The 26B-A4B's experts through the shared tier** ([gemma4.md](gemma4.md#the-expert-tier-the-26b-a4bs-routed-experts-on-the-card),
  [vulkan.md](vulkan.md#gemma-4-experts-on-the-tier)): all 3,840 (12 GiB) on an RTX 5090 after a 5 to 7 s warm start, a decoded token
  **25 to 28 ms** against 51 with the chain and the experts on the CPU (110 on the CPU), a 1,676-token prompt 112 tokens a second against
  55. The same words as the CPU: logits within 4e-5 on the real model, and two conversations interleaved on two slots (one of 2,467
  tokens) through a router, all seven turns word for word. The card takes 15.3 GiB with the tier (3.2 without), which leaves about 12 GiB
  for a second model on a 32 GB card.
- **Changes outside Gemma's engine** (all small): GeGLU (`gelu_pytorch_tanh(gate) * up`) as act 3 of `qmatmul_gate_up.comp` and
  `expert_act.comp`, `VKT_ACT_GEGLU` / `COLI_VK_ACT_GEGLU`, a case in the self-test; `COLI_VK_TIER_FAULT=n` (tests: fail the n-th batch);
  "gemma4" in route_trace.h's table of history writers; the tier's line says how many grouped batches ran. The grouped GEMM and GEMV
  shaders (AMD) were not changed: they fuse silu and are not taken with GeGLU.
- **In the engine:** `g4_vk_tier_start` (the budget leaves the dense matrices and the chain's mirrors; the history is `.coli_usage`
  beside the model, every expert floored at 1 so a card with room holds them all), `moe_routed_vk` (the card's batch beside the CPU's
  for the rest, every rank added in order), the history saved after each turn, the EMAP and TIERS lines say which experts the card
  holds. `COLI_VK_TIER=0` turns it off; `COLI_VK_TIER_GB` caps it.
- **Tests:** `tests/test_gemma4_tier.py` (5: every expert on the card and the CPU's continuation, a budget for a few experts, off,
  a batch that fails in a step, the history kept and read back). The 179 engine tests pass on the CPU; with the card on, the same
  12 batch bit-equality tests fail as before (they need batched decode equal to single-row decode to the bit).
- **Not done:** the router on the card (a routed layer is two round trips and costs 0.57 ms of the 0.8 ms a layer; the batch's own
  device time is 0.4 of that), the grouped routes with GeGLU (AMD), streaming for big prompt steps (a prompt goes in blocks of 64 rows), an integrated
  GPU (the tier is off there), a second device.

### 2.21 Z-Image-Turbo (`feat/zimage`, 2026-11-18; merged, pushed (`6a506de9`) and live the same day)

- **A second picture model**, `c/zimage` ([zimage.md](zimage.md)): Tongyi-MAI/Z-Image-Turbo (Apache-2.0, where Qwen-Image-2.1's weights
  are non-commercial) read straight from the diffusers checkpoint: Qwen3-4B text encoder, the 30+2+2 block S3-DiT, the 16-channel
  VAE decoder, 8 flow-matching steps with a fixed shift. Same line protocol and front ends as `qwenimage`, so `coli run`, `coli chat`,
  the dashboard and `/v1/images/generations` work for it. No editing, no guidance.
- **Checked** against fp32 diffusers stage by stage (bf16 weights match to about 1e-6; the int8 default keeps the step-0
  prediction within 4%), on the real model and on a random tiny pipeline that CI builds (`zimage-tiny-check`).
- **Measured** on the 14900KF and the 5090, 768x768, 8 steps: CPU 21.4 s a step, the 30 blocks as one Vulkan chain 1.4 s a step (13 s
  for the steps, 6 s for the CPU's VAE decode); 8.6 GB of RAM with the text encoder staged. Through the live router: 49 s for the first
  picture (it loads), 18 s after.

### 2.22 Installing and removing models while it runs (`feat/model-installer`, 2026-11-19; merged, pushed (`6b0e6432`) and live the same day)

- **`c/model_installer.py`**: fetch a catalog model as a background job (progress, cancel, resume, one at a time, a lock file between
  processes) and remove an installed one (only a direct child of a models folder, never a link, never one a download is writing;
  renamed out of the scan before the files go). Nothing happens without `confirm: true`, which the caller sends after showing the size
  and the licence. [model-install.md](model-install.md)
- **Router routes** `GET /v1/models/catalog`, `POST /v1/models/install`, `/install/cancel`, `/uninstall`, `GET /v1/models/installs[/{id}]`,
  and `features.model_install`; a loaded model is refused. **`coli model available | install | uninstall`** (`c/model_cli.py`) goes
  through the router when one answers and works on the local folders when none does; an empty answer (a null stdin) is not a yes.
- **The catalog's licence lines** are what each repository declares on Hugging Face (read 2026-11-19).
- **Dashboard** (Settings > Model): an *Install a model* list with size, licence and fit, a confirmation, a progress bar with Stop,
  and Remove on each model. **VS Code extension 0.14.0** (outside the repository): the same two entries in the models menu.
- **Tests:** `tests/test_model_installer.py` (25), `test_router_install.py` (12), `test_model_cli.py` (19), `web/src/lib/installs.test.ts`,
  `web/tests/install_ui.py` (a real browser against a router and a fake hub), and a run of the extension's API client against a live
  router. The install list of the Makefile needed the two new modules (`test_install_closure` caught it).
- **Not done:** building the engine of a model that has none (that is `coli setup`), a download queue, several downloads at once, moving
  a model, translations of the dashboard strings (English only; the others fall back).

### 2.23 Embeddings: Qwen3-Embedding on `/v1/embeddings` (`feat/embeddings`, 2026-11-19; merged, pushed (`a6a2407a`) and live 2026-11-20)

- **`c/qwen3embed`** ([embeddings.md](embeddings.md)): Qwen/Qwen3-Embedding 0.6B, 4B and 8B (Apache-2.0) read straight from the
  checkpoint: the tokenizer, the Qwen3 decoder, last-token pooling, L2 normalisation, an optional `Instruct: ... Query:` prefix for
  queries, and `dimensions` (the first N components, normalised again). The layers are ACE-Step's text encoder's (that encoder is
  Qwen3-Embedding-0.6B), so `acestep_text.h` only gained a loader that takes the encoder's own folder. Texts go through the layers
  together (up to 4096 tokens at a time, the matrix products over all the rows; RoPE and a causal attention kernel per text), which is
  what makes a list of short texts cost a tenth of what the same texts one by one do.
- **Gateway and router**: `POST /v1/embeddings` in OpenAI's shape (`input` a string or up to 2048 strings, `encoding_format` float or
  base64, `dimensions`, `usage`), plus `instruction` and `truncate`; `embedding_engine.py` drives the engine over its line protocol;
  the model card says `capabilities: ["embeddings"]` and an `embedding` block; the router forwards the path, and every other route
  answers an embedding model with a 400 that names the right one. A new family `qwen3_embedding` (told apart from a chat Qwen3 by
  `modules.json` and `1_Pooling/config.json`), three catalog entries (1.2, 8.1 and 15.2 GB, Apache-2.0), `make qwen3embed` and the CI,
  release and clean lists. OpenAPI and `api.md` have the route.
- **Checked** against transformers (the model card's recipe) on the real models: the 0.6B and the 4B in fp32 match to 1e-7 on every
  component (plain, query, empty, non-ASCII, code, `dimensions`, a 300-token text, a batch of seven different lengths in one request,
  a text cut at 8192 tokens), with the same token counts; the 8B against a bf16 reference (its fp32 one needs 32 GB), cosine 0.9998 or
  better. The real-engine test keeps stored transformers vectors (`tools/qwen3_embedding_0.6b_reference.json`), so it needs neither torch
  nor transformers.
- **Measured** on the 14900KF, CPU: 64 texts of 24 tokens in 2.6 s (0.6B), 17.6 s (4B), 31.2 s (8B); one text 0.10, 0.51, 0.84 s; a text
  of 880 tokens 3.0, 13.2, 20.9 s. A first version took 27 s for the 64 texts: the DiT's attention routine forks and joins per head, which
  costs more than the attention of a short text, so the engine has its own for texts up to 2048 tokens.
- **`coli`**: `coli info` describes an embedding checkpoint; `coli run`, `chat`, `tune` and `--ctx` refuse one and point at the route.
  The dashboard keeps embedding models out of the conversation's model list; its installer list and the extension's menu say
  "embeddings" for the kind.
- **Tests:** `tests/test_embeddings_gateway.py` (36, a real gateway over `tools/embedding_stub.py`; five mutations of the code each
  broke at least one), `tests/test_qwen3embed_real.py` (13, the real engine, skipped without `QWEN3EMBED_MODEL`; three mutations of the C
  each broke it), a router test, the registry, catalog and API-spec tests updated, `web/src/lib/api.test.ts`, the extension's unit tests.
- **Not done:** a GPU path (the Vulkan chain would make the 4B and 8B several times faster), token arrays as `input`, other embedding
  models, a reranker (built next: 2.24), `coli embed`, translations of the one new dashboard string.

### 2.24 Reranking: Qwen3-Reranker on `/v1/rerank` (`feat/reranker`, 2026-11-20; merged, pushed (`ea3f4bda`) and live the same day)

- **The same engine**: `c/qwen3embed` runs a Qwen3-Reranker checkpoint (0.6B, 4B, 8B; Apache-2.0) when the folder has
  `1_LogitScore/config.json` ([rerank.md](rerank.md)). A pair is written the way the model card does (a system prompt, then
  `<Instruct>`, `<Query>` and `<Document>`, then the assistant turn with an empty think block), run through the decoder together with
  the other pairs of the request, and the score is the chance of "yes" against "no" at the last position: `sigmoid(logit(yes) -
  logit(no))`. Only those two rows of the output matrix are read (`lm_head.weight`, or the embedding table when the weights are tied, as
  they are on the 0.6B and the 4B). `acestep_text.h` gained a loader that finds the `model.` prefix of a language-model checkpoint and
  returns chosen rows of the head; the layers, the batching and the attention are the embedding model's.
- **Gateway and router**: `POST /v1/rerank` and `/v2/rerank` in the shape Jina's and Cohere's clients use (`query`, `documents` as strings
  or `{text}`, `top_n`, `return_documents`; `results[]` best first with `index` and `relevance_score`), plus `instruction` and
  `truncate`; `embedding_engine.py` has a `RerankEngine` beside the embedding one; the model card says `capabilities: ["rerank"]` and a
  `rerank` block; every other route answers a reranking model with a 400 that names the right one, and the new refusals share one helper
  (`engine_purpose`). A new family `qwen3_reranker` (told apart by `1_LogitScore/config.json`), three catalog entries (1.2, 8.1 and 16.4
  GB, Apache-2.0), a new modality `rerank` for the router, `coli`, the dashboard and the extension. No new binary: the CI, release and
  clean lists are unchanged.
- **A bug in the embedding wrapper, found by a test of this work**: an `ERROR` line with no id (what the engine sends for a request line
  it cannot read, such as one over 64 MiB) was ignored as stray output, so the gateway would have waited for it for ever. It is now the
  answer to the request in hand (requests go one at a time).
- **Checked** against transformers (the model card's recipe, fp32) on the real 0.6B: the logit differences agree to 1.6e-5 and the
  token counts exactly, on nine pairs (default task, a custom task, two languages, code with tabs, the empty document, a 450-token pair).
  `tools/rerank_ref.py` captures and compares; the golden values are in `tools/qwen3_reranker_0.6b_reference.json`.
- **Checked on the other sizes**: the 4B (tied head) and the 8B (its own `lm_head.weight` in the fifth of five shards) against bf16
  references: every logit within 0.11 (bf16 quantises them to 1/16 or 1/8), identical token counts.
- **Measured** on the 14900KF, CPU: 64 pairs of about 107 tokens in 10.6 s (0.6B), 43.5 s (4B), 72.2 s (8B); one pair 0.2, 0.8, 1.4 s;
  32 pairs of about 290 tokens 15.5, 63.8, 101 s. Half of a short pair is the fixed prompt, instruction and query, which every pair of
  a request repeats: sharing them is built in 2.25.
- **Tests:** `tests/test_rerank_gateway.py` (33, a real gateway over `tools/rerank_stub.py`; eight mutations of the Python each broke at
  least one), `tests/test_qwen3rerank_real.py` (6, the real engine, skipped without `QWEN3RERANK_MODEL`; four mutations of the C each
  broke it), a router test, the registry and API-spec tests updated, `web/src/lib/api.test.ts`.

### 2.25 Rerank: a shared start, and `coli embed` / `coli rerank` (`feat/rerank-prefix`, 2026-11-20; merged, pushed (`f29d170c`) and live the same day)

- **The shared start**: the pairs of one rerank request begin with the same system prompt, instruction and query. `qwen3embed` finds the
  longest run of token ids all the pairs share (cut so that each keeps its last row, and at least 8 tokens, and only when no pair is
  over 2048 tokens), runs it through the layers once, keeps the keys and values of every layer (`QePast`), and the pairs then run only
  their own tokens, with positions that start after the shared part and attention that reads the shared keys first. The scores are
  identical to the last digit with it on and off (checked on twelve request shapes: distinct documents, shared first words,
  identical documents, one document the start of another, empty ones, unicode, a custom instruction, long and very long ones,
  truncation). `COLI_RERANK_SHARE=0` turns it off. 0.6B on the 14900KF: 64 short pairs 11.3 s to 4.6 s, 32 pairs of 290 tokens 14.2 s
  to 11.0 s, 8 short pairs 1.18 s to 0.40 s. The 4B and 8B were not measured again.
- **`coli embed` and `coli rerank`** (`c/retrieval_cli.py`): the retrieval routes from the terminal, through the running server's API.
  `coli embed TEXT...` prints the width, the first numbers of each vector and, for two to ten texts, a cosine table; `coli rerank QUERY
  DOCUMENT...` prints the documents best first with score and position; both take `--file` (or `-` for standard input), `--model`,
  `--instruction`, `--json`; `--dimensions` for embed, `--top` and `--truncate` for rerank. Plain one-line refusals for no model
  installed, a server that does not answer, a wrong key and a server error.
- **Tests:** `tests/test_retrieval_cli.py` (11, a stub server; three mutations each broke a test), a new real-engine test that
  compares the shared start with the one-pair-at-a-time path (two of three mutations of the C broke it; the third, dropping the
  one-token cap, is already enforced by the loop beside it).

### 2.26 Embeddings and reranking on the graphics card (`feat/embed-gpu`, 2026-11-20; merged, pushed (`98abb119`) and live the same day)

- **One frame a forward**: with `make qwen3embed VK=1` and `COLI_VULKAN=1`, `qwen3embed` runs the embedding and reranking models'
  whole stack of layers on a Vulkan device in a single submission (`qe_chain_run`, on the dense chain of `vk_chain.h`: norms, q/k/v,
  head norms, RoPE, `vkc_attn_w` per text, o, SwiGLU, down, residuals). The activations stay on the device; the last row of each text
  comes back, and for a rerank request's shared start its keys and values (kept on the device and on the host). Matrices go up as
  bf16 through `coli_vk_tensor_ensure` and are shared with the per-matrix path (`qe_lin`, `COLI_VK_CHAIN=0`). `READY` says
  `"device":"vulkan"` or `"cpu"`. A refused allocation runs that forward per matrix; a failed frame turns the chain off and the CPU
  redoes the forward. The Makefile rule links `$(VK_OBJ)`.
- **Measured** (RTX 5090 against the 14900KF): 20 passages, 0.6B 5.9 s to 0.37 s, 4B 24.8 s to 1.2 s, 8B 40.8 s to 1.96 s (all three
  agree with the CPU's scores); 64 embeddings of 230 tokens on the 0.6B 23.5 s to 1.13 s; 20 passages of 520 tokens on the
  4B 61.6 s to 3.05 s; a 7000-token document 40 s to 4.1 s; 120 passages over several batches 39.8 s to 2.2 s. The per-matrix path first
  built (activations over PCIe for every product) got only 3.3x on the 4B: a product's 98 MB crossing at 9 GB/s was most of its time.
- **Checked** against the CPU on twelve request shapes (largest logit difference 3.9e-5, same token counts, truncation, empty and
  unicode documents, 300 tiny documents, a request over one batch, a 7000-token text) and on embeddings (cosine 1.0000000); the
  real-engine tests gained a card-against-CPU test each (skipped without a Vulkan build and device); seven mutations of the device
  code (RoPE pairs, attention positions and cache rows, the q norm weight, SwiGLU, the last-row pick, a residual) each broke them.
- **Through the router** (2026-11-20, after the deploy): 20 passages of about 400 tokens ranked in 0.9 s (0.6B), 3.0 s (4B) and 4.6 s (8B)
  with the model loaded; the model cards say `device: vulkan`. The 0.6B embedding model loaded last, with the three rerankers holding
  about 25 GB of the card, and the router put it on the CPU.
- **A slip, fixed**: the first commits of this work wrote six files with CRLF line endings (a Python text-mode write on Windows), so
  every line of the Makefile, `openai_server.py`, `rerank_stub.py`, two tests and `docs/vulkan.md` showed as changed. `98abb119` put them
  back to LF; the content did not change.

### 2.27 The models page (`docs/models-catalogue`, 2026-11-20)

- [models.md](models.md): every model the engines here can serve, with size, RAM, window, what it takes in and can do (tools, thinking,
  pictures, audio, video, JSON mode), the route it answers, the measurements, and a table of what is installed on this machine, built from
  `setup_catalog.py`, `family_registry.py`, the family pages and the live `GET /v1/models`.
- `docs.json` lists the pages the fork added since the navigation was written (models, router, model-install, zimage, embeddings, rerank).

### 2.28 A small model gets the card when it frees up (`feat/promote-to-card`, 2026-11-20; merged, pushed (`36788f74`) and live the same day)

- **The gap**: the router chooses card or CPU when a model loads and never looks again. The 0.6B embedding model, loaded while the
  rerankers held the card, ran on the CPU (23.5 s for a batch the card does in 1.13 s) for as long as it stayed loaded.
- **`Pool.promote`** (`c/router.py`, called by the reaper beside `relieve`): an idle embedding or reranking model whose start on the CPU was
  because the card was full (`gpu.Decision.room`, set by the `auto` policy only) is stopped when the card has room for it, so the next
  request loads it on the card. It must have been idle 20 s and running 60 s, and the card must have the policy's reserve plus its size
  with a quarter more. Chat models, pinned models, failed starts, models on the card and demoted ones are not touched (chat and demoted ones are, since 2.39). `/health`:
  `router.card_promote`; `COLI_CARD_PROMOTE=0` turns it off.
- **Tests:** `tests/test_router_promote.py` (12: the move, a full card, a model too big for what is free, a model answering, too soon after
  use and after start, pinned or failed starts, a model on the card or demoted, chat models, the switches, `/health`, and the reaper doing
  it by itself); eleven mutations of `promote` and its hook each broke at least one.
- **Live check** (router restarted at `36788f74`): with the 8B reranker and Qwen3-Coder on the card (1.2 GB free) the embedding model started on
  the CPU; after both were stopped the router unloaded it 57 s later (`router.card_promote.stops` 1), and the next request ran it on the card.

### 2.29 Qwen-Image on the card, live, with editing checked (2026-11-21)

- **What was wrong in the docs**: they said Qwen-Image on Vulkan was unbuilt and unmeasured here. `qwen-image.md` had the RTX 5090
  measurement from 2026-11-17 (a 512x512 picture 10 s against 95 s, SSIM 0.999999), but the live `qwenimage.exe` was still the CPU build
  of 2026-10-31, so the router's "card" decision for it changed nothing.
- **Done**: the `VK=1` build (the same objects and command as the other engines) is now the live `c/qwenimage.exe` (the old one kept as
  `qwenimage.exe.cpu-oct31`). Measured 2026-11-21, 768x512, 8 steps, seed 42: **denoise 6.0 s on the card (0.69 s a step) against 94.0 s
  on the CPU, 15.7 times**; decode 1.8 s against 6.4 s; a warm render through the router 6.1 s from request to picture, the first
  one 36.5 s with the load. An **edit** (a 768x512 picture as the reference, `--ref-resolution 512`, "make the fox black"): 20 s on the
  card (denoise 4.5 s) against 137 s on the CPU (denoise 111 s). Peak card use 13.3 GB for a render and 17.9 GB for an edit (the card
  held 3.8 GB of other models).
- **Checked**: the card's pictures against the CPU's f32 path: 84.1 dB (render) and 86.2 dB, largest pixel difference 1 (edit). The
  CPU's default path is *not* the f32 one here: with the int8 activations it takes by default (`COLI_IMG_ACT8`, VNNI) the same seed
  gives a different picture (28.8 dB against both: the 768x512 fox drawn as two foxes against one), so the card is the more faithful
  of the two. The first run through the router also edited a generated lighthouse into a sunset.

### 2.30 Rerank: the start kept between requests, and a crash fixed (`feat/rerank-cross-request`, 2026-11-21)

- **Kept start (CPU only)**: `qe_start` in `c/qwen3embed.c` keeps the token ids of the last request's shared start and its keys and values,
  reuses them as far as the ids agree (all of it, or the first rows with only the extra tokens run on top and joined), and keeps the
  result (up to 512 tokens). A single pair gets a start too (the template, the instruction and the query before its document). Exact
  against a fresh start (a mixed sequence of 12 requests, and 360 documents at one, two and five a request, all equal to the last digit);
  0.6B on the CPU: 40 single-pair requests 11.4 s to 5.35 s, five-pair requests 4.87 s to 3.45 s. `COLI_RERANK_CACHE=0` turns it off; the
  engine says `kept start: N requests used it whole, N in part, N made a new one; N rows not run again` when it ends.
- **Not on the card, and why**: with the start kept on the device chain about one document in seven came back wrong (up to 5 logits off) in
  a stress run of single and small requests, sporadically and differently each run. The same work with the start made again every request
  was right (several hundred documents), the per-matrix path was right, the CPU was right, and every instrumented build (hashes of frame inputs and
  outputs, a CPU recomputation of the start, forced `vkc_finish`, sleeps, padding, freeing each part of the kept start) hid the fault. So the
  card makes the start for each request. The cause is open: it may be in the device layer's buffer handling (`vk_chain.c`), which the
  live path (start made and freed within a request) has never shown a fault in.
- **A crash fixed**: when the device was lost while the buffers for a request's shared start were being made (a new buffer is zeroed
  with a submission, so a lost device makes the allocation fail), the failure branch freed the start's host arrays along with the device
  ones, and the CPU redo then wrote through null pointers: the engine died with 0xC0000005 instead of falling back. Found with
  `COLI_VK_CHAIN_FAULT=n` for n from 22 up on a request of six pairs (the original build died at every one, the fixed one answers like the
  CPU). The fault test of 2026-11-20 missed it because its faults landed in other frames. Now only the device copies are freed (the
  failed-frame branch got the same change; no injected fault reaches that one). In the engine deployed live from 2026-11-20, reachable
  only with a device failure.
- **Tests:** `tests/test_qwen3rerank_real.py` (11 now): a mixed run to one engine against fresh engines, the card makes its own start, a
  lost device while the start is made falls back; of ten mutations of the C seven broke a test, one is equivalent (every path sets the
  kept row count before using it), one is a bounds guard no input can show, and one is the failed-frame branch no injected fault reaches.

### 2.31 Qwen3-ASR: speech to text (`feat/qwen3-speech`, 2026-11-21; merged, pushed and deployed 2026-11-21)

- **The engine** (`c/qwen3asr.c`): Qwen3-ASR 0.6B and 1.7B in C, on the kernels and layer code ACE-Step and `qwen3embed` use: the Whisper-style
  log-mel front end, the audio encoder (three stride-2 convolutions over 100-frame chunks, windowed attention, projections), a Qwen3 decoder
  with a KV cache and greedy decoding, the prompt, the parser and the repetition cleaner, long audio in pieces. Held to the official
  `qwen-asr` package stage by stage (`tools/qwen3_asr_ref.py`): features 1.4e-5, encoder 5e-6 (4.7e-7 on the 1.7B), the prompt and all 30
  generated ids identical on both sizes. Found on the way: the stock transformers encoder ignores the 800-frame attention windows the
  checkpoint and the vLLM backend use (this engine implements them; `AS_FULL_ATTN=1` reproduces the stock path to 7e-7).
- **Around it**: `asr_engine.py` (the process wrapper and the route's rules), the gateway route `POST /v1/audio/transcriptions` for it (the
  Gemma route's request shape: `language` forced or detected, `prompt` as context, three formats, silence skipped, the upload decoded to 16 kHz
  mono), a `qwen3_asr` family (the `thinker_text_config` section), model card (`transcription`, `input_modalities: ["audio"]`), refusals on the
  other routes, two catalogue entries with `tools/qwen3_tokenizer.py` as the post-install step (the checkpoints ship `vocab.json` and
  `merges.txt`, not `tokenizer.json`), router card, `coli transcribe`, `coli info`, Makefile, CI and release lists, the READMEs and the site.
- **Measured** (24-core i9, CPU): an 11 s clip in 4.3 s on the 0.6B (decode 125 ms a token) and 7.6 s on the 1.7B (225 ms a token); 1.9 GB and
  4.7 GB resident. **On the card** (A5; `make qwen3asr VK=1`, run with `COLI_VULKAN=1`, which the router sets): the decoder is the dense chain's
  (a submission for the prompt and one for each token, the KV cache on the device) and the encoder's layers are one submission (chain_enc's
  LayerNorm, bias + GELU and windowed attention, the q/k/v matrices joined into one product; the convolutions' GEMMs per chunk): the 11 s clip
  in 0.23 s (0.6B) and 0.30 s (1.7B) once the weights are up, a 70 s clip (175 tokens) in 2.2-2.5 s against about 38 s; encoder 9e-6 from the
  reference, prompt and generated ids identical on both models, the 70 s text word for word the CPU's.
- **Tests:** `tests/test_asr_gateway.py` (32, a stub engine), `tests/test_speech_cli.py` (14), `tests/test_qwen3asr_real.py` (9, against the stored
  transformers answer and, with `QWEN3ASR_REF`, the stage tensors; with `COLI_VULKAN=1` the card is held to the same).
- **Not done**: timestamps (the forced aligner), streaming; the 0.6B and 1.7B are installed in `colibri-models` and live. Qwen3-TTS
  (text to speech) is the other half of [qwen3-speech.md](qwen3-speech.md): section 2.32.

### 2.32 Qwen3-TTS: text to speech (`feat/qwen3-speech`, 2026-11-21; merged, pushed and deployed 2026-11-21)

- **The engine** (`c/qwen3tts.c`): the 0.6B CustomVoice in C, on the kernels and layer code ACE-Step uses: the prompt (role, language, speaker,
  text through the text embedding and its projection), the talker (a 28-layer Qwen3 decoder that writes the first of 16 codes for each frame at
  12.5 frames a second), the code predictor (5 layers, the other 15 codes), sampling as the reference (top-k 50, temperature 0.9, repetition
  penalty 1.05) or greedy, and the codec's decoder (an 8-layer sliding-window transformer, two upsampling stages, a SnakeBeta vocoder; 1920
  samples a frame, in pieces of 300 frames). A bf16 matrix-vector kernel for the decode steps and a smaller thread team for them
  (`--decode-threads`). Held to the official `qwen-tts` package (`tools/qwen3_tts_ref.py`): prompt ids identical, prefill 1.2e-7, first logits
  2e-5, **0 of 1008 choices differ** with the reference's codes teaching the run, the free-running greedy codes identical, the waveform 1.4e-6.
  Through the gateway and back through Qwen3-ASR the speech reads as the input text, word for word.
- **Around it**: `speech_engine.py` (the process wrapper, the route's rules, WAV, PCM and ffmpeg encoding), the gateway route
  `POST /v1/audio/speech` (OpenAI's shape; OpenAI's voice names stand for speakers; `language` and `seed` as extensions; `speed` other than 1,
  `instructions` and SSE refused with the field named; MP3, Opus, AAC and FLAC through ffmpeg, refused before any work when there is none), a
  `qwen3_tts` family (the `talker_config` section, modality `speech`), the model card (`speech`), refusals on the other routes, a catalogue
  entry with `tools/qwen3_tokenizer.py` as the post-install step, the router card and route, `coli speak`, `coli info`, Makefile, CI and release
  lists, the READMEs and the site. The engine serves `SPEAK` lines and answers `AUDIO` ([qwen3-tts.md](qwen3-tts.md)).
- **Measured** (24-core i9, CPU): 5.04 s of speech in 7 s of talker and predictor (111 ms a frame on a quiet machine, 250 when busy; the
  predictor is 81 of them) and 1.0 s of codec; 2.3 GB resident. At 32 threads the decode loop took 346 ms a frame.
- **On the card (T6, 2026-11-21)**: the talker's and the code predictor's steps as one frame each of the dense chain (`qt_vk_run`, as the embedding
  engine does it: KV cache on the device, matrices held as bf16), the prompt through the same chain, the CPU rerun on a failed step. 14 to 19 ms a
  frame (6 times faster than the CPU, 4 times faster than real time); 5 s of speech in 2.1 s, 56 s in 21 s (the codec is 11 of them). The speech is
  the CPU's, the real-engine tests pass on the card. Build `make qwen3tts VK=1`, run with `COLI_VULKAN=1` (the router sets it).
  **The codec's vocoder too** (`qt_codec_vk`, a new shader `chain_codec.comp` with `vkc_codec` in `vk_chain.c`: causal-conv taps, SnakeBeta, the
  transposed conv's overlap-add, a one-channel last layer; GEMMs over resident f32 weights in tiles of at most 32768 rows): the codec went from
  1.05 s to 0.17 s for 5 s of speech, 56 s of speech from 21 s to 11 s in all; the waveform is the CPU's to one step of the 16-bit sample.
- **Tests:** `tests/test_tts_gateway.py` (45, a stub engine), `tests/test_speech_cli.py` (+11 for `coli speak`), `tests/test_router.py` (one),
  `tests/test_qwen3tts_real.py` (10, against `tools/qwen3_tts_0.6b_reference.json`).
- **T4 (2026-11-21): the 1.7B models and style instructions.** The 1.7B CustomVoice and VoiceDesign run on the same engine: a talker 2048 wide
  with a predictor of 1024 behind `small_to_mtp_projection`, the instruction rows (`<|im_start|>user\n{instruct}<|im_end|>`) before the role rows
  of the prompt, and no speaker row for VoiceDesign (the description makes the voice). Held to the official package with an instruction each:
  prefill 1.2e-7, 0 of 752 and 0 of 640 choices differ, the codes identical, on the CPU and on the card (21 to 27 ms a frame; CPU 139).
  Around it: the `instructions` field of `POST /v1/audio/speech` reaches the engine (`instruct` in `SPEAK`; the model card says `kind` and
  `instructions`), `coli speak --instruct`, `qwen3-tts-1.7b-customvoice` and `qwen3-tts-1.7b-voicedesign` in the catalogue, a VoiceDesign display
  variant (`qwen3-tts-1.7b-voicedesign` as its API id), `tests/test_qwen3tts_17_real.py` (14 tests), the stub engine and gateway tests.
- **T5 (2026-11-21): voice cloning, the Base models.** `c/qwen3tts_clone.h`: the log-mel front end, the ECAPA-TDNN speaker encoder and the
  codec's *encoder* (Kyutai's Mimi: SEANet, an 8-layer transformer, the stride-2 downsampling, a split residual quantizer), and the streaming
  in-context prompt of `generate_voice_clone` with its trailing text; the reference's frames are decoded with the new ones and cut off. Held to the
  package (fp32, greedy, the 11 s JFK clip): the speaker embedding 7e-7, the 2208 reference codes identical, the prompt 7e-7, every code of the
  package's 89-frame speech the engine's own argmax, the codes identical and the waveform 6e-6, in both modes (in-context, x-vector only), CPU and
  card (16 ms a frame; the 1.7B Base the same: 2048-wide embedding 1.9e-6, codes identical); the Mimi config's `sliding_window` is not applied by the package's transformers, so not here. Around it: `qwen3-tts-0.6b-base`
  and `-1.7b-base` (catalogue, display variants, API ids), `voices.py` (saved voices in `~/colibri-voices`), `reference_audio` / `reference_text` /
  `x_vector_only` and a saved `voice` on `POST /v1/audio/speech`, `GET/POST /v1/audio/voices` and `POST /v1/audio/voices/delete` on the router,
  `coli voice list|add|remove` (the words are written down by Qwen3-ASR when `--text` is not given), `coli speak --reference/--reference-text/
  --x-vector`, the engine's one-shot `--clone-wav` with `--check`, `tools/qwen3_tts_clone_ref.py`, `tests/test_qwen3tts_clone_real.py` (11 + 3),
  `tests/test_tts_clone.py` (23).
- **Streaming speech** (`stream_format: "sse"` or `stream: true` on `POST /v1/audio/speech`; `SPEAK` `"stream": true`, `PART` lines): the engine
  calls a per-frame hook and decodes each piece of 6 (then 24) frames with 96 frames of context, so the first sound is out after about 0.35 s; the
  gateway's `speech_stream` sends SSE (`speech.audio.delta` / `.done` / `error`) or chunked WAV/PCM after the first piece (an early refusal is still
  JSON), the engine wrapper's `speak_stream` generator keeps the engine in step when a client hangs up, the router relays it unchanged. The stream
  is the one-piece speech to a few percent of its level (the codec's attention reaches 8 x 72 frames, a part sees 96), no step at the joins.
  `tests/test_tts_stream.py` (13), `StreamingTest` in `tests/test_qwen3tts_real.py` (4, CPU and card).
- **Word timestamps: Qwen3-ForcedAligner** ([qwen3-aligner.md](qwen3-aligner.md)): `qwen3asr` on the aligner checkpoint (the ASR 1.7B's audio encoder, a 0.6B decoder, a 5000-way head;
  one causal pass over `<|audio_start|> slots <|audio_end|> word <timestamp><timestamp> ...`, the argmax at each `<timestamp>` times 80 ms, then the reference's
  `fix_timestamp`), `ALIGN`/`ALIGNED` in the engine protocol, `align_engine.py` (the reference's word rules, the engine wrapper, the request rules), `subtitles.py`
  (SRT, VTT), `POST /v1/audio/alignments` (json, verbose_json, text, srt, vtt), the router's capability `alignment`, `coli align` and `coli transcribe --srt|--vtt|--words`,
  registry (`forced_aligner` marker) and catalogue entries (`qwen3-forcedaligner-0.6b`). Held to the package: prompt ids identical, 0 of 44 and 0 of 132 classes
  differ, logits to 1.4e-5, every millisecond identical, CPU and card (the encoder attends over the whole clip as the stock code does, not in windows); the decoder
  pass on the card (`as_vk_run` returns every row's hidden state): 2.1 s to 0.26 s for 33 s. `tests/test_align.py` (33), `tests/test_qwen3aligner_real.py` (7 + 1).
- **The voice loop** ([voice-loop.md](voice-loop.md)): speech in, a chat model's answer, speech out, chained over the server's three routes (transcriptions,
  streamed chat, streamed speech). `c/voice_loop.py` (stdlib: the three calls, the sentence splitter and the text cleaning for a voice, `VoiceLoop.turn`),
  `c/talk_cli.py` + `coli talk` (the microphone and the loudspeaker through ffmpeg/ffplay, a voice-activity detector, `--file`, `--text`, `--out`,
  `--list-mics`), and in the dashboard a microphone, read-replies-aloud and hands-free buttons in the composer (`lib/useVoice.ts`: `MediaRecorder` in,
  the speech SSE through Web Audio out; `lib/voice.ts`; a reply voice chosen on Settings → Voices). Measured on the card with Gemma E2B, ASR 0.6B and
  TTS 0.6B loaded: first sound about 1.0 s after the speaker stops. `tests/test_voice_loop.py` (31), `web/src/lib/voice.test.ts` (16); the page's
  recording and playing run once in headless Edge with a fake microphone. Half-duplex, no barge-in; the browser microphone needs localhost or https.
- **Dashboard: Settings → Voices** (`web/src/components/VoicesPanel.tsx`, `lib/voices.ts`, the router's pages list): the saved voices, a form from a
  clip, Try (speaks a phrase in the voice through the first installed Base model and plays it) and Remove; the page exists only on a router.
- **The encoders on the card** (`qc_gemm_hook`): the Mimi convolutions' im2col products (in tiles of up to 32768 rows) and the encoder transformer's
  matrices go to the Vulkan device (`qc_vk_gemm` in `qwen3tts.c`), and its attention is a parallel loop instead of the acestep kernel (15 ms a
  layer): an 11 s clip's codes in 0.34 s instead of 0.67 s; same codes (0 of 2208 differ).
- **Not done**: the codec's first half and a fully resident encoder on the card; the 0.6B CustomVoice is installed and live (5 s of speech in 8 s through the router with the card free).

### 2.33 ACE-Step's guided DiTs: base and SFT, extract, lego, complete (E4; `0d801fbc`, `1b32b07a`; pushed and live 2026-11-22)

The turbo DiT has guidance distilled into it. The checkpoint's other DiTs (`acestep-v15-base`, `acestep-v15-sft`, the same network, `is_turbo` false) are guided when they sample: two calls a step (the condition and
the null condition), combined by APG, ADG or CFG, on a linspace schedule of up to 200 steps (default 32, guidance 7). They also do three tasks the turbo one was not trained for: **extract** a track out of a clip,
**lego** a track into a span of one, **complete** a partial track with others (`docs/acestep.md`, "The base and SFT DiTs").

- Engine: `acd_load_variant` and the guided sampler in `acestep_dit.h`, several DiTs in one engine (`acestep_gen.h`; one opens at start and another loads the first time a request names it), the tasks in the
  pipeline (a lego **shows** the span where a repaint hides it), the serve protocol (`dit`, `guidance`, `track`, `tracks`, ...).
- Around it: the gateway's fields (`dit`, `guidance_scale`, `track_name`, `complete_track_classes`), `coli music --dit/--guidance/--extract/--lego/--complete`, the stub engine, docs and CI.
- Checked against upstream's handler: 19 real whole generations on the base DiT plus the tiny fixture (`--gen-ref` with `--dit base`), and 30 of 30 mutants caught (`tools/mutate_acestep_guided.py`).
- Cost on the CPU: 2.5 s a step (two calls), so 32 steps are 80 s and a 10 s song about 90 s. The card path (2.36) takes that to 8.5 s.
- The SFT DiT on real weights (2026-11-23): all 19 guided cases against upstream, CPU and card (acestep.md). Not done: the SFT DiT in the catalogue. The sampler options are 2.37.

### 2.34 ACE-Step's 5 Hz planner (E3a `ace0df14`, `b87e92a0`; E3b `ef88997d`; pushed and live 2026-11-22)

A Qwen3 decoder with the 64000 audio codes in its vocabulary (`acestep-5Hz-lm-1.7B`) writes the song first, in two phases as upstream's `generate_with_stop_condition` does. **Phase 1** writes the metadata (tempo,
key, time signature, language, duration, a rewritten caption) as YAML inside `<think>`, under upstream's constrained decoder; **phase 2** writes the codes of the song's structure, and the DiT takes their hints as
its context. A bare caption is enough: `coli music "bright ukulele" --plan`, or `thinking: true` on `POST /v1/audio/music`.

- `c/acestep_lm.h` (the model, a tied head, the guided constrained codes sampler), `c/acestep_meta.h` (phase 1: a PyYAML-exact emitter and resolvers, a port of `parse_lm_output`, upstream's constrained-decoding
  state machine and token tables). `--plan`, `thinking`, `lm_model`, `lm_temperature`, `lm_cfg_scale`, `lm_top_p`, `lm_top_k`, `use_cot_caption`, `use_cot_language`; a `meta` stage and `colibri.meta` in the answer;
  with all of the tempo, key, time signature and duration given phase 1 is skipped, as upstream does; a duration of 0 lets the planner pick the length.
- Held to upstream: the real 1.7B on 4 codes cases and 7 metadata cases, step by step; the YAML emitter on 6,229 strings and the parser on 1,546 texts; a tiny planner fixture trained on metadata blocks
  (`make_acestep_tiny.py --lm --lm-text`); mutants 67 of 67 caught on the metadata path (3 skipped: the fixture cannot see them) and the codes path's own set.
- Cost on the CPU: 0.22 s a token guided, a 10 s planned song 48 s. The card path (2.36) takes that to 13 s.
- The 0.6B and 4B planners, on real weights (2026-11-23): the planner's `--lm-ref` and `--meta-ref` cases captured from upstream for each, the codes identical, the logits at 1e-6 (the CPU; two code cases each on the card). One bug found: those checkpoints name their
  tensors `model.layers.N...` and the loader knew only the 1.7B's `layers.N...`; it takes both now (`tests/test_acestep_lm_prefix.py`, which fails on the old loader with the error the real checkpoint gave).
- Not done: `genres` (upstream skips it in phase 1 too, so refusing it matches).

### 2.35 ACE-Step add-ons in the installer, and the Music controls (`99ea6c0c`, `8873f60d`; pushed (`929ea3c1`) and live 2026-11-22)

- **Add-ons** (2.22's installer): catalogue entries with `into` (the parent model), `subdir`, `strip` and `check` install into a folder of an installed model: `ace-step-1.5-planner-1.7b` (3.7 GB) and
  `ace-step-1.5-base-dit` (4.8 GB). The parent must be installed (`needs_parent`), an add-on has its own manifest, is removed by `{"id": ...}` on `/v1/models/uninstall` (refused while the parent is loaded),
  `coli setup` never offers one, and the router stops an idle parent after an add-on lands so that it opens with the new files. Hand-made folders of the same names count as installed. The dashboard's installer
  lists them (Add-ons installed, with Remove). Extension 0.15.0 installs them by id; it has no remove for one.
- **The Music composer** (`MusicTurn.tsx`, `useMusic.ts`): Plan and Auto length chips, the DiT choice, guidance, Extract / Add a track / Complete, and the planner's metadata on the result. The `/v1/models` audio
  block says which `dits` and `planner` are installed and whether `guided` is possible. `web/tests/music_guided_ui.py` drives it in headless Edge; vitest covers `music.ts` and `installs.ts`.
- On the way: `make install` was missing five modules (`voices.py`, `voice_loop.py`, `talk_cli.py`, `align_engine.py`, `subtitles.py`), which made `test_install_closure` fail on `main`; fixed in the same commit.

### 2.36 ACE-Step on the graphics card: the planner, the DiT, the VAE, the encoders (`929ea3c1`, `e903d6a0`, `47d8dd3a`; pushed and live 2026-11-22; the encoders built 2026-11-23)

With `VK=1` and `COLI_VULKAN=1` every stage of a song but the tokenizer and two small projections runs on the card, each as the chain's ops ([acestep.md](acestep.md), "On the card", "The DiT on the card", "The VAE on the card").
`c/acestep_vk.h` opens the device for all of them. Each stage is held to upstream by the oracle its CPU path is held to, each fails back to the CPU (the planner reruns the whole generation, the DiT and VAE a step or
a window) and each has an off switch and a fault injection for its test.

| Stage | File | Before (CPU) | On the 5090 | Held to upstream | Switch |
|---|---|---|---|---|---|
| Planner | `acestep_lm_vk.h` | 0.13 s a token unguided (0.22 guided), phase 1 22 s | 0.01 s a token, phase 1 2 s | the 7 + 4 real cases identical, logits 1.9e-5 | `COLI_VK_LM=0` |
| DiT | `acestep_dit_vk.h` | 1.5 s a step | 0.1 s a step; the base's 32 guided steps 5.7 s | 11 turbo + 19 base real cases; one limit widened 5x (the 40-step guided latents, 1.9e-4) | `COLI_VK_DIT=0` |
| VAE | `acestep_vae_vk.h` | 1.5 s per 256-frame window; 31 s for 2 minutes | 0.1 s; 1.7 s for 2 minutes | all 11 `--vae-ref` cases, 3 to 6e-6 (limit 2e-4) | `COLI_VK_VAE=0` |
| Text and condition encoders (the text encoder, the lyric and timbre encoders) | `acestep_enc_vk.h` | 0.4 s + 0.65 s + 0.13 s a song | about 1.1 s less a song (1.83 s to 0.73 s warm) | `--text-ref` 2.1e-6 (CPU 1.7e-6); 49 of 49 captured generations (`encoder_hidden` 2.0 to 2.6e-6) | `COLI_VK_ENC=0` |

Through the live router: a 10 s song 2.8 s warm (4.4 s before the VAE moved), a 2-minute song 18.7 s (10.4 s from the command line; 39.4 s with the VAE still on the CPU), an 8 s planned clip 11.4 s and an 8 s clip on the base DiT 12.0 s (each includes loading the planner or the base DiT). The card holds the planner (3.7 GB), the turbo DiT (4.4 GB), the base DiT when a request names it (4.8 GB) and the VAE (0.33 GB), plus about 1.1 GB of activations a decode window. The
shader `chain_codec.comp` gained two modes for the VAE (a symmetric convolution's im2col and this decoder's transposed-convolution gather-add); the TTS codec that shares it still answers.
Tests: `test_acestep_planner_vk.py` (4), `test_acestep_dit_vk.py` (6), `test_acestep_vae_vk.py` (5), `test_acestep_enc_vk.py` (5), skipped without a `VK=1` build and a device; each pins the other stages to the CPU so a song compares byte for byte or
within a few 1e-5.

With the encoders on the card (2026-11-23) a 10 s song takes **0.73 s** in a warm engine (1.83 s with them on the CPU; the first request, which loads the models and uploads the weights, 8.2 s), at a cost of 1.0 GB of the card for the text
encoder and 1.3 GB for each DiT's lyric and timbre encoders. Still on the CPU: the tokenizer, the embedding tables, the patch embedding and the DiT's output projection (all small).

### 2.37 ACE-Step's sampler options: Heun, the SDE step, the velocity clamp and smoothing (2026-11-23; pushed and live)

Upstream's four off-by-default sampler options, for every DiT: `sampler_mode` (`heun`), `infer_method` (`sde`), `velocity_norm_threshold`, `velocity_ema_factor` (`docs/acestep.md`, "The sampler options").

- Engine: the step loop in `ace_generate` (`acestep_gen.h`) takes them, `acd_dcw_after` split out of the sampler step (`acestep_dit.h`), `GEN` fields `sampler`, `infer`, `vnorm`, `vema`, `acestep --sampler/--sde/--vnorm/--vema`, `READY` says
  `sampler`, the answer `sampler`. Around it: the gateway's four fields (any DiT; refused when the engine does not announce them), `coli music --sampler/--sde/--velocity-norm/--velocity-ema`, the stub engine, `docs/api.md`.
- Replicated as upstream does it, strange as it is: a guided DiT's SDE noises to the level 1 - (i + 1) / steps and not the schedule's; Heun with the SDE runs the SDE; the turbo's last step goes straight to the clean sample whatever the method.
- Checked against upstream's handler: 12 turbo cases (1e-4 of the norm and better) and 14 base cases (the CPU; 11 of them on the card too); the guided DiT's are held to wider limits (`GEN_AMP_*`) because upstream's own answer moves more than the engine's difference from it
  when its input noise is nudged by 1e-6 (the loops amplify rounding: measured, in the docs). 30 of 30 mutants caught (`tools/mutate_acestep_sampler.py`); `tests/test_acestep_sampler.py` (13) and `tests/test_acestep_sampler_mutants.py` (4).
- Cost: Heun is twice the evaluations a step (the corrector), the others cost what Euler does.
- The dashboard's Music composer has them (when `/v1/models` says `audio.sampler`, which the gateway takes from the engine's `READY`): a Sampler chip (Euler, Heun, SDE) and two fields, the velocity cap (0 to 100) and its smoothing (0 to 1), empty for off; the song's line says what ran.
- Not done: flow-edit (a sampler overlay upstream has).

### 2.38 ACE-Step's flow-edit: a clip edited toward a new caption and lyrics (2026-11-23; the engine and the API pushed and live, the cover variant and the dashboard's Edit mode of 2026-11-24 pushed and live)

Upstream's overlay on text to music (`flow_edit_morph`): the clip's latents moved along the difference of the DiT's answers under the source and the target prompt over a window of the schedule (`docs/acestep.md`, "Flow-edit").

- Engine: `acg_flow_edit` in `acestep_gen.h` (the paired trajectories, a guidance momentum each, the averaged draws, the switch to the target alone, the clamp and smoothing), the source prompt's condition in `ace_generate`, `AceRequest.morph`/`edit_*`, `GEN` fields
  `morph`, `edit_caption`, `edit_lyrics`, `n_min`, `n_max`, `n_avg`, `READY` says `flow_edit`, the answer `flow_edit`; `acestep --edit CLIP --edit-caption ... --n-min --n-max --n-avg`. Around it: the gateway's `flow_edit_*` fields (refused when the engine does not announce
  it, and with Heun, the SDE, ADG or the planner), `audio.flow_edit` in `/v1/models`, `coli music --edit CLIP --edit-caption ...`, the stub engine, `docs/api.md`.
- Checked against upstream's handler: 9 cases (2 turbo, 7 base: the window, two draws, no guidance, an interval, the clamp and smoothing, lyrics), the final latents to 1.5e-5 to 1.6e-4 of their norm and the audio to 1e-5 to 2.7e-4, on the CPU, two of them on the card
  too, with no tolerance widened. MUTANTS mutants caught (`tools/mutate_acestep_flowedit.py`); `tests/test_acestep_flowedit.py` (19) and `tests/test_acestep_flowedit_mutants.py` (4).
- Cost: a guided DiT's step is four evaluations (two prompts, each with its null condition) times `n_avg`; the turbo's two.
- 2026-11-24: the cover variant (`task` cover with `flow_edit_morph`; `acestep --edit-cover`, `coli music --edit-cover`; `READY` says `flow_edit_cover`, `/v1/models` `audio.flow_edit_cover`), held to upstream on `s_fe_cover`, `b_fe_cover` and `b_fe_cover_lyrics`
  with nothing widened, 3 more mutants caught; and the dashboard's Edit mode (clip, what it is now, its lyrics, the window, the averages, "Keep the structure"). Not built: `cover-nofsq` (no such task here). Live since 2026-11-24 (VK `acestep.exe` rebuilt, `web/dist` rebuilt, router restarted): a cover flow-edit of a 10 s clip through the gateway took 8.1 s warm and `/v1/models` says `flow_edit_cover`. The Edit mode's layout has not been looked at in a browser.
- Also 2026-11-23, with it: a cover's `audio_cover_strength` of 0 is allowed (the prompt leads from the first step, as upstream's `int(steps * 0)`); the engine read a given 0 as "not given" before (`cover_zero` in `AceRequest`), held to upstream on `cover_zero` (turbo) and `b_cover_zero` (base).

### 2.39 A chat model gets the card back (2026-11-24; pushed (`5b14720c`) and live)

- **The gap** (named in 3.4): a chat model that started on the CPU because the card was full, or that gave the card back to another model
  (Qwen3-Coder: about 3 tokens a second there, 18 on the card), stayed on the CPU until the idle timer unloaded it, half an hour by default,
  even when the card had been free for a long time.
- **`Pool.promote`** now also takes `text` models (`PROMOTE_CHAT_MODALITIES`): idle 5 minutes (`PROMOTE_CHAT_MIN_IDLE`; a quick model still 20 s),
  running a minute, a measured or guessed reload of at most 120 s (`PROMOTE_CHAT_MAX_RELOAD_S`), and the card must have its size with a quarter
  more. A model that gave the card back (`demoted`) qualifies without the "card was why" decision. It is stopped, loads on the card on the next
  request, and loses its conversation cache: that is the price, and why it waits longer.
- **Two guards the small models did not need**: a model stopped for the card holds its room until it loads or 15 minutes pass
  (`_promised`), so two models are not stopped for one free card; and a model whose start on the card failed lately (`fallbacks`) is left on the
  CPU, where its next start would go anyway. Quick models are taken before chat models, then the longest idle.
- `COLI_CARD_PROMOTE_CHAT=0` turns off the chat part; `COLI_CARD_PROMOTE=0` the whole thing. `/health`: `router.card_promote.chat_stops`, and
  `last.chat`.
- **Tests**: `tests/test_router_promote.py` has 20 (8 new: the long idle, the switch, a slow reload, a demoted model getting the card,
  a demoted model while the card is full, pinned and failed starts, two models for one card, the promise ending on load and by time);
  9 mutations of the new rules each break at least one. The 200 other router tests and the 41 GPU tests pass.
- Not built: putting the card back to a model without a stop (the engine would build the card tier again while running, which means the shared
  `vk_tier.c`; not worth the risk), and demoting engines other than `qwen36`.

### 2.40 Progress of a tool call being written (2026-11-24; pushed (`1f2f7108`) and live)

- **The gap**: `openai_server.py` holds a tool call back and parses it from the whole reply after generation, so a long call (a big
  `write_file`) showed an editor nothing for minutes (only the empty keepalive every 10 s). The roadmap of the VS Code extension listed it as
  "Colibri returns tool calls only after generation finishes".
- **What it does**: for a client that sends `X-Colibri-Progress: 1` on a streamed chat request with tools, `ToolProgress` writes an SSE comment
  (`: colibri-tool {"chars":N,"name":"write_file"}`) at most once a second while the call is written (`COLI_TOOL_PROGRESS_GAP`); `name` comes from
  parsing what has been written the way the final parse does, and is `null` while that fails. A comment is ignored by every SSE parser that does not
  look for it: no JSON event, the `tool_calls` at the end are the authoritative parse as before, and a client without the header gets the stream
  unchanged. Not for the Kimi side channel.
- **Tests**: `c/tests/test_tool_progress.py` (9): the helper with a clock of its own (the first report at once, the gap, no name when the parse
  fails, the last call named, the reply joined only when a report goes out) and the real gateway as a subprocess against a mock engine (a `.cmd`
  shim on Windows, so it runs here): comments with growing `chars` and the name, the stream otherwise as ever, no comment without the header or
  with a value other than `1`, none when no call is written or no tools are sent. 9 mutations of the change each broke a test. The 492 other
  gateway unit tests (`test_openai_server`, `test_anthropic_messages`) pass.
- **Live check** (2026-11-25, through the router with Gemma 4 E2B asked to write a file with a 25-line list): 5 comments, `chars` 12 to 1488, the stream still ended with `tool_calls`. `name` stayed `null` for the whole call: Gemma's `call:name{...}` form does not parse until it is closed.
- **Not done**: streaming the call's arguments as OpenAI-style `tool_calls` deltas (the arguments would have to extend what was sent and the final
  parse is the authority); the dashboard does not show it. Deploying it is a restart of the router (a change to `openai_server.py` only).

### 2.41 Upstream batch 1: the Responses API, for Codex (branch `upstream-picks`, 2026-11-25; pushed (`37dfdb44`) and live)

First batch of [upstream-triage.md](upstream-triage.md). Upstream colibri (JustVugg/colibri, tip `e479104a`) has a translator from the OpenAI
Responses API to chat completions, which is all Codex speaks; the fork's `coli launch` had left Codex out for want of it (C1).

- **Taken**: `ui/responses_shim.py` as `c/responses_shim.py` (447 lines of standard library; one change: the stream is chunked only for an HTTP/1.1
  handler, since the router is HTTP/1.0 and a strict client such as Codex's would read chunk sizes as event text) and upstream's five tests
  (`test_responses_disconnect`, `_incomplete`, `_reasoning`, `_tool_choice`, `_upstream_failure`; 39 tests, the disconnect ones against a real gateway),
  with their paths and import paths adapted. They all pass on Windows.
- **Wired in**: `RouterHandler.responses_api` (`c/router.py`): `POST /v1/responses` after the host, cross-site and key checks, then the shim against
  the router's own port, so the chat request it makes is routed, loaded, queued and logged like any other; the shim passes on `Authorization`,
  `x-api-key` and `X-Colibri-Tags`. (A first version named the method `responses`, which shadows the HTTP server's table of status phrases and broke every
  reply: the tests found it at once.) A single `coli serve` gateway does not serve it.
- **`coli launch codex`**: a provider on Codex's command line (`-c model_providers.colibri={...wire_api="responses"}`), the key in `COLIBRI_API_KEY`, no
  file of Codex's touched; refused with the reason against a gateway that is not a router. The command line is from upstream's launcher.
- **Tests added**: `test_router_responses.py` (8: a streamed response as the raw body of an HTTP/1.0 answer, the JSON form, a function call, the key
  and `x-api-key`, tags forwarded, the host check, a bad body and an unknown model, the chat endpoint unchanged; the router test's fake worker has a
  `FAKE_CHAT` mode for it), `test_responses_framing.py` (2: chunks for HTTP/1.1, the raw stream for HTTP/1.0), and 3 for `coli launch codex`.
  18 deliberate breakages of the new code were each caught, bar one that cannot behave differently. The full router suite (208) and the docs and
  launch tests (34) pass.
- **Live check** (2026-11-25, Gemma 4 E2B through the router): no key is a 401; non-streaming gives `response`/`completed` with the text and usage; streaming arrives as the raw HTTP/1.0 body (`Connection: close`, no `Transfer-Encoding`) with the whole event sequence from `response.created` to `response.completed`.
- **Not done**: a real Codex run (Codex is not installed here); `/v1/responses` on the standalone gateway; the `ui/` page and `agents.py` of upstream (not
  wanted).

### 2.49 The router runs tools itself: fetch, files, git (idea I13, branch `main`, 2026-11-26; pushed (fork 537cf54a) and DEPLOYED 2026-11-26: router restarted, web/dist rebuilt, certifi installed for C:\Python314; no folder or web access granted yet)

- **Decided with the user** (they asked for server-side endpoints instead of MCP, after the MCP trial of 2.48 showed nothing needed fixing but the dashboard could not use it):
  endpoints a client can call, and a loop the router can run; reads, and writes behind an approval; limited by a policy file on the router's PC (first built so that no API route could change it; the same day the user asked for one, see the end of this section).
  This reverses 2.48's "the router never runs anything" for these tools only, and they are **off until `coli tools allow|web`**. [builtin-tools.md](builtin-tools.md)
- **`c/tools_policy.py`:** the policy file (folders with a write flag, `web`, `allowSecrets`, `approvalSeconds`, `disabled`) and `resolve`, the check every path goes
  through (links, junctions and `..` resolved first; network, device and stream paths refused before anything touches them).
- **`c/web_fetch.py`:** the fetch: every address a name resolves to must be public, connected to by that address, redirects checked by hand, 2 MB, 30 s, HTML to text.
- **`c/builtin_tools.py`:** thirteen tools (web 1, files 3, git 5, write 4), `BuiltinBox` with the face of `mcp_agent.ToolBox`; git run with no shell, pager,
  prompts, `GIT_*`, fsmonitor, external diff or hooks, output and time capped, and stopped with its children.
- **`c/tools_loop.py`:** `colibri_tools` on chat completions: the loop over the router's own loopback with the caller's key and tags, streamed events, the approvals.
  **`c/router.py`:** `GET /v1/tools`, `POST /v1/tools/NAME` (409 `confirmation_required` unless `confirm`), `GET` and `POST /v1/tools/pending`; the request log keeps
  tool, target and outcome, never contents. **`coli tools allow | deny | web`**, and a "built in" section in `coli tools`.
- **Measured:** all thirteen definitions cost 1,621 tokens (Qwen3-Coder) / 935 (Gemma 4); the MCP git and fetch servers' 15 tools 2,964 / 1,695.
- **Checked:** 158 new tests, 49 of 49 mutants caught (8 survived the first pass and got tests), and a real model through the new loop (approved and declined
  writes, an outside path refused, a git question answered). Found by that run: a search by file name was missing; `certifi` is used when present because this PC's
  Python could not verify `example.com`.
- **The policy from the clients (2026-11-26, pushed (fork 3e8f26a1) and DEPLOYED the same day; extension 0.30.0 vsix built, not installed):** `POST /v1/tools/policy` (`allow` with `write`, `deny`, `web`), the same edits as `coli tools allow|deny|web`,
  for the dashboard's Settings ("Tools access": list, add, read-only/write, remove, web) and the extension (0.30.0 commands to allow, stop allowing, switch web). The user
  decided it should have **no limit beyond the key** (I had proposed router-PC only), so any key holder can widen the policy (THREAT_MODEL.md says so now).
  Not a tool, so no model calls it; `files_write` / `files_edit` refuse the policy file itself; a deny of a folder not in the list leaves the file untouched.
- **Clients (pushed; the dashboard is live, extension 0.29.0 vsix built, not installed):** the dashboard (Tools switch, call and approval cards; 374 web tests) and the extension 0.29.0
  (`colibri-router__<tool>`; 410 unit and 47 host tests, 22 of 22 mutants). One known gap: an extension `WebFetch(domain:...)` deny rule does not cover the router's `web_fetch`.

### 2.48 The models use MCP tools: `coli tools` and `coli chat --mcp` (idea I10, branch `main`, 2026-11-26)

- **Decided with the user:** each client runs its own tool loop on its own machine; the router only keeps one shared list of MCP servers. A router
  that ran tools for any request would let whoever holds its API key make the model run commands on this PC. [mcp-client.md](mcp-client.md)
- **`c/mcp_registry.py`:** the list (`mcp-servers.json`, Claude's `.mcp.json` shape), checked on every write; a secret must be a `${NAME}` reference
  (env, headers, URL query, arguments), expanded from the client's own environment; the digest of what a server runs; the client's own trust record.
  **`c/router.py`:** `GET /v1/mcp/servers`, `POST /v1/mcp/servers` and `/delete`; a write from another machine is refused (`COLI_MCP_REMOTE_EDIT=1`).
- **`c/mcp_client.py`:** a stdlib MCP client: stdio and Streamable HTTP, paging, timeouts with `notifications/cancelled`, a server's stderr kept so a
  server that cannot start says why, a server's own requests answered (`ping`) or refused.
- **`c/mcp_agent.py`:** the toolbox (servers opened after approval, tools named `<server>__<tool>`, include/exclude filters) and the loop (read-only
  tools run, others ask, refusals and errors are results, results cut in the middle with the cut said, a round limit, Ctrl-C leaves every call answered).
- **`c/mcp_cli.py`, `coli tools`, `coli chat --mcp`, `/tools`:** add, list, remove, enable, disable, test, trust; the terminal's questions. `coli chat`
  against a router now picks `--model NAME` when it names a listed model, else the first that chats (it took the first listed: the music model).
- **Checked:** 105 tests (`test_mcp_registry`, `test_mcp_client`, `test_mcp_agent`, `test_mcp_chat`), and the real thing: `coli chat --mcp` on the live
  gateway: Gemma 4 E4B called a tool; Gemma 4 26B-A4B with the official filesystem server listed, read and answered, and had a write declined. The extension reads the list too since 0.28.0 (I12, below). Not built: the dashboard, `coli run --mcp`.
- **The extension side (idea I12, extension 0.28.0, 2026-11-26; built, vsix not installed):** `src/routerServers.ts` (a digest byte for byte `mcp_registry.digest`,
  `${NAME}` references, the plan), `RouterApi.mcpServers()`, `McpManager` with the router as a second source (started in parallel, approvals kept in VS Code's
  storage, `colibri.routerMcpServers`), **Colibri: Review MCP Servers from the Router**, the menu's approve and revoke. 24 new tests (8 in a real VS Code with a real
  MCP server), 25 of 25 mutants caught. Extension repo, not yet pushed.

### 2.49 Z-Image's VAE on the device (`main`, 2026-12-03; pushed (fork `15b46944`) and deployed 2026-12-03)

- **`zimage_vae_vk.h`**: the decoder half of `flux2_vae_vk.h` for Z-Image's 16-channel Flux VAE (no post-quant convolution, no batch-norm latents), run when the transformer's chain
  does; `ZIMAGE_VAE_CPU=1` and any failure keep the CPU decode. `zimage.c`'s convolution weights and taps now use FLUX.2's (kx, ky, channel) order (the device's GEMM reads the same
  copy), which changes the CPU decoder's sums at rounding level only. 1024x1024: decode 10.9 s on the CPU, 2.4 s on the device (the mid attention stays on the CPU),
  the picture 96 dB from the CPU decoder's; a 1024x1024 picture is now 17.7 s of denoising and 2.4 s of decode (zimage.md's table).
- **Held**: the tiny oracle's VAE stage on the card agrees with diffusers to 7e-7 (the CPU: 8e-7), the 12 serve tests pass with and without a card, 11 mutations of the device
  decoder caught (the shift, a mid resnet, the mid attention, a shortcut, the SiLU of the last norm, a bias, an up block's resnets, the upsample, the groups, the shortcut's bias,
  the channel order).

### 2.64 Z-Image's time shift (`main`, 2026-12-05; pushed (fork `9d157eee`) and deployed: `zimage.exe` rebuilt in the live clone (backup `.prev-shift`), `web/dist` rebuilt (backup `web/dist.prev-shift`), router restarted; through the router the default and `shift: 3` give the same PNG byte for byte, `shift: 6` another, `shift: 11` a 400; the listing carries `image.shift` once the model has run)

- **Why**: the model's own demo (the Tongyi-MAI Space) has a "Time Shift" slider, 1.0 to 10.0, default 3.0, which is `FlowMatchEulerDiscreteScheduler(shift=...)`. colibrì read the value from the checkpoint's `scheduler_config.json` (3) and offered no way to change it.
- **`zimage.c`**: `engine_sample` and `engine_generate` take a `shift` (0: the checkpoint's); `check_shift` holds a request to 1 to 10 (`SHIFT_MIN`, `SHIFT_MAX`); `GEN {"shift": X}` and `zimage --shift X`; READY gains `"shift": {"default": 3, "min": 1, "max": 10}` and the IMAGE header the value used. The oracle is untouched.
- **`image_engine.py`**: `generate(shift=)`, `check_shift` (the range from READY; a model whose READY has no `shift` refuses the field with the reason; a bool, a string, NaN and infinity are refused), `image_request` returns it, the IMAGE result carries it. **`openai_server.py`**: both generate calls pass it, `/v1/models` has `image.shift` for a model that has one,
  `colibri.shift` is in the answer, `media_meta.image_record` records it. **`coli`**: `--shift` for `run` and `chat` (the music flag shares the name), `/shift X|default` in the image chat (offered only when the model has one), both backends. **`tools/qwenimage_stub.py`**: `QWENIMAGE_STUB_SHIFT=1`.
- **The dashboard**: `ModelInfo.imageShift`, `shiftToSend` (nothing for a model without a shift, the model's own value, or an untouched control), a Time shift chip beside the steps (only for such a model; typed values are rounded to a tenth and held in range, an empty field or the model's own is no shift, a cross resets), the value kept in `localStorage`, carried by "New seed" and retry,
  shown on the picture's line, refilled from a saved picture's settings. English and Italian strings (the other languages fall back to English for the whole image UI).
- **Held**: the engine driver (`zi_shift.py`, 25 checks on the real model: READY, the header, **shift 3 is bit for bit the default and the default is bit for bit the engine live before this change**, other values draw other pictures, the engine's own sigma schedule matches the formula computed in Python at 1, 5, 10, 2.5 and for 4 steps, eight refusals and the engine usable after); the real engine on the tiny model (`tests/test_zimage_engine_serve.py`, 13);
  `tests/test_image_shift.py` (21: the rules, the client, the gateway plain and streamed, the listing, the saved file, a model without a shift, `coli run --shift`, `/shift`, an attached chat); 10 web unit tests, `tests/image_shift_ui.py` (20 checks in Edge, both themes looked at; it found a field that kept showing the old value for a frame after the reset); **mutants of the shift code caught: the engine 10 of 10, the Python layers 14 of 14 (a fifteenth, the NaN test, was equivalent: the range check already refuses it, so the redundant test was removed), the web logic 14 of 14, the control and the App 9 of 9 (one survived at first because my own check of the Qwen model ran before the page had left chat mode: it now waits, and catches it)**
- **Not done**: shift for Qwen-Image (its schedule is dynamic: `use_dynamic_shifting`, the engine refuses a config that has it), per-model memory of the value (one value is kept, and ignored by a model with no shift), translations beyond Italian.

### 2.63 Qwen-Image's vision-tower mergers on the chain (`main`, 2026-12-05; pushed (fork `06624797`) and deployed: `qwenimage.exe` and `vk_chain.o` rebuilt in the live clone (backups `.prev-merge`), the new `chain_enc.spv` came with the pull, router restarted; through the router a warm 768x768 edit 5.8 s, its encode 1.73 s; JoyCaption and the ASR encoder, which share the shader, checked)

- **`chain_enc.comp` mode 0 (LayerNorm)** now holds `NK = 18` values a thread (256 threads: rows up to **4608**, 4096 before); `vkc_enc_norm` accepts `D <= 4608` (4609 is refused). The deepstack mergers normalise four 1152-wide patches at once. Every other user of the op (Laya, GLiNER2.5 Decide, JoyCaption's SigLIP, the ASR encoder, FLUX.2) runs the same arithmetic with two more values a thread that nothing fills.
- **`qvt_merge_dev`** (`qwenimage_chain.h`): merger j on the tower's own `x`: n patches are in merge-block order, so four adjacent patches are already one row of `W = 4 hidden` values (no copy); LayerNorm (the deepstack form over `W`; the final merger normalises each patch over `hidden` first), fc1, the exact GELU (`VKC_ENC_ACT_GELU`),
  fc2, each merger's rows in `mdv` and one copy down. The mergers' norm weights and the four biases are in the tower's parameter buffer after the patch bias (`qvt_moff`: regular for the deepstack mergers, the final one last), the eight matrices (bf16, 320 MB) go up with the others. The deepstack merger runs in the frame right after its block. A matrix the device refuses, a norm wider than 4608 or `COLI_VK_QI_VIT_MERGE=cpu`
  keeps the old path (taps down, mergers on the CPU).
- **Measured** (RTX 5090, warm, a 768x768 edit of a 1024 picture): the vision tower **0.55 s to 0.41 s** (the mergers' share: 6 to 10 ms after the device's frame, against about 140 ms on a quiet CPU; 293 ms measured once under load), a warm edit 6.0 s to 5.85 s. Against the CPU's tower: tokens 7.1e-6 relative, deepstack 4.6e-6 (the tower alone was 7e-6 before); the tiny two-picture oracle 5.5e-7.
  An edit's picture against the CPU-mergers one: at most 7 of 255, 63.2 dB, 7.5% of the pixels (rounding through 8 denoising steps); each path repeats bit for bit.
- **Held**: `test_vk_chain` (new `test_enc_norm`: widths 768, 1152, 4096, 4097, 4608 with and without a bias, the residual form written back, and the refusal at 4609); the tiny whole-edit oracle with `COLI_VK_QI_VIT_CHECK=1`; **19 of 19 (and 4 of 4 of the norm shader's) mutants of the merger code caught** (the norm's rows and width, the offsets and the two biases, the activation, the output rows and the block each merger writes, fc1 and fc2 swapped, the wrong merger's matrices, the upload of the norm and the bias, the downloaded rows, the tap's block, the final merger not run).
- **Honest size**: 0.14 s of a 5.9 s edit (2.4%). The edit is now 3.25 s of denoising, 1.9 s of encode (0.41 s the tower, 0.19 s the text encoder, 0.19 s the VAE encoder, 1.03 s the reference prefix) and 0.56 s of decode.

### 2.62 `coli run --tools` (`main`, 2026-12-05; pushed (fork `f36143d6`) and deployed: live clone fast-forwarded, no build or restart; tried from the live clone with a throwaway key, removed after)

- **`router_tools_cli.run` / `stream_turn`** and **`run_tools`** in `c/coli`: `coli run --tools [GROUPS] [--attach URL] [--api-key K] "question"` asks a running router (no engine starts; the other `coli run`s are untouched) with `colibri_tools` and a streamed, single-message request.
  The answer (the text after the last tool call) is written to stdout when the turn ends; the model's words before a tool, each call, the questions and the probe lines go to stderr. Exit 0, 1 (refused, unreachable, nothing on, no words, no router), 130 (Ctrl-C).
- **`split_spec`**: `--tools` takes an optional value, which swallowed the question (`--tools "what changed?"`). The value is the groups when every name is a tool or group, or when it is a lowercase comma list with no spaces (so `web,gitt` is refused as a typo, not asked); otherwise it is the start of the question.
- **Held**: 19 tests in `tests/test_run_router_tools.py` (the real command against the scripted router of 2.61; stdout and stderr captured apart; the question piped, taken by `--tools`, or missing; groups; nothing on; refused; no router; a stream with no words; the questions of a terminal; `split_spec`),
  **11 of 11 mutants caught** (the trace on stdout, the text before a tool left in the answer or written to stdout, the answer on stderr, an empty or refused answer counted a success, `split_spec` always or never the groups, the events ignored, the question lost, `--attach` ignored); the first pass missed two
  (a pattern that did not match, and an empty answer that no scripted prompt could produce: the scripted router now has a silent prompt). The 17 tests of 2.61 still pass. Live, on the router, with a throwaway key of its own (files only, removed after): stdout `100`, the call and the key line on stderr.
- **Not done**: `--tools-yes`, a `--json` output, the answer streamed as it arrives (it cannot be known which text is the last until the turn ends).

### 2.61 `coli chat --tools` (`main`, 2026-12-05; pushed (fork `1e60f746`) and deployed: nothing to build, `coli` is the script; tried from the live clone with a throwaway key of its own, removed after)

- **`c/router_tools_cli.py`** (new): `open_session(spec, api, C)` reads `GET /v1/tools` and decides what to send (`true`, or the named groups and tools; refuses unknown names, drops and says what is off at the router, says when nothing is on, when the server has no tools (404) and when the key may not list them (401, 403));
  `show_event` prints the router's events; `ask` asks about a tool that changes something (**no terminal, end of input and Ctrl-C are a no**); `answer` posts to `/v1/tools/pending`; `list_session` is `/tools`.
- **`c/coli`**: `chat --tools [GROUPS]`; `chat_stream_round` takes `colibri_tools`, `on_event` and `state` (the router's events arrive as chunks with a `colibri` object and an empty `choices`; the markdown stream is closed and reopened around each, and the text after the last tool call is kept for the history);
  `chat_router_tools_turn`; `--tools` with `--mcp` is refused (exit 1: the router refuses `tools` and `colibri_tools` together). `--think` and the thinking default are unchanged.
- **Held**: 16 tests (`tests/test_chat_router_tools.py`: the real command against a scripted router that streams the events and waits for the approval answer; the questions and the answer called directly), **11 of 11 mutants caught** (a typed `y` ignored, no terminal means yes, end of input means yes, `always` not kept, an approval never answered, `allow` dropped, a wrong id,
  the groups ignored, unknown names accepted, the pre-tool text kept in the history, `colibri_tools` not sent). Live, on the router, with a throwaway key of its own that may use only `files` (removed after): Gemma 4 E2B called `files_list` on an allowed folder and answered; `/tools` listed the three file tools; the key was refused a write tool and the approval route.
  A list of the policy's folders was never printed, and the small model's count (100) was not checked against the listing.
- **Not done**: a `--tools-yes`, as `--mcp-yes` exists (a model that can change files without asking is what the approval is for), a picker for the groups while the chat runs (`coli run --tools` is 2.62).

### 2.60 The dashboard's tool-group picker (`main`, 2026-12-05; pushed (fork `ee7eddf3`) and deployed: `web/dist` rebuilt in the live clone (backup `web/dist.prev-groups`); the router serves it, no restart)

- **`lib/toolGroups.ts`**: `enabledGroups(listing)` (the groups with a tool the router has on, in the docs' order: web, files, git, write), `toolsRequest(listing, off)` (`true` with every enabled group ticked, the ticked groups when some are off, nothing when none is), `toggleGroup` (the last ticked group cannot be turned off). What is kept in `localStorage` (`colibri.toolsOff`) is the groups turned **off**, so a group the router adds later starts on and a stored off for a group that is not offered costs nothing. `streamChat`'s `tools` is `boolean | string[]`, sent as `colibri_tools`.
- **The chat**: with the Tools switch on and more than one group on, a chip for each (`aria-pressed`, the Tools chip's look); six languages. The router already took group names (`builtin_tools.pick`), so nothing changed on its side. A scoped key's listing (2.59) has only what it may use, so the chips follow.
- **Held**: 14 new tests (the logic, the request body, the six languages), 462 web tests, `tools_groups_ui.py` (17 checks in Edge against a fixture router: off sends nothing, all sends true, fewer sends the list, a reload keeps it, the last group stays, one group has no picker, a stored off for a group that is not offered changes nothing), both themes looked at.
- **Also** (the test fixture): `test_router.UnloadTest.test_a_model_that_is_answering_goes_when_it_has_finished` failed on this machine since before 2.59. The fake models pointed at the system temp folder and `GET /v1/models/installed` looks inside a model's folder (one level of sub-folders) the first time it is asked: 1.4 s with a large temp folder, so the test's first status call waited for the slow request and saw the worker already stopped. They now share an empty private folder; 372 tests of the suites that use it pass. Not a router bug.
- **Note** (the shell): in a shell whose working directory has a lowercase drive letter (`d:`), `vitest` fails every suite with `Cannot read properties of undefined (reading 'config')`; from `D:` it runs. Nothing in the code.

### 2.59 Keys of their own for the router (`main`, 2026-12-05; pushed (fork `7ff655c3`) and deployed: `web/dist` rebuilt in the live clone (backup `web/dist.prev-keys`), router restarted; a throwaway key made, tried and removed on the live router)

- **`c/api_keys.py`**: `api-keys.json` (setup folder, `COLI_API_KEYS`): name, SHA-256 of the key, tools. `add` (a `coli-` key of 256 random bits, shown once), `remove`, `find` (every hash compared with `hmac.compare_digest`),
  `check_tools` (group names `web`, `files`, `git` and read-only tool names; **`write` and its four tools are refused**), `restrict(policy, entry)` (the policy with every tool the key may not use added to `disabled`, so the listing, a direct
  call and `colibri_tools` need no check of their own). Read each request, cached by modification time, size and file id; a file that is not valid matches no key and is reported.
- **`router.py`**: `_authed` knows the router's key and a key of its own (`self.scoped`); `scoped_allows(method, path)` is the whole of what a key of its own reaches (the compute routes, `/v1/responses`, `GET /v1/models` and a model's own object,
  `GET /v1/audio/voices`, `GET /v1/tools`, `POST /v1/tools/NAME` except `policy` and `pending`), everything else a 403 by default; `/profile` and `/experts` answer it the empty shape. `tools_policy()` and `tools_list` narrow the policy for it
  (the listing shows what it may use, not where the folders are). `GET /v1/keys`, `POST /v1/keys`, `POST /v1/keys/delete` (the router's own key only); the request log gets `key` for a request made with one. `tools_loop` says "or the API key in use is not given them" when nothing is on.
- **`coli key`** (`keys_cli.py`): `add NAME [--tools web,git]`, `list`, `remove NAME`; the file directly on the router's PC, the API with `--host`.
- **The dashboard** (`ApiKeys.tsx`, `lib/keys.ts`, Settings, System): the keys with what each may use, a form (name, Web / Files / Git), the key shown once with Copy, Remove behind a question; six languages; hidden for a router without keys and for a page that holds a key of its own.
- **Held**: 16, 22 and 9 tests (Python), 23 web tests, a browser run (`keys_ui.py`); 15 of 15 mutants of the scope rules caught. The first mutation pass left the telemetry rule alive: with no model loaded the router
  answers the empty shape to everyone, so the test now loads a model first (the fake worker's `/profile` says `seq` 7).
- **A red test found on the way, and fixed** (2026-12-05): `test_router.UnloadTest.test_a_model_that_is_answering_goes_when_it_has_finished` failed on this machine on the code before these changes. Cause: the fake models of `test_router.py` pointed at the system temp folder, and `GET /v1/models/installed` looks in a model's folder (one level of sub-folders) the first time it is asked; with a big temp folder that took 1.4 s, so the test's first status call waited for the slow request to finish and saw the worker already stopped (`gone`, not `ready`). Not a router bug (a real model folder is a handful of files). The fake models now share an empty private folder; 372 tests of the suites that use it pass.
- **Not done**: folders, rate limits or a model list per key; a scope for the management routes (a key of its own is never an administrator); tool scopes for the extension's own loop (it uses `GET /v1/tools` with whatever key it holds, and now sees only what that key may use).

### 2.58 The dashboard's JSON chip for captions (`main`, 2026-12-05; pushed (fork `688e6969`) and deployed: `web/dist` rebuilt in the live clone, backup `web/dist.prev-json`, no router restart needed)

- **`CAPTION_JSON_FORMAT`** and **`CAPTION_JSON_PROMPT`** (`web/src/lib/caption.ts`): the schema tried on the real model with a picture (`caption`, `mood`, `tags`, all required: the engine's subset takes no optional properties) and the sentence that names
  the keys (the grammar decides what is allowed, the prompt what the model means to say); `captionPrompt(mode, length, words, json)` appends it. `streamChat` takes `responseFormat` and sends it as `response_format`.
- **`CaptionModes`**: a JSON chip (`aria-pressed`, the tools chip's look, kept in `localStorage` as `colibri.captionJson`); toggling it rewrites the prompt a picked mode wrote. With it on, the dashboard sends `response_format` and **`enable_thinking: false`**
  (the engine answers 400 to a grammar with thinking on). Six locales.
- **Held**: 2 new tests of the prompt and the schema, 1 of the request body (the field is sent only when asked for), 425 web tests passing, `tsc -b` clean. A real request with a picture through the live router, the dashboard's exact body: 21.6 s with the model
  loading, valid JSON with the three keys and nothing else.
- **Seen in a browser** (2026-12-05, after the deploy): `web/tests/caption_ui.py` (new, 15 checks, Edge through `CHROME_PATH`, a fixture gateway that keeps the request): the row only for JoyCaption, the chip off to begin with, the sentence added and
  taken out, the request's schema, thinking off, the picture, the chip remembered across a reload, no `response_format` with it off; screenshots in both themes look right. It showed that a Reasoning chip left on would be
  overridden silently, so the Reasoning chip now shows off and disabled while the JSON chip is on (`caption.jsonThinking`). `features_ui.py` expected 7 Settings pages and the router has 8 since Voices: fixed (not from this change).

### 2.57 The register-blocked int8 GEMM (`main`, 2026-12-05; pushed (fork `b9accc9d`) and deployed: `zimage.exe` and `qwenimage.exe` rebuilt, then `qwen36.exe` and `gemma4.exe` too (backups `.prev-qo`), router restarted; a warm 1024x1024 Z-Image render through the router 6.8 s)

- **`chain_gemm.comp` constant 1 `QO`** (output tiles a subgroup owns; 0 = the old `8 / subgroups`): the 8 subgroups of a 32-wide device are `GO = 8 / QO` output groups x `GT = 8 / GO` token groups, a subgroup
  holds `QO x TT / GT` accumulators. QO = 2 at TT = 4 is a 2 x 2 tile: 4 shared-memory tile loads for 4 multiplies, the old tile's 5 for 4 (3 for 2 at TT = 2). `QO = 0` keeps every index as before (a subgroup past the 8th still idles).
  `vk_chain.c`: `tg_qo()` (default 2 where `coop_sg == 32`, `COLI_VK_CHAIN_GEMM_QO=0|2`, `vkc_gemm_qo`), pipelines cached per (TT, QO). The sums of an output are in the same order, so no result changes.
- **Measured** (RTX 5090): Z-Image 1024x1024 step 0.77 s (TT 2, the 2.56 best) to 0.675 s at QO 2 / TT 4; at QO 2 TT 8 0.94 s (the 8 accumulators and 32 staged x values a lane overflow the registers), QO 2 TT 2 0.76 s.
  Qwen-Image 1024x1024 denoise 6.8 s to 5.8 s (a render 8.0 to 7.0 s warm). Chat prompts (7k tokens, interleaved runs): Gemma 4 26B-A4B 4.88 s both ways, Qwen3-Coder-30B 1.10 to 1.16 s (default) against 1.06 s (QO 2) on all three prompts, twice.
  Pictures of both engines bit for bit those of the old tile (max diff 0) at QO 2 with TT 2, 4 and 8.
- **Held**: `test_vk_chain` runs the int8 and int4 GEMMs at both tiles (QO 0 and 2) over TT 2, 8, 4 and the values that must be ignored, with row counts of one tile, part of one, and past a block (17, 33, 70, 130, 200 rows), on the default and under `COLI_VK_CHAIN_GEMM_QO=0`;
  mutants of the new tile logic (`mut_gemm_qo.py`: token offset, store row, tile stride, group split, tile counts, accumulator index) are caught: 8 of 8, with the baseline passing. The two survivors are equivalent: every subgroup doing all token tiles only repeats the same stores, and one output tile only is the old tile.
- **The engines**: the Z-Image, Qwen-Image and FLUX.2 chains no longer call `vkc_gemm_tt(2)` (2.56): with this tile four is the best. FLUX.2's step is not measured (both models are uninstalled); it takes the same shader.
- **The other engines** (2026-12-05, dev-tree builds, `COLI_VK_CHAIN_GEMM_QO=0` against the default, interleaved, RTX 5090): only JoyCaption gains, 5063-token prompt 13.44 and 13.55 s to 12.96 and 13.06 s (3.5%; an image's few hundred tokens would gain less, so it was not deployed).
  No difference in Qwen3-TTS (decode-bound, 25 ms a frame either way), Qwen3-ASR (encoder 0.31 to 0.33 s, 23 tokens 0.91 to 0.93 s, the same transcript), ACE-Step (denoise 1.8 to 1.9 s, the same audio bit for bit), and the embedding and reranker engines cannot: their weights stay bf16 on
  the card and the tile is the int8/int4 GEMM's. `qwen36.exe` and `gemma4.exe` were rebuilt in the live clone; `joycaption.exe`, `qwen3embed.exe`, `qwen3asr.exe`, `qwen3tts.exe` and `acestep.exe` were left as they were.
- **Windows build note** (`f1e8d4d2`, pushed): `fuzz-rans`, `fuzz-glm53-worker` and `test-asan` need the ASan/UBSan runtime, which MSYS2's mingw gcc does not ship (`cannot find -lubsan`); they now check for it first and stop with a message
  (before, `test-asan` ran `make clean` and then failed at the link). Run them on Linux or in the CI. `tests/test_vk_chain` needs `VK=1` (it says so). `kvs ds hd 1024` in `test_vk_chain` did not fail in six full runs (2026-12-05): its data is seeded, the case's error is exactly 0 each time.
- **Not done**: a 128-input step (half the barriers), and QO = 4 (a 64 x 16 subgroup tile, 5 loads for 4, no better than 2 x 2 on paper).

### 2.56 Where a diffusion step goes, and the int8 GEMM's tile (`main`, 2026-12-04; pushed (fork `d4e610b4`) and deployed 2026-12-04)

- **The profile** (`COLI_VK_CHAIN_PROF=2` now prints from `zic_report` and `qic_report` too, as FLUX.2's did): Z-Image 1024x1024, 16 steps and two decodes, 14.5 s of device time: the tiled int8 GEMM 11.25 s (78%), attention 2.17 s (15%, VAE's included),
  element-wise 0.50, norm 0.33, rope 0.14, copy 0.08. Three shapes are 10.7 s of it (at 4160 rows: 10240x3840 4.5 ms, 3840x3840 1.74 ms, 3840x10240 4.9 ms a call, about 72 TFLOPS: roughly a third of the card's FP16 tensor peak).
  So the denoise is GEMM-bound; the rest is small.
- **`vkc_gemm_tt`** / **`COLI_VK_CHAIN_GEMM_TT`**: the token tiles of `chain_gemm.comp`'s workgroup (pipelines made on first use, the grid follows). The diffusion chains ask for 2 where the subgroups are 32 wide (NVIDIA; others keep 4, unmeasured): a step
  0.86 to 0.77 s (Z-Image, 1024x1024; 0.48 to 0.42 at 768, 0.22 to 0.19 at 512), Qwen-Image 0.97 to 0.85 s, warm renders 9.0 to 8.2 s (Z-Image) and 9.0 to 8.0 s (Qwen-Image); the pictures of both are bit for bit the TT=4 ones (max diff 0).
  Only 2, 4 and 8 are valid: the shader stages x as `64 / XPL` lanes a row in `XPL / 8` groups, XPL = 4 TT, so 1 stages nothing and 3, 5, 6, 7 stage part of each row. **A wrong GEMM that runs in less time**: TT=3 timed 0.60 s a step (30% faster)
  and drew garbage (every pixel different); found because the pictures were compared. `test_vk_chain` now runs the int8 and int4 GEMMs at 2 and 8 tiles, over partial blocks, and at the values that must be ignored (1, 3, 5, 6, 7, 9, -1); it failed on 1 before the
  valid set was cut to 2, 4, 8.
- **The chat engines, measured and left at 4 tiles** (2026-12-05; `COLI_VK_CHAIN_GEMM_TT` on a throwaway `coli serve`, 6-7k-token prompts, max_tokens 1): Gemma 4 E2B 2.51 s at the default and at 2 tiles; the 26B-A4B 4.54-4.66 s at the default, 4.60-4.74 at 2 and 4.63-4.76 at 8 (1-2% slower);
  Qwen3-Coder-30B 1.07 s at the default, at 2 and at 8 once the order of the runs is interleaved (the first measurement's 7-10% was the cold start of whichever setting ran first). So the tile is not what limits their prompts; only the diffusion engines ask for 2.
- **Not done**: a register-blocked GEMM (two output tiles a subgroup, so each A tile loaded from shared memory feeds twice the multiplies; 256 outputs a workgroup) is the next step if this is worth more: five shared-memory tile loads a four
  multiplies is where the kernel sits now. A `MAXQ=1` variant for 32-wide subgroups (no registers held for a second tile) made no difference, the compiler already dropped them.

### 2.55 Z-Image's VAE mid attention on the chain (`main`, 2026-12-04; pushed (fork `a56c6e45`) and deployed 2026-12-04)

- **`chain_attnf.comp` bidirectional mode** (`win = -1` in `vkc_attn_w`'s push constants: every row sees the positions 0..`pos_base`, `pos_base + 1` keys, in place of 0..`pos_base + s`) and `vkc_attn_w`'s handling of it:
  taken only by chain_attnf (position-major float32 K and V, head dim 256 or 512, from `COLI_VK_ATTN_F` rows), else 0 with nothing recorded; a slice of rows keeps `pos_base` (the causal slices add their first row).
  `win < -1` is refused as before; `chain_attnf256.spv` and `chain_attnf512.spv` rebuilt, causal calls unchanged (the Gemma 4 and Qwen3.6 cases of `test_vk_chain` pass as they did).
- **`zvv_attn`** (`zimage_vae_vk.h`): GroupNorm, q/k/v GEMMs (32768 pixels a call) and biases from the attention's f32 matrices (uploaded at setup with the other tensors, their biases in the parameter buffer), the bidirectional
  attention, the output GEMM and the residual add; where it declines (`COLI_VK_ZI_VAEATTN=cpu`, another head dim, under 16 pixels) the old CPU path runs, and a failure sends the decode to the CPU as before.
- **Measured** (RTX 5090, warm 1024x1024): decode 2.16 s to 1.11 s (first 2.6 to 1.49), picture within 1 of 255 of the CPU-attention one (98 to 101 dB); the device against the CPU's attention 3e-7 relative to its change (also at 1536x1536, past the
  32768-pixel GEMM chunk). Held: the tiny oracle on the VK and CPU-only builds, `test_vk_chain` (new `test_attn_bidir`: hd 256 and 512, partial blocks, T off the tile, sliced bytes equal, refusals), 15 of 15 engine mutants caught under the
  `COLI_VK_ZI_VAEATTN_CHECK=3` test mode (scale, biases, matrices, key counts, slice offsets, norm parameters, residual, causal rows) with the no-op baseline surviving. Found on the way: this model's own mid attention is degenerate (the output is the
  same for every pixel to float rounding), so the real-weights check could not see a wrong scale, a missing q bias or a missing key; the test modes `=2` (noise) and `=3` (random weights) exist for that.

### 2.54 Qwen-Image's vision tower and VAE encoder on the chain (`main`, 2026-12-04; pushed (fork `307c96f8`) and deployed 2026-12-04)

- **`qvt_run`** (`qwenimage_chain.h`): the Qwen3-VL vision tower as a device chain modelled on `joycaption_vis.h`: patch matmul, host position embedding and 2-D rotary table, per block `vkc_enc_norm`, the fused qkv matmul + bias
  (`[n][3 hidden]` rows: rope on q at offset 0 and k at `hidden` with row stride `3 hidden`, `vkc_enc_attn` with `kv_row = 3 hidden`), proj, tanh-GELU MLP; tap and final maps come down and the mergers run on the CPU (the
  deepstack norm is 4608 wide, the device norm takes 4096). `qivt_forward` is now `qvt_run` or `qivt_forward_cpu` (unchanged); the engine keeps the tower loaded between edits in serve mode (`engine_edit_prefix`).
- **`qve_encode`** (`qwenimage_vae_vk.h`) and **`chain_vae.comp` mode 2**: the VAE encoder's convolutions and resnets on the decoder's helpers (their parameter buffer swapped to the encoder's for the call), FLUX.2's `vkc_vae_s2`
  taps for the stride-2 convs, the AvgDown3D shortcut as a gather-sum shader mode (`factor_t` and the padded zero frame as in `qive_avgdown_add`); mid attention, quant_conv and the mean/std stay on the CPU.
  `qive_encode` is now `qve_encode` or `qive_encode_cpu` (unchanged).
- **Measured** (RTX 5090, run directly, warm 768x768 edit): vision tower 3.4-4.7 s to 0.55 s, VAE encoder 1.8 s to 0.19 s, the edit 25.7 s (start of the day) to 7.1 s; the all-device edit picture is 68.8 dB from the all-CPU one.
  Held: the tiny whole-edit oracle with the self-checks (`COLI_VK_QI_VIT_CHECK`, `COLI_VK_QI_VAEENC_CHECK`) at 5e-7 and 2.7e-7, the t2i, edit and whole-edit oracles also with streamed blocks, with every device switch off and on the
  CPU-only build, 14 serve tests with and without a card, 29 of 29 mutations (the tower's rotary axes, position embedding, biases, key rotation, attention range, GELU, deepstack slots and timing, norms, residual, scale,
  mergers; the encoder's pooling, factor, stride, head gamma, attention, normalisation, pixel scaling, quant_conv, resnet gamma; the shader mode's zero frame, divisor, column tap and channel fold) caught.

### 2.53 Qwen-Image's text encoder on the chain (`main`, 2026-12-04; pushed (fork `15f2fb28`) and deployed 2026-12-04)

- **`qte_run`** (`qwenimage_chain.h`): the Qwen3-VL language model's 36 layers as one device chain, modelled on `qwen3embed.c`'s: RMSNorm, q/k/v, head norms, RoPE, grouped-query causal attention (`vkc_attn_w`, position-major),
  o, residual, MLP, residual, a submission a layer. M-RoPE: the cos/sin table is built on the host with `te_rope`'s arithmetic from the (frame, row, column) positions; deepstack: each feature is scattered into a
  `[rows][hidden]` table (zero off the picture rows) and added after its layer. `te_forward_mm` is now the embedding rows, then `qte_run` or `te_layers_cpu` (the old loop, unchanged).
- **Weights**: the int8 matrices go up on first use (6.47 GiB, 2.3 s) and stay when 6 GiB remain free after them; otherwise they go up for an input of 256 rows or more (an edit) and come back after it; short render prompts
  then stay on the CPU. Declines (CPU): `COLI_VK_QI_TE=cpu`, the chain off, streamed DiT blocks, too little room, a refused matrix, any failure. The device starts with the DiT's weights, so a first call before that runs on the CPU.
- **Measured** (RTX 5090, run directly): a 608-row edit prompt 6.4 s to 0.23 s (13.4 s to 0.23 s on a busier moment, which hit every CPU stage), a render's encode 1.4 s to 0.09 s, a warm 768x768 edit 18.1 s to 14.9 s.
  Edit picture 65.9 dB from the CPU encoder's (at most 2 of 255); renders 64.0 and 56.8 dB. Held: the whole-edit oracle against diffusers' pipeline (3 cases, two with the device encoder, two pictures and deepstack) at 3.4e-7
  against the CPU's layers (`COLI_VK_QI_TE_CHECK=1`) with the RGBA within 1 of 255; the t2i, edit and whole-edit oracles with streamed blocks and on the CPU-only build; 14 serve tests with and without a card;
  16 of 16 mutations (the M-RoPE axes, cos/sin swapped, the base, the deepstack absent, from the first feature, after the wrong layer or shifted, heads not grouped, wrong norms, the last layer or a residual missing,
  epsilon, gate/up swapped, embeddings not uploaded) caught by the self-check at 5e-4 or worse (the bound is 1e-5).

### 2.52 Qwen-Image's prompt prefix on the chain (`main`, 2026-12-04; pushed (fork `1529ccca`) and deployed 2026-12-04)

- **Found by timing**: through the router a 768x768 edit took 32 to 34 s, 27 s of it in the encode stage; stage timings (`edit encode:` lines, new) split that into the vision tower 3.4 s, the text encoder
  6.4 s, the VAE encoder 2 s and the reference prefix through the DiT 8.5 to 10.9 s: `dit_prefix_run` ran 32 blocks over 2336 rows on the CPU, with f32 CPU attention, where a denoising step over
  the same rows costs 0.54 s on the chain. (The "31 s CPU vision encoder" in earlier notes was wrong.)
- **`qic_prefix_run`** (`qwenimage_chain.h`): the prefix's blocks on the device. The masked attention: rows of one reference picture share a key range (up to the picture's end), so they are one
  `vkc_attn_full_flash` call per picture; the other rows are causal and go through `vkc_enc_attn`'s per-row ranges in a single call whose picture rows have an empty range. Keys and values go to the
  steps' device buffers (`pk`/`pv`, so the first step uploads nothing) and back to the host's `Prefix` (keys in the CPU's rotary order). Declines on streamed blocks, a head or row its ops do not take,
  or any failure (the CPU runs the prefix). `COLI_VK_QI_PREFIX=cpu` keeps it on the CPU; `COLI_VK_QI_STEP=cpu` is a debug switch that runs the steps on the CPU from the host's copy.
- **Measured** (RTX 5090, 768x768 edit of a 1024 picture, 8 steps, run directly): prefix 8.5-10.9 s to 1.14 s (3.0 s the first time), warm edit 25.7 s to 18.1 s, first step 0.87-1.36 s to 0.54 s.
  The picture is 68.8 dB from the CPU-prefix one (at most 1 of 255). Held: the tiny edit oracle (3 cases: one picture, text between two, two adjacent) and the t2i oracle on the card at about 1e-6, the same as
  the CPU's; the edit oracle with the steps on the CPU, with blocks streamed, and the CPU-only build; 14 serve tests with and without a card; 12 of 12 mutations (one key too few or too many, the causal
  rows or the picture blocks not attended, the mask dropped, a wrong modulation, keys not rotated or from the values' place, the host's keys in the device's order, the host's values the keys, the previous
  block's keys, rotations not uploaded) caught, the host-copy ones only with the steps on the CPU.

### 2.51 Z-Image's noise refiner on the chain (`main`, 2026-12-04)

- **Found by measuring**: a warm 1024x1024 Z-Image render was 1 s of text encoder (not worth a port), 16.3 s of steps and 2.2 s of decode; and only 0.84 s of each 2.05 s step was the device
  working. The two noise-refiner blocks (a main block's structure and modulation over the image rows) ran on the CPU: f32 attention over 4096 rows, the norms, RoPE.
- **`zimage_chain.h`**: the block loop is `zic_block(d, bi, Tb)`, a function of the row count; the refiner's blocks run first with `Tb = Nx` (the buffers' `[3][Tb][D]` layout follows),
  then the 30 main blocks with `Tb = T`; the sequence goes up once, so the caption rows ride along untouched. The parameters and modulation buffers hold 32 blocks. A matrix the
  device refuses leaves only the refiner on the CPU (`zic_layers` with `with_nr` declines without running anything, the CPU does the refiner and asks again for the 30);
  `COLI_VK_ZI_REFINER=cpu` does the same by choice. `dit_forward` builds the unified sequence before the refiner now (the refiner reads only the first `Nx` rows).
- **Measured** (RTX 5090, 1024x1024, 8 steps): a step 2.03 s to 0.89 s, the denoising 18.1 s to 8.0 s. The tiny oracle on the card agrees with diffusers (one prediction 1.5e-4 relative
  against 8.6e-5 with the refiner on the CPU, f16 attention in both), 12 serve tests pass with and without a card, the CPU-only build passes its oracle, 11 of 11 mutations
  (no refiner, every row, wrong modulation, wrong order, wrong norms or matrices, attention over every row, no rotation, the CPU refining twice, the fallback not asking again) caught.
  The hummingbird render is 31.6 dB from the CPU-refiner one: the same scene and quality, details moved, as flash attention alone moves them (33 dB on that seed); this corrects 2.48's
  59 dB, which was one prompt.

### 2.50 The diffusion chains ignore the chat slice budget (`main`, 2026-12-03)

- Found on deploying 2.49: through the router a Z-Image step took 4.3 s (the 2.48 figure is 2.0). `restart-colibri.ps1` sets `COLI_VK_ATTN_SLICE=2^30` for every model it starts (it is there for Qwen3.6's 150K-token chats), and `vkc_attn_full_slice` took any explicit value as the diffusion budget, so the router's engines cut every attention into 64-row slices: the flash gain of 2.48 had not reached the live Z-Image and Qwen-Image. A discrete GPU now ignores `COLI_VK_ATTN_SLICE` for a diffusion step; `COLI_VK_ATTN_SLICE_DIFF` is the diffusion budget, when one is wanted. Integrated GPUs are unchanged.

### 2.48 Flash attention for the diffusion engines (`main`, 2026-12-03; pushed (`32003785`) and live)

- **The kernel** (`shaders/chain_attn_fa.comp`, `chain_attn_cvt.comp`, `vkc_attn_full_flash`): a diffusion step's attention, every row over every row, as one-pass flash
  attention on KHR cooperative matrices; a subgroup owns 16 query rows for the whole walk (Q in registers, the output in accumulators), a workgroup stages 64 keys of K and
  then of V as f16 in shared memory, the running maximum moves only when a row passes it by more than 2^8 (the rare rescale goes through shared memory), and the operands are
  converted to f16 once a call (Q scaled by scale * log2 e, K and V head-major and padded). Head widths 32, 64, 128. At 4608 tokens, 24 heads of 128: 2.1 ms against 6.4 for the
  two-pass matrix kernel and 16.4 for the f32 one (122 against 41 and 16 TFLOP/s on the RTX 5090). Opt-out `COLI_VK_ATTN_FA=0`; an integrated GPU keeps f32 unless `COLI_VK_ATTN_FA=1`.
- **Wired into** Z-Image, Qwen-Image (int8 weights, as the two-pass kernel was) and FLUX.2 as the default, with `COLI_VK_ZI_ATTN=f32`, `COLI_VK_QI_ATTN=f32` and
  `FLUX2_ATTN=f32` to keep the f32 kernel, and a decline (a scratch too big for the device) falling back to it. Measured on the real models, 1024x1024: Z-Image a step 2.65 s to 2.0,
  Qwen-Image 1.68 s to 0.97, pictures 59 and 66 dB from the f32 ones; the f32 path is bit for bit what it was. FLUX.2: not re-measured (no klein model is installed); the tiny fixture's
  oracle and 17 serve tests pass on the card on the new path.
- **A regression found on the way**: a0f043c2 (the Windows slice default 2^30, for Qwen3.6's 150K-token chats) cut every diffusion chain's attention into slices of 64 rows (24 to 30
  workgroups on a card of 170 multiprocessors): a rebuild of `zimage.exe` or `qwenimage.exe` from the tree took 4.9 and 4.8 s a step against the live 2.65 and 1.68 (built 2026-11-25).
  `vkc_attn_full_slice` now gives the diffusion chains whole slices on a discrete GPU (2^36 units); an integrated GPU or an explicit `COLI_VK_ATTN_SLICE` keeps the budget.
- **Held**: 11 flash cases of `tests/test_vk_chain.c` (partial row groups and key blocks, head widths 32, 64 and 128, scores wide enough that the maximum keeps moving, which is what the
  rescale is for), the slicing rule, 20 mutations of the shaders and 5 of the host side, all caught; `COLI_VK_CHAIN_BENCH=attn` times the three kernels at a real shape.

### 2.47 Gemma 4's attention in registers (branch `main`, 2026-11-25; pushed (`a532f360`) and live)

2.46's last open item: attention was 4.5 s of the 7.4 s of device time of a 7,023-token prompt on the 26B-A4B (2.5 s in the 5 full layers' 512-wide heads, 2.1 s in the 25
sliding layers), both at about 1.5 TFLOPS on a card that does ten times that in floats. The matrix-unit form was ruled out there (f16 operands move the answer); the float
forms were written for a small shared memory and for GPUs that wait on memory, and neither the blocked nor the one-workgroup-a-pair shader kept the arithmetic busy.

- **`chain_attnf.comp`** (new; `chain_attnf256.spv` and `chain_attnf512.spv`, one a head dim; made on first use, `vkc_attn_w` takes it before the others): a workgroup is 32
  (head, row) pairs of one KV head (`G = H / KVH` heads for `32 / G` rows) and walks the positions in tiles of 32. The scores are a 32 x 32 block: a thread owns 2 pairs x
  2 positions, the head dim goes through shared memory in chunks of 64 (Q and K a vec4 a load, four multiply-adds a shared vec4 read). The online softmax is 8 invocations a
  pair; P is written transposed so a thread's 4 pairs are one vec4. The output is a thread's 4 pairs x 4 dims of each 128-wide chunk, all in registers (32 floats at 256 wide,
  64 at 512), V in chunks of 128 through shared memory, the accumulators scaled by the max's correction at the start of a tile. Float32 throughout; about 28 KiB of shared
  memory, so it fits any device the blocked shader does.
- **What it takes**: a position-major float32 cache (`kv_pm`), head dim 256 or 512, V as wide as K, `32 % G == 0`, no gate, sink or selection list, offsets multiples of 4,
  and from `COLI_VK_ATTN_F` rows (16; `0` = never). Everything else keeps the shaders it had (Qwen's head-major caches, MiMo's 192/128, a group of 6). A slice of rows at a
  multiple of `32 / G` gives the same bytes as the whole dispatch (the unit test checks it).
- **Measured on the 26B-A4B (RTX 5090, the same prompt, `COLI_VK_ATTN_F=0` against the default)**: 7,823 tokens 9.56 s to 5.11 s (attention about 5 s to 0.6 s, 8x); 2,173 tokens
  1.79 s to 1.25 s. A repeat of the long prompt is unchanged (1.8 s, the prefix is cached).
- **Accuracy on the real models** (the 679-token prompt, the CPU's next-token choice at each position): 26B-A4B 677 of 679 and the last row's logits within 0.003 (the old float
  path: 676 and 0.018); E4B 679 of 679 (0.001); E2B 679 of 679 (0.000). The unit test (`test_vk_chain.c`: 10 shapes, both head dims, windows, a ring, a partial last block of rows,
  a chunk after earlier rows, a group of 6 that falls back) holds it to 2e-5 of a double-precision reference, and checks that the kernel ran (107 calls). The Gemma chain and tier
  Python suites (11) pass. The one failure of the chain test, `kvs ds ... hd 1024`, is the same with `COLI_VK_ATTN_F=0`.
- **Live check** (2026-11-25, through the router after the restart): 26B-A4B 7,844 tokens 5.5 s cold, 0.6 s repeat; E4B 7,841 tokens 9.7 s with its load, 0.6 s repeat; Qwen3-Coder 0.7 s for 160 tokens after
  an unload and reload (loaded beside a full card it first ran on the CPU: the caveat of 2.46).
- **Not done**: the head dim 128 and the other models' shapes (the shader takes `HDV=128` too; no model needed it); the Q chunk is re-read for every tile (at 256 wide it could stay in shared
  memory); a causal block's last tiles are mostly masked. Attention is now about an eighth of a 7k prompt, so these are small.

### 2.46 Gemma 4's prompt chunks in the chain (branch `main`, 2026-11-25; pushed (`d051369d`) and live)

2.45 left prompt reading as the slow part: a 26B-A4B prompt of 2k tokens took 31 s (the CPU's attention, a synchronous call for each dense matrix, the experts a
batch at a time through the tier). The chain took one row, so every chunk of 256 went the per-matrix way. Now it takes up to a chunk's rows.

- **The step takes S rows** (`gemma4_chain.h`; `forward_chunk` in `gemma4.c`): the norms, projections, RoPE (a table a row), the keys and values into the device's caches,
  attention (`vkc_attn_w` with S rows over the position-major, windowed, ringed cache: the blocked shader, or `chain_attn512` for the full layers' 512-wide heads), the
  dense MLP, the per-layer-embedding block and the layer scalar all run over S rows in the frame. A chunk is the rows of one conversation at consecutive positions, none
  inside a picture (a sliding layer reads the whole picture there, so those still go the old way), and no more than `m->chunk`; the new rows come down together and go
  into the host's caches as before, so a rewind, a prefix reuse and the CPU path see what they always saw. A sliding layer's device ring is now the window plus a chunk
  (a chunk's rows are all written before any is read). The head is the caller's for a chunk (it needs the last row only). `G4_VK_CHUNK=0` keeps decode rows only.
- **The routed experts of a chunk** (`vk_dmoe.h`, `vkc_moe_rows`): the grouped GEMMs the Qwen chain already used for its prompt chunks, now with GeGLU: two new
  shaders (`qmatmul_grp_gate_up_q_ge.spv`, `qmatmul_grp_gate_up_qc_ge.spv`, `-DGATE_UP -DGEGLU` of the same sources), `vkc_moe_rows_ready_act`, and a `floats` and an `act`
  field in `VkcDmoe` (defaults unchanged for the other engines). `test_vk_chain` checks them against `chain_moe`'s act 2 (the floats' form to 4e-9, the matrix units' to 5e-6 of
  the output), including a tiny model's shape.
- **Two numeric settings the real model needed** (the tiny test models did not show either): with the chain's int8 prompt GEMM (`chain_gemm`, activations rounded to f16
  once) or the experts' grouped GEMMs on the matrix units, the 26B-A4B's next-token choice moved at 80-90 of 679 prompt positions and the last row's logits by 1.2-1.5 (top
  five changed) against the CPU's; with either in floats (the backend's GEMM below `chain_gemm`, the grouped GEMMs' floats) it was 3 of 679 and 0.02, the per-matrix path's
  own 1 of 679 and 0.015. So the Gemma engine sets `COLI_VK_CHAIN_GEMM=0` when it is unset, and its chunks' experts stay in floats (`G4_VK_CHUNK_COOP=1` takes the matrix
  units). The test files keep `COLI_VK_GRP_COOP=0` for their tight parity checks and `test_a_chunk_on_the_matrix_units_is_the_cpus_to_f16` has the matrix units' form.
- **Checked against the CPU** (`COLI_VULKAN` unset), argmax at every position of a source file as the prompt, then the last row's logits: 26B-A4B 679 tokens 676 of 679
  (0.018 of 26.4), E4B 679 tokens 679 of 679 (0.001), E4B 3,196 tokens (the 768-row ring wrapped several times) 3,196 of 3,196 (0.000); the 26B-A4B at 3,631 tokens (past its
  1,024 window) against the per-matrix path 3,629 of 3,631 (0.086 of 21.8). `COLI_VK_CHAIN_CHECK=1` compares every row of a chunk.
- **Measured** (the same prompt, temperature 0, through `coli serve`): 26B-A4B 2,023 tokens 31.2 s to 1.7 s; 7,023 tokens 7.9 s (6.2k took 109 s); E4B 7,019 tokens 5.6 s (6.2k
  took 58 s); Qwen3-Coder (shares the grouped-GEMM code) 4.5k tokens 1.1 s as before. Decode is the step 2.45 measured. At 7k the full layers' wide attention is the largest
  share of a chunk's time.
- **Full suite** (4,482 tests): the failures are the Windows environment's (symlink privilege, no WSL `bash`, charmap, path separators), `responses_shim.py` missing from
  `make install`, and the Mimo engine's tests, whose engine dies at start the same way built from the commit before this one; none is in the Gemma, Vulkan-chain or Makefile tests.
  A model loaded while the card is full runs on the CPU until it is reloaded (the Coder did, in the check after the deploy: 8 s for 160 tokens, 0.8 s once reloaded with the card free).
- **Attention at 7k tokens, tried and not kept** (2026-11-25, after the deploy). Attention is 4.5 s of the 7.4 s of device time of a 7,023-token prompt on the 26B-A4B: 2.5 s in the
  5 full layers (512-wide heads, `chain_attn512`: a workgroup per (head, row), each reading the whole cache) and 2.1 s in the 25 sliding ones (`chain_attnb`, floats, about 1.4
  TFLOPS). Two ways were built and measured, then reverted:
  - *`chain_attn_flash` (the matrix units) on a position-major cache*: the addressing is a few lines and the unit test (against a double-precision reference, window and ring
    included) passed, but on the real model the next-token choice moved at 72 of 679 prompt positions and the last row's logits by 0.95, worse than the CPU-vs-floats gap by
    far. Cause, found by rounding each operand to float16 in the CPU attention alone: Q moves 56 of 679 positions, K 52, V 22, the softmax weights P 18 (all four together 79,
    last row 1.4). Every operand matters, so an exact form needs a hi/lo split of all four (about three times the matrix work, and the 512-wide heads' tiles do not fit
    in registers that way); not built.
  - *`chain_attnb` for 512-wide heads* (`-DWIDE`: 64 dims a lane, 8-position tiles, K and V read once for the 8 query heads and 4 rows): right (677 of 679 positions, last row within
    0.003) but no faster: the five layers still took 2.5 s, so the cache traffic was not what limited either kernel.
  What remained was a float attention that keeps the arithmetic's units busy: built the same day, 2.47 (`chain_attnf`, 8x).
- **Not done**: the same chain for several conversations (a batch of decode rows is still the CPU's path). It needs a device mirror of the keys and values for each conversation in
  the batch (the chain keeps one, for the conversation it last served), and the router starts every worker with one slot, so only `--kv-slots` above 1 with two conversations
  decoding at once reaches it.

### 2.45 Gemma 4's decode: the routed experts in the chain's frame (branch `main`, 2026-11-25; pushed (`aac8e192`) and live)

Started from a profile of the 26B-A4B on the RTX 5090 (`COLI_VK_CHAIN_PROF=1`, which Gemma now prints at every turn): a decode token took 37 ms, of which the dense
chain's device time was 6 ms and the routed experts, run as a separate step after each of the 30 layers (a submission, a wait, the host's router), the rest; prompt
reading ran at 87 tok/s. The Qwen engine had put its experts into the same frame as the layer since the upstream merge (2.44), at 5 ms a token.

- **The experts in the frame** (`gemma4_chain.h`, `g4c_moe_dev`; `vk_dmoe.h`, the helper the Qwen chain uses): a mixture layer whose experts the tier holds all of runs the
  router (the same weighted norm and f32 projection as `moe_routed`, softmax, the top 8 renormalised, times the expert's own scale), the experts (GeGLU) and their
  rank-order sum on the device, the sum normalised by `post_feedforward_layernorm_2` and joined to the dense branch; a layer whose experts the tier does not hold keeps
  the host's step. Shader side: `chain_route.comp` takes a per-expert weight scale (`has_bias` 3: `per_expert_scale`), `chain_moe.comp` and `chain_moe_gv.comp` GeGLU
  (act 2). The tier's books (`vkt_dev_count`, the history, the hit marks) follow at the step's end.
- **A decode's attention in blocks** (`chain_attn_dec.comp`, which already strides a position-major cache): the rule that keeps it to caches the flash shader takes now
  lets Gemma's through under `COLI_VK_ATTN_DEC=2`, which the engine sets itself when it is unset. At a 1.2k prompt the attention was 6.2 ms of a token, now 2.5.
- **The frame goes to the device every four layers** (`vkc_layer_recorded`, as the Qwen chain does): the device starts while the host records, which was 4.8 ms of
  recording after the device had finished with the attention above.
- **Measured** (the live build against this one, the 26B-A4B and the E4B, a Python source file as the prompt, temperature 0, the same first words of the answer, two
  runs): 26B-A4B decode after a 1.6k-token prompt 19.8 against 68.6 tok/s, after a 6.2k-token one 15.1 against 34.8; E4B 41.8 against 59.1 and 22.3 against 26.7. Per
  token on the 26B at 1.2k: 21.6 ms of waiting for the device became 13.1 plus 1.8 of recording. `COLI_VK_CHAIN_CHECK=1` (each chained step again on the CPU, the
  residuals compared) found no step off by more than 1e-3 over about 90 steps with the split attention; the Gemma tests (chain, tier, the rest) pass.
- **Not done**: prompt reading (a 1.6k-token prompt still takes 14-20 s, a 6.2k-token one 109 s, against 1.3 s for the same size on Qwen3-Coder): the chain takes one row,
  so a prompt chunk goes through the per-matrix path (idea I1; done in 2.46); and the remaining gap between the device's own time and the step's wall time is the dispatches' gaps
  (about 670 small ones a token).

### 2.46 JoyCaption Beta One (`main`, 2026-12-04; pushed (`4ee48097`) and live, the dashboard picker at `9011f796`)

- **A captioning model**, `c/joycaption.c` ([joycaption.md](joycaption.md)): fancyfeast's LLaVA (a SigLIP2 so400m tower, a GELU projector, Llama 3.1 8B),
  read from the Hugging Face checkpoint as it is. The first chat engine in the fork for a dense Llama: the vision tower (27 layers read at
  `hidden_states[-2]`, 729 tokens a picture; the patch convolution drops the 6 pixels that 384 = 27 x 14 + 6 leaves), the projector, and the decoder
  with GQA, the llama3 RoPE scaling and a KV cache, written beside `flux2.c` (its weights and matrix kernels) and `gemma4.c` (its mux serve loop,
  prefix reuse keyed on a picture's pixels). Int8 rows by default; the matrices go to the Vulkan card one by one.
- **Held to transformers**: a tiny random LLaVA in the release's layout and its float32 reference (`tools/make_llava_tiny.py`; the engine's `--ref` oracle:
  tower 4e-7, projector 6e-7, prefill and chunked logits 6e-7, ten decode steps 1e-6 with identical greedy tokens, a text-only prompt 4e-7), 40 mutations
  of the engine (all caught but a uniform position shift, which RoPE does not see), the tokenizer on the real Llama 3 file (82 strings identical), the preprocessor against `SiglipImageProcessor` (max difference 0 on nine
  pictures), the chat template against the release's byte for byte, and on the real weights a 40-token caption word for word equal to bf16 transformers'.
- **The surfaces**: a `joycaption` family (model type `llava`; the engine refuses a LLaVA with another tower or language model by name), a catalog entry
  (`coli model install joycaption-beta-one`, rank 0 so `coli setup` never recommends a captioner as the chat model), the gateway's template and picture
  hooks (`llava_chat.py`, `tools/llava_image.py`, `render_chat_joycaption`, `expand_joycaption_images`: pictures in user messages, the engine's
  own token count in the prompt, no tools; one picture to begin with, several and JSON mode since), the READMEs and the site, the CI job `joycaption-tiny-check`. The dashboard, router and extension needed no change.
- **The decode chain** (`joycaption_chain.h`, after the planner's `acestep_lm_vk.h`): the layers on the card, a step of any number of rows, the host's KV cache kept
  canonical and a device mirror per conversation. Held to transformers on the card (6e-7), 15 mutations of it caught, serve tests on the card. The real model:
  a picture and a 787-token prompt in 2.4 s (5.6 before) and 79 tokens a second (21 before); the caption is the same words. 2.6 tokens a second on the CPU.
- **Caption modes in the dashboard** (`web/src/lib/caption.ts`, `components/CaptionModes.tsx`): a row above the message box for JoyCaption and its presets that writes the
  trained prompt for a mode and a length; 6 tests of the prompts, the whole web suite 422 passing, seen in both themes against the live router.
- **The tower on the card** (`joycaption_vis.h`): the SigLIP tower and the projector as one chain from the decision engines' encoder ops; a picture 0.04 s against 1.1 s on
  the CPU, rows agreeing to 3e-6 on the real model and to 5e-7 against transformers on the tiny one; 13 mutations (two equivalent survivors).
- **Decode profiled** (`COLI_VK_CHAIN_PROF`): the attention was 43% of the chain's device time (one workgroup a head); `COLI_VK_ATTN_DEC=2`, set by default in
  `joycaption.c` as in Gemma 4's engine, cuts it from 734 to 251 ms, 79 to 123 tokens a second, the caption unchanged (pushed `1f2555cd` and deployed 2026-12-03).
- **JSON mode and several pictures** (local main, 2026-12-03; not pushed): the engine takes the grammar on `SUBMIT` (`constrain.h`, `CAPS grammar=1`; the family is `constrained_output`
  in the registry, the rows in api.md and json-mode.md say so) and up to 8 pictures (`CAPS max_images=8`; `llava_chat.render` writes each message's pictures' markers at its start; the
  gateway sends the engine one IMAGE frame each, in order). Held to transformers on a new two-picture stage of the oracle (two pictures in two turns of different sizes:
  logits 6e-7, chunked through both pictures, 6 decode steps with identical greedy tokens; on the card too), the template to the release's byte for byte for a picture in every user turn
  (two new golden cases, made with `tools/make_llava_chat_golden.py`), 16 engine serve tests, 25 mutations (15 engine, 10 gateway; all caught, three after tests were added for
  what survived). On the real model JSON mode is sound with a picture and with two; several pictures are read, but the model (trained on one) mixes them: see docs/joycaption.md.
- Open: the chain's last factor of 1.6 (8 ms a token against a floor of 5), tools.

### 2.45 FLUX.2 klein (local main, 2026-12-03; not pushed, not deployed)

- **A third picture model**, `c/flux2` ([flux2.md](flux2.md)): black-forest-labs/FLUX.2-klein-9B (FLUX Non-Commercial, gated) and -4B
  (Apache-2.0). A Qwen3 text encoder read at layers 9, 18 and 27 over a 512-token prompt, a 4-axis-RoPE transformer of double and
  single blocks, a 32-channel VAE with batch-norm latents; four steps, no guidance. Written beside `zimage.c` and held to diffusers stage by
  stage: on the real 4B every stage is within 1e-5 of a float32 reference, and CI builds a random tiny pipeline (`flux2-tiny-check`).
- **On the card**: the whole transformer step is one chain (`flux2_chain.h`), the VAE decoder runs on the device (`flux2_vae_vk.h`), with
  a new GroupNorm op for the chain (`shaders/chain_gn.comp`, additive, built on first use). 1024x1024 in 28 s (9B) and 17 s (4B) warm.
- **The surfaces**: the `--serve` line protocol (12 serve tests), the `flux2` family and the two catalog models (each folder names itself
  with `colibri-model-id.txt`, the repository's single-file copy and gallery are not downloaded), `coli run`, `coli plan` (the encoder's
  unread layers are not counted), the gateway and the dashboard through the generic image route. Nothing in the dashboard or the VS Code
  extension needed to change; the dashboard still sends its own 8 steps, twice what the distilled klein needs.
- **Editing with reference pictures** (local main, 2026-12-03, after the deploy above): `POST /v1/images/edits` on a klein model, up to 4
  pictures. The VAE encoder (`vae_encode`, on the card too: `fve_encode` in `flux2_vae_vk.h` with a new tap shader for the stride-2
  convolutions, `shaders/chain_vae_s2.comp`, additive, beside `chain_vae.comp` which is untouched), the pipeline's resize, crop and
  normalisation (`ref_prepare`: held to the pipeline's output exactly), reference tokens and ids, and `dit_forward_rows` predicting only
  the picture's own rows. Held to diffusers on the tiny fixture (encoder 6e-7, the editing loop 3e-6, the engine's real sampler, the
  preparation exactly) with 26 mutations all caught; the oracle now also checks the engine's own `flux2_sample`. The output takes the first
  picture's size, as the pipeline does (Qwen-Image's takes the last). `ref_resolution` 256 to 1024, default 768: at 1024, the pipeline's
  own rule, a 1024 x 1024 edit takes about 80 s on the 4B because the attention grows with the square of the sequence. See
  [flux2.md](flux2.md#editing-f6).
- Open: a flash-attention kernel (the attention is 80 to 90% of the device time, and what makes a full-size edit slow), the sanitizer job
  has not been run (no sanitizers on this Windows toolchain), the dashboard still sends 8 steps.

### 2.44 The engine side of upstream, merged (branch `merge-upstream`, 2026-11-25; merged, pushed (`9d5b43e3`) and live)

The measurements that led here are in [upstream-triage.md](upstream-triage.md) (the Vulkan note): upstream's own `qwen36` runs Qwen3-Coder on the RTX 5090 at 182-196 tok/s
against the fork's 20, and reads a 5k-token prompt in 1.2 s against 18 s. The cause is in the Vulkan chain (flash attention on the matrix units at subgroups of 32,
the routed experts inside the device frame), which the fork had changed by only a few dozen lines.

- **What is merged**: a real merge commit (parent `main` and `upstream/main` at `e479104a`, so a later `git merge upstream/main` starts from here) whose content is
  upstream's for the engine side only: `c/*.c`, `c/*.h`, the CUDA and Metal sources, `c/shaders/`, the build files and the C tests (472 files). **Everything else stays the
  fork's**: the Python gateway and router (`openai_server.py`, `coli`, `router.py`...), the dashboard (`web/`; upstream replaced it with a chat UI in `ui/`, not taken), the
  docs, the Qwen-Image engine (`qwenimage*`, `qi_gemm.h`: upstream's GGUF reading of Qwen-Image collides with the fork's edit pipeline, and the fork does not use it) and the
  install list of the Makefile. Upstream's new Python (its UI, `power.py`, the GGUF tools) is not in the tree.
- **The fork's features ported into upstream's rewritten `qwen36` serve loop** (it moved its frames into `serve_codec.h` and added held frames, STOP and mux changes):
  JSON mode (the grammar rides as the SUBMIT's extension bytes; `q36_pick` in the single and the multiplexed loops; the walker freed on every way out), `DEMOTE` (a new
  `serve_codec.h` frame, answer code 7 because 6 is the held IMAGE; handled between requests in both loops), the reused-prompt-tokens field of `DONE` (kept as the 8th field
  after upstream's cache hit rate), and the `CAPS` line (`grammar=1 ctx=N demote=1`). Gemma 4's two element-wise ops are renumbered 15 and 16 after upstream's 9-14
  (`vk_chain.h`, `chain_ew.comp`, the rebuilt `.spv`); its 512-wide attention keeps its own pipeline beside upstream's route pipeline.
- **Python data aligned with the merged Makefile**: `family_registry.py` says `supports_accelerator=True` for olmoe, laya and gliner_decide (upstream's CUDA chain for them);
  glm53, deepseek_v41 and mimo are kept off the CUDA object in the Makefile (the fork's `coli setup` sends those to Vulkan, and its tests say so).
  `test_backend_loader.py` and `test_glm53_metal_routed_source.py` are upstream's versions (they count the loader's functions and read `glm53.c`); the Gemma tier test sets
  `COLI_VK_TIER_HOST=0` (with the host pool the experts a small budget cannot hold are read from system RAM by the device, so all of them run on it).
- **Measured** (fork build against the merged one, the same models, 2 runs each, the fork's gateway on both): Qwen3-Coder on the card, 367-token prompt: decode 195 against
  20 tok/s, first token 0.05 s against 1.1 s; 5,382-token prompt: first token 1.3 s against 18 s, decode 181 against 10.5 tok/s; the same JSON mode, JSON schema and tool call
  answers; `cached_tokens` now reports the shared prefix (485 of 493) where the fork's engine said 0. Gemma 26B-A4B the same (26-28 tok/s), Gemma E4B 54-59 against 44-47 tok/s.
  Through a scratch router on another port: chat on Coder and E4B, embeddings, rerank, speech then transcription (the words came back), Qwen-Image and Z-Image renders
  (Qwen-Image's pixels within 3 of the fork's; Z-Image's differ in the fine detail, mean 2.6 of 255, the same picture, and its steps take 0.42 s against 0.56 s) and a 10-second
  song. The C tests `test_vk_chain`, `test_vk_tier`, `test_vk_alloc` and `test_vk_memtype` pass. The full Python suite: 4,473 tests, the same failures as before the merge, none new.
- **What it costs**: an engine starts about 5 to 7 s later (Qwen3-Coder 21-24 s against 13-17 s to a ready server, though its first request is then 0.2 s against 1.8 s, and
  the first Z-Image run asks the driver for its mapped memory, 5.6 s). `COLI_VK_WINDOW_PROBE_MB=27648` answers the probe without asking on this machine. `restart-colibri.ps1` now sets it (2026-11-25): the probe line says 0.0 s, Qwen3-Coder's first request through the router 25.7 s against 32.9 s, 185 tok/s afterwards.
- **Not done**: the new `colibri-tui` target and upstream's UI are not installed; CUDA, GGUF
  and the other engines' work is in the tree but only the engines the fork runs were exercised.

### 2.43 Upstream batch 3: the Windows fixes that fit (branch `upstream-win`, 2026-11-25; merged, pushed (`82991b8a`) and live: router restarted, `qwen36.exe` rebuilt)

How the 142 upstream commits that mention Windows were sorted: each one's files were compared with what the fork has and has changed (27 touch only files the fork never
changed, 37 touch files it did change, 78 touch files the fork does not have, mostly the CUDA, GGUF and engine-test files). Twenty-two went in (21 at first, `cf14203f` after it was measured), each cherry-picked with
`-x`, in date order, with its own tests run; the full Python suite was then compared with `main`.

- **Taken (22)**: the converter tools on Windows (`convert_qwen38_experts_int4` without `os.pread`, `convert_qwen36`'s vision tower and memmap shard reader, and the int4
  converter test that could not delete its temp directory on Windows); `coli stop` (a stop that needs no rights on the process, an ended process is stopped and not "Access
  is denied", and no "stopped" when it failed); `coli setup` (a stalled `curl.exe` download times out, an empty file completes without Windows curl, HTTP errors in the
  throughput probe are rejected, two test fixes); `fix(memory)` keeps a measured zero Windows commit headroom; a clear stop on an MSYS or Cygwin `gcc`; `qpack` refuses a
  FIFO at `manifest.json` instead of hanging; `COLI_MMAP` and `TRUNK_RESIDENT_LAYERS` map shards on Windows too (the `colibri` engine); the OpenMP team binds one place
  per core and not per SMT thread; and three test-hygiene fixes (`test_cli_output`, C test binaries by absolute path, `test_ablate_mode`'s stderr capture).
- **Taken; an I/O path change, measured neutral here** (2026-11-25): `bf70afcc` (a shard's readers overlap through a second descriptor, `st.h`) and
  `81eaf807` (direct-read descriptors opened for overlapped I/O, `compat.h`). Their own C tests pass (`test_compat_direct`, `test_compat_overlapped`,
  `test_st_shared_read`), and `compat_pread` on Windows now creates one event per read. They take effect only when an engine is rebuilt; the Python changes take effect on
  the next router restart. Measured: Qwen3-Coder-30B started with all experts read from disk (`--cap 128`, the VK `qwen36`, `OMP_NUM_THREADS=8` both) by the live build and by a
  build of this branch, the file cache pushed out first by reading 66 GB of other models, alternated twice: up in 15.2, 14.6 s (old) against 17.6, 15.3 s (new), the tier's warm
  start 10.3, 9.8 against 9.8, 9.9 s; a warm-cache control 12.6 s for both. So no gain and no loss on this NVMe drive (a cold start costs only 2-3 s more than a warm one, the
  disk is not what the start waits for); upstream built it for a drive that queues single-file reads, which this machine does not have.
- **`cf14203f`, a hybrid CPU's OpenMP team is its performance cores: measured here, taken** (2026-11-25). This machine reports 24 physical and 8 performance cores, so the team
  goes from 24 threads to 8. Qwen3-Coder-30B behind a throwaway `coli serve` (`OMP_NUM_THREADS` 24 against 8, alternated twice, a 455-token prompt, 96 tokens, temperature 0,
  the live engine build): on the CPU alone decode 16.1 tok/s against 12.5 (+29%, runs of 15.95, 16.21, 16.06, 16.33 against 12.37, 12.61, 12.47, 12.64) and the prompt read in
  10.7 s against 14.1 s (+32%); with the card (`COLI_VULKAN=1`, all experts on the 5090) 19.5 tok/s and 1.09 s either way, no difference. So it helps whatever runs on the CPU (a
  model the card cannot hold, or one it gave back) and costs nothing when the card has the model. It reaches the launcher (`resource_plan`) on the next router restart and the
  engines when they are rebuilt.
- **Held back, with reasons**: the Vulkan commits (`backend_vulkan.c`,
  `vk_chain.c`, the host pool on Windows: files the fork changed, and they touch what the Gemma and Qwen cards run on); the engines the fork carries but does not run
  (DeepSeek V4 and V4.1, Kimi K3, MiMo, GLM: the aligned-free, RAM-budget and engram-staging fixes cannot be run without their models); CUDA, GGUF (`gguf.h` is not in the
  fork), xdna, LoRA, FreeBSD, CI, release packaging and README commits; and three that do not apply (`5653e038`: the fork has no `i8r16_group2`, so there is no `grp2`
  clash; `c5beedfa` and `5f977ab6`: test files that conflict and test what the fork does not run).
- **Checks**: the touched Python tests pass, except two that fail on `main` too (`test_setup_hw.test_user_driver_manifests`, a path-separator assertion;). The full suite: 4,469 tests (`main`: 4,452, the difference is the tests the picks added), the same failures as `main` except that two int4-converter errors are gone and one router test, `test_a_model_that_is_answering_goes_when_it_has_finished`, failed in that run and passes alone in this tree but fails alone on `main`'s tree too: a timing test that flickers. (Run the suite with the PATH the baseline used: with MSYS2 first on it, speech tests error.)

### 2.42 Upstream batch 2: 26 validation and robustness fixes (branch `upstream-picks`, 2026-11-25; merged, pushed (`c402657f`) and live with batch 3's restart)

The review list and how it was found are in [upstream-triage.md](upstream-triage.md) (batch 2). Twenty-six upstream commits, each cherry-picked as its own commit with
`-x` (the upstream hash is in the message): gateway request validation (10: NaN and Infinity in bodies, non-integer `n`, out-of-range integers, a NUL in a
static path, malformed tool arguments and blocks, JSON limits as client errors), the JSON parser and the grammar behind JSON mode (7: `json.h`,
`schema_gbnf.h`), images (5), the MCP server (2) and `coli` (2).

- **Checked**: the two C tests (`test_json`, `test_schema_gbnf`), the 586 Python tests in the modules the commits touch, then the **whole Python suite on the
  branch and on a clean `main`**: 4,428 tests against 4,393, the same 13 failures in both (they fail on `main` too: the two DeepSeek V4.1 encoding tests and
  eleven that need what this machine lacks), so the 35 new tests pass and nothing regressed.
- **Batch 2b, the hand ports** (the same day, `upstream-picks`): the WAV reader is upstream's final `decode_wav_mono16k` dropped in whole (the fork's copy was identical
  to upstream's at the fork point, so the five WAV commits were one change; the cherry-picks had only conflicted because they were taken one by one out of
  order), with upstream's `test_wav_audio.py` (18) and two tests of ours for a RIFF size larger than the file or too small for the form type, which upstream's tests
  did not cover (found by breaking the check on purpose). In this fork that decoder only feeds the Inkling DMel audio path (`input_audio` parts), so this is
  insurance, not a fix for anything the fork runs. The image checkpoint's tensor layouts are validated before planning (`cafc1ba8`, applied as a patch, its
  doctor test added by hand). The PNG inflation bound of `a097db37` was already in the fork (`25c72a0e`): only the end-of-stream check (a deflate stream missing its
  end is refused even at the right size) and the tests are new. The full suite again: 4,452 tests against `main`'s 4,393, the same 13 failures, none new.
- **Not taken**: the engines the fork does not run, and the fixes that rest on an earlier upstream commit (list in the triage doc). **Held back: `bf84d729`,
  "recover valid Qwen function calls"**: it also adds a `QwenToolStream` class that replaces the marker suppression in three places of the streaming path
  (where the fork's tool-call progress hooks in), makes the parse stricter (a call with an unknown tool, an unknown or missing parameter or a wrong type is dropped), and
  recovers a bare `<function=...>` block only when the whole reply is nothing but function blocks, which is not what Qwen3-Coder does (prose, then a call; the
  VS Code extension salvages that itself). A change to the everyday model's tool path with no evidence it helps; look again with a live Qwen3-Coder trace.

## 3. Planned and open

### 3.1 Waiting for your decision

1. ~~Deploy Gemma 4~~ done 2026-11-07 (see section 1).
2. ~~Push local `main` to the fork~~ done; the fork has everything except the latest docs commits (push when you say).
3. ~~GPU offload for Gemma 4~~ done 2026-11-10 (2.14, 2.15).
4. ~~`coli tray --install`~~ done: the `Colibri tray` entry is in the sign-in list (seen 2026-11-18).
5. **Try the 65536 window on Qwen3-Coder with a real long conversation** and watch memory; go back with `-Ctx 32768` if it is too much.

### 3.2 Gemma 4 follow-ups

- The E4B and the 31B ran on real weights on 2026-11-10 (text, pictures, and audio on the E4B); neither is installed in `colibri-models`. The 31B leaves about 5 GB of a 64 GB machine free.
- `coli setup` cannot list Gemma: its catalogue holds only ready-to-run downloads, and Gemma needs conversion. That would take a
  container hosted on Hugging Face (publishing, so your call). Instead, `feat/gemma4-setup` (`fdebaae5`, merged) lets `coli convert --repo` take a local directory, tests the routing, documents the conversion and
  fixes the Makefile's "text only" comment.
- ~~Video, and audio other than WAV~~ done 2026-11-10 (2.14).
- Gemma's window is 32768 here by `CTX`; the automatic expert-cache sizing counts a conversation's full layers for at most 8192
  positions, so with a much larger window set `--cap` yourself (gemma4.md, Context window).

### 3.3 Items from colibri-ideas.md

Status as of today (the file itself has been brought into line with this):

| Item | Status |
|---|---|
| A1-A5 router, load on demand, memory fit, one render at a time, limits | **done**, live |
| A0 one server per model on separate ports | set aside, the router replaced it |
| B1-B3 `keep_alive`, `coli ps` / `coli stop`, Unload button | **done**, live |
| C1 `coli launch` | **done**, merged and live: Claude Code and opencode via the environment; Codex too once the router serves the Responses API (2.41, built, not deployed); settings-file tools left out; not run against the real tools |
| C2 Named presets (saved sizes, steps, durations that show up as model names) | **done**, live (2.12); dashboard live (`feat/web-presets`) |
| C3 Windows tray or autostart (would replace the restart script) | **done**, live (2.13), and it starts at sign-in |
| C4 One place for settings, request logging | **done**, live (2.12); the log is in the dashboard on `feat/web-presets` |
| C5 Embeddings, structured JSON output, speech to text and back: check what the chat engines have | **surveyed** (no embeddings, no speech route; STT only through Gemma E-model chat); structured JSON **built**, live (2.10); embeddings **built** 2026-11-19 (2.23) |
| D1 Delete the original after convert | mostly there (`coli convert --repo` does it); not built for `--indir`, on purpose |
| D2 Free pipeline stages | already in the engine (`COLI_IMG_TE=stage`, about 14 s per new prompt); not needed on 64 GB |
| D3 Try `TRUNK_RESIDENT_LAYERS` on the dense Qwen3.8-27B | open, S |
| E1 Save finished songs | **done**, local only (see 2.4) |
| E2 Audio-in cases in the small CI fixture | **done**, live (2026-11-21: `make_acestep_tiny.py --audio-in`) |
| E3 ACE-Step's 5 Hz planner (1.7B, also 0.6B and 4B) | **done** for the 1.7B, live (2.34, and on the card 2.36); the 0.6B and 4B held to upstream on real weights 2026-11-23; `genres` refused as upstream does |
| E4 Lego, extract and complete tasks (need other checkpoints) | **done**, live (2.33; the base DiT is an add-on of the catalogue, 2.35); Heun and SDE samplers not built |
| E5 Push `main` to the fork | **done** (the latest docs commits wait for your go-ahead) |
| F (streaming the DiT from disk, LoRA training on streamed layers, AirLLM-style loading for MoE) | decided against |

### 3.4 Other open points

- **Catching up with upstream**: 1,412 commits behind. Merging them is a large job with conflicts in `openai_server.py`, `coli`,
  `family_registry.py` and the Makefile; decide whether to do it, or to cherry-pick what is wanted.
- **Qwen-Image editing**: Linux, ASan and UBSan runs; translated READMEs (it, ja, zh, id) for editing. (A real edit at the 1024 reference
  was done on the card 2026-11-25: 93.5 s against 51 s at 768, the same result to the eye, [qwen-image.md](qwen-image.md).)
- **Graphics card**: The text encoder of Qwen-Image is the one piece of the picture models still on the CPU; All of ACE-Step's stages run on it (2.36). Making room on the card **is
  built** (2.15, [router.md](router.md)): a model that would start on the CPU only because the
  card is full makes the router demote (qwen36 engines) or stop (the others) an idle holder of the card, but only one idle for 60 s.
  Checked live 2026-11-20: with the 4B and 8B rerankers idle, the embedding model loaded on the card and the 4B was stopped. A small
  model that started on the CPU gets the card when it frees up (2.28). A chat model, or a demoted one, gets it after 5 idle minutes (2.39, live). What is not built: putting the card back without a stop, and demoting engines other than `qwen36`.
- **Context**: E4B and the 26B show no `context_length` until they have run once; a per-model window would need a per-model setting
  in the router (today `CTX` and `Q36_MAXT` are per family, in the router's environment).
- **VS Code extension** (0.16.0 built, outside this repository): the old list is done or decided against. Attachments, presets and the key in
  SecretStorage are in (0.13.0); the reasoning switch per model is not needed (the gateway translates `reasoning_effort`); and `cache_slot` was
  decided against on 2026-11-24: the gateway already places each turn by its message prefix (`SlotLedger`) and the engine reuses what it has
  read (a 15.6k-token continuation took 2.4-3.4 s, a cold start 159 s), and what had broken that was the extension changing the start of the
  prompt, fixed in 0.4.1. A pinned slot only matters with `--kv-slots` above 1, which the router runs at 1. From 0.17.0 to 0.24.0 (built
  2026-11-24/25, `colibri-agent-connector-0.24.0.vsix`, not installed): `@file` mentions, an editable diff, warnings on shell commands, saved folder
  grants, a chat history, tool-call progress (the gateway side is 2.40), extension-host tests and the untrusted-workspace message. Still open, all in
  the roadmap of its README (`Roadmap`): a web search tool (skipped for now: needs a search source, a Brave key or a SearXNG address), the two
  Amiga items (Hunk/ADF files, more tools; skipped), and under "Ideas, not committed to" inline explain/fix code actions, MCP resources and
  prompts, and MCP servers that need OAuth.
- **ACE-Step**: nothing is open but the other planner jobs (the 0.6B and 4B planners and the SFT DiT were held to upstream on real weights 2026-11-23 and are catalogue add-ons, the sampler options are built, 2.37, with their dashboard controls, flow-edit is built, 2.38, and the extension's add-on Remove button, 0.16.0). The upstream handler once rewrote files in `ace-step-1.5` (weights untouched).
- **CI**: never run on GitHub. Turning it on is only worth it if you want Linux and sanitizer coverage.
- `docs/repo-deep-dive` holds a repository deep-dive that is not in `main`.
