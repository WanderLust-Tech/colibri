# Settings audit: what the models' own demos and cards offer, and what colibrì exposes (2026-12-05)

**Why.** The Space of Z-Image-Turbo has a "Time Shift" slider that colibrì had never offered (it read the checkpoint's value and stopped there); [it is a setting now](zimage.md). This is the same
look at the other models: for each family, the authors' demo (`app.py` of the Hugging Face Space), model card, `generation_config.json` / `scheduler_config.json`, pipeline signature and README,
against the engine flags, serve-protocol fields, API request fields, `coli` flags, dashboard controls and docs here. Five read-only passes, one per group of models; nothing was built, run or loaded.

**How much to trust it.** Each finding is marked **[checked]** when I read both sides myself afterwards (our code, and where it matters the upstream file), or **[reported]** when it rests on the
pass's own reading. Not readable: the FLUX.2-klein-9B card and scheduler (HTTP 401, gated; the 4B's and the public 9B Space's code were used), the Qwen3-ASR Space's `app.py`, the ForcedAligner Space,
the Hugging Face cards of ACE-Step. The authors' own documents sometimes disagree with each other (ACE-Step's `shift` default is 1.0 in its dataclass and 3.0 in its UI and docs); where they do, the UI value is taken.

## What to do first (cheap, and a real difference from the authors' own setup)

1. **ACE-Step: the time shift, again.** The authors' UI runs every DiT (turbo, SFT, base) at **shift 3.0** (range 1 to 5); colibrì's default is **1** (`acestep_serve.h`, `music_engine.py`), the library's dataclass value, and the **dashboard has no
   shift control and never sends one**. The API (`shift`) and `coli music --shift` have it. **[checked]** Before changing the default: A/B 1 against 3 on the real checkpoints, since the engine's oracles were captured at 1. The chip is the Z-Image one again.
2. **ACE-Step: loudness.** Upstream peak-normalises every song to **-1 dBFS**, up or down (`normalize_audio`, `enable_normalization=True`, `normalization_db=-1.0`); colibrì only divides a song whose peak is above 1 (`acv_normalize` in `acestep_vae.h`: "never amplified"),
   so a quiet song comes out quieter than from the official demo. **[checked]** An optional `normalization_db`, defaulting to upstream's, would close it; whether it is audible in practice was not heard.
3. **Chat models: sampling defaults.** A request that names no sampling gets temperature **0.7** and top_p **0.9** (`openai_server.py`, from `COLI_TEMP`, else 0.7; top_p fixed), and the dashboard sends 0.7. **[checked]** The authors recommend:
   Gemma 4 temperature 1.0, top_p 0.95, top_k 64 (the engine's top_k is already 64); Qwen3.6 thinking 1.0 / 0.95 / top_k 20 / presence_penalty 1.5, non-thinking 0.7 / 0.8 / 20 / 1.5, coding 0.6 / 0.95 / 20; Qwen3-Coder 0.7 / 0.8 / 20 / repetition 1.05. **[reported]**
   The engines read only the stop ids from `generation_config.json`, never its sampling. **[reported]** There are no presets on this router (no `presets.json`), so none of the above is offered; presets carrying these values are the cheapest route
   (the dashboard must be checked to apply a preset's temperature and length; one pass says `startFromPreset` does for those two).
4. **Qwen3.6 sampler gaps.** `top_k`, `min_p` and `repetition_penalty` are accepted and ignored; a non-zero `presence_penalty` or `frequency_penalty` is a **400** ("Token penalties are not supported yet"), and the Qwen3.6 card's own SDK example sends `presence_penalty=1.5`. **[checked]**
   Closing it needs a per-request seen-token set in the Qwen engine's sampler (`qwen36_sample.h` has temperature and top_p only) and a wider wire; small, but it touches the engine protocol. The preset editor in the dashboard suggests `frequency_penalty` and `presence_penalty`, which would make every request a 400. **[reported]**
5. **The output ceiling.** The router starts workers with no `--ngen`, so Qwen3.6 and Gemma get `interactive_max_output` **8192**, and a larger `max_tokens` is **clamped silently** to it (`openai_server.py`, "clamp to the server's --max-tokens cap"; the registry's `FamilyLimits(8192, 262144, 1024, 8192, ...)`). **[checked]**
   The Qwen3.6 card recommends 32768 (81920 for hard problems), so thinking mode is cut at 8192; the dashboard allows 32768 and sends 4096. Not observed on the live router (it needs a model loaded). Raising the limit, or saying in the answer that it clamped, is small.
6. **JoyCaption: the author's second control.** The official Space has an **Extra Options** checklist (27 sentences appended to the prompt: lighting, camera angle, watermark, JPEG artifacts, depth of field, "do not mention resolution"...) and a **name substitution** ("refer to them as {name}"),
   and **12** caption types; the dashboard's caption row has **6** modes (`caption.ts`; missing: e621, Rule34, Booru-like, Art Critic, Product Listing, Social Media Post) and no checklist. **[mode count checked; the rest reported]** The Space also differs from the dashboard's wording for the formal descriptive prompt ("Write a detailed description for this image."),
   and its sampling is temperature 0.6 / top_p 0.9 / 512 tokens against the dashboard's 0.7 / 4096 (this one is already noted in [joycaption.md](joycaption.md)). **[checked]**
7. **TTS sampling.** Qwen3-TTS's talker samples at temperature 0.9, top_k 50, repetition_penalty 1.05; the engine takes `temperature`, `max_frames` and `greedy` per request, but `speech_request` never carries them, so the API, `coli speak` and the dashboard cannot set them
   (`top_k` and `repetition_penalty` are constants in `qwen3tts.c`). **[reported; the engine side and the 0.9 / 50 / 1.05 constants checked]** The official Space does not expose them either; the official demo CLI does.

## Larger, or uncertain

8. **Qwen-Image-2.1-Turbo cannot be loaded.** Its checkpoint takes 8 steps with a `sample_sigmas` list in `model_index.json` and `use_dynamic_shifting: false`; the engine **exits** on a schedule that is not the dynamic-shift one and has no `sample_sigmas` handling. **[checked]**
   The architecture matches the installed model's (compared by the pass), and 8 steps is today's default cost, so it would be the authors' tuned schedule instead of a uniform one. Quality on our engine is unknown; it needs the download and a catalog entry.
9. **Prompt enhancement** (the Qwen Space defaults it ON; FLUX's Space has an upsampling checkbox): no rewrite step exists. Qwen's rewriter is a specific fine-tuned model, so a generic chat model is not the same thing. **[reported]**
10. **Qwen-Image size above 2048.** The authors' recommended sizes are 2048², 2400x1792, 1792x2400, 2528x1696, 1696x2528, 2752x1536, 1536x2752; the cap here is 2048, so only the square can be asked for. The decode's memory at that size would need checking. **[reported]**
11. **ASR over the API.** `/v1/audio/transcriptions` refuses `srt`, `vtt` and word timestamps (a Whisper client gets a 400), although `coli transcribe --srt/--words` chains the aligner on the client; the gateway could chain the two engines itself. Streaming ASR is documented as not done. **[checked]**
12. **ACE-Step variation controls:** `retake_variance` + `retake_seed` ("similar but different"), `batch_size` (several takes; only `n=1` here), and in the dashboard the bpm, key and time signature fields (the API has them). **[reported]**

## Smaller, noted

FLUX.2 klein *Base* (50 steps, CFG 4.0) and the `9b-kv` variant are not supported (the distilled models, which ignore guidance, are); the Qwen reference-picture limit is 4 against the authors' 10; `n > 1` is refused for images; ACE-Step's DCW scalers are fixed (0.05 / 0.02; upstream uses 0.02 / 0.06 with the planner on),
fade in/out, `latent_shift` / `latent_rescale`, custom timesteps, FLAC/MP3 output and `lm_repetition_penalty` are not offered; Qwen3.6 and Qwen3-Coder have no YaRN extension past 262144; Gemma 4's per-request image token budget is a server setting; the TTS `top_p` is inert at the model's own 1.0;
the ASR gateway never forwards `max_new` and caps a file at 900 s (the reference chunks 1200 s); the aligner's Korean cut is at spaces, not the reference's tokenizer.

## Parity (checked or reported, nothing to do)

Z-Image (this audit's origin, done). Embeddings and reranking: the query format, last-token pooling, dimensions and the reranker's yes/no prompt match the cards. TTS: speakers, languages, dialect swap, `instructions`, cloning (reference audio and text, x-vector only), saved voices, streaming.
ASR: language, context, greedy decoding, long-audio chunking (same algorithm). Aligner: units, 300 s limit. ACE-Step: all six tasks, steps, guidance, ADG, CFG interval, infer method, sampler mode, velocity norm and EMA, DCW on/off, cover and repaint controls, flow-edit, planner sampling.
Qwen-Image: steps 8 against the authors' 40 is a documented choice; `true_cfg_scale` is off in the authors' own Space too. FLUX.2 klein distilled: steps, sizes, multi-reference editing and the empirical schedule.
