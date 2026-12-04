# OpenAI-compatible API, KV contexts & web UI

## `coli serve`

`coli serve` keeps one model process loaded and exposes a text-only
OpenAI-compatible HTTP API. The gateway uses only the Python standard library;
inference still runs in the same dependency-free C engine.

```bash
cd c
COLI_MODEL=/nvme/glm52_i4 COLI_API_KEY=local-secret ./coli serve \
  --host 127.0.0.1 --port 8000 --model-id glm-5.2-colibri

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer local-secret' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.2-colibri",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

Implemented endpoints are `GET /v1/models`, `GET /v1/models/{model}`,
`POST /v1/chat/completions`, legacy `POST /v1/completions` and
`POST /v1/systemone`, colibri's one decision API ([systemone.md](systemone.md)):
the request and reply of TypeSafe's Jev API, scored by a language model through
its logprob channel or answered natively by a decision model such as
[Laya](laya.md),
[GLiNER2.5-Decide](gliner_decide.md) or [Clef](clef.md). Chat and
completion requests support JSON responses, SSE streaming, usage counts,
`max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, and up to four
custom `stop` sequences. `max_tokens` is a ceiling, not a target: when the
prompt leaves less room than the budget asks for, every engine clamps the
budget to what the context holds and the reply ends with `finish_reason:
"length"`; only a prompt that does not fit is refused, with
`context_length_exceeded` (#260, #1641). Stop sequences are removed from the response and end
generation early in both JSON and streaming modes.

A trailing `assistant` message *continues* that turn instead of starting a new
one: the prompt ends inside it, which is the official template rendered with
`add_generation_prompt=False`. This is on by default — a message list ending in a
non-empty `assistant` turn continues, the same contract as Anthropic's API — and
there is no request field for it, because a trailing assistant turn already says
"continue me" and a body extension would only be reachable by hand-written JSON
rather than from the clients that want it. The server-side switch
`COLI_CONTINUE_ASSISTANT=0` restores the old behaviour (fold the turn into a
completed one and append a fresh cue). Continuation is refused together with
`tools`/`tool_calls`, because the tool-call parsers read an assistant turn from
its start, and the turn must carry text not ending in whitespace: the template
strips trailing whitespace, so the model would resume from different bytes than
the ones sent. A family whose renderer has no open-turn shape yet falls through
to the old behaviour rather than erroring — though every shipped family supports
continuation today, Kimi K3 included (its open turn is framed engine-side, in
`kimi_k3.c`, not derived in the gateway renderer).

A continuation resumes from the exact bytes you send, which makes the split
point part of the prompt. Splitting mid-word puts the model at a token boundary
it would not have produced itself, and the first generated token is conditioned
on that split: measured on GLM-5.3-Flash, `The capital of France is Par`
completes to `París`, not `Paris` — deterministically, across every effort level
and both endpoints. The continuation is real (the model finished the partial
word rather than restarting, which is the behaviour this feature exists for);
the spelling is an artefact of where the split fell. This is inherent to
resuming from an arbitrary byte offset rather than specific to this engine, and
it is the same hazard as the trailing whitespace above — in the one form that
cannot be refused, because splitting mid-word is sometimes exactly what the
caller wants. Split at a token-ish boundary when the spelling matters. The extension
`x_colibri_ignore_leading_stop: true` discards leading stop sequences until
the first non-whitespace response content, which is useful for local templates
that occasionally emit a role marker before the answer; strict OpenAI stop
behavior remains the default for client-provided sequences. GLM chat requests
with no client `stop` automatically use the template's `<|user|>` and
`<|observation|>` role markers, patiently ignoring only leading markers; this
prevents a model-completed turn from silently generating a new user or tool
turn. Inkling chat and legacy completion requests receive no implicit GLM stop
sequences. The extension
`enable_thinking: true` enables GLM-5.2's reasoning block; the standard
`reasoning_effort` field also enables it unless set to `none`.

On Qwen3.6 the extension `preserve_thinking` is the official template's kwarg of
the same name: past assistant turns keep their `<think>` block, with the
`reasoning_content` the client sends back, empty when it sends none. It
defaults to `true` when thinking is off and to `false` when it is on. With
thinking off, the empty block is the one each past turn was generated after,
so a client that resends only `content` sends the history the engine already
holds and the KV prefix is reused instead of prefilled again (#1759). With
thinking on a standard client drops the reasoning, the history cannot match
either way, and the template's default applies; a client that sends
`reasoning_content` back can set `preserve_thinking: true` to get the reuse
too. Both values render byte for byte like the official `chat_template.jinja`.

The server serves one generation at a time: the model stays in one persistent
process, so concurrent HTTP requests queue instead of loading duplicate model
copies. Tool calling depends on the active engine; see the support matrix below.
Images and token penalties return an explicit error rather than being silently
ignored. The OpenAI-compatible endpoints request log probabilities only from a
glm engine (see below); on every other engine such a request is refused with a
named error, never silently ignored. `seed` is accepted and ignored (see
below). Audio is accepted only by Inkling checkpoints with audio support. The
default bind address is localhost; set `COLI_API_KEY` before exposing the
server beyond the machine.

Request bodies must fit within 4 MiB and the running Python JSON parser's
limits. An integer or nesting depth the runtime cannot parse receives HTTP
400 before engine work; the gateway preserves the runtime's limits.

The hosted-platform bookkeeping fields `store`, `metadata`, `service_tier`,
`user`, `safety_identifier`, `parallel_tool_calls`, `prompt_cache_key`,
`verbosity`, `web_search_options`, `moderation`, and
`stream_options.include_obfuscation` are accepted and intentionally ignored:
they have no local equivalent and do not affect generation. Unsupported
result-shaping requests are refused explicitly: `best_of` values above 1, a
non-empty `logit_bias`, and `suffix` infill. The optional `modalities` array
accepts text output only; malformed values and requests for other output
modalities receive a named 400 rather than silently returning text.

### `seed`

`seed` is accepted (not rejected) for OpenAI-API request-shape compatibility;
the value is not validated. This server sends no per-request seed on the
wire, so the value has no effect at any temperature.

### Log probabilities and prompt echo

`/v1/completions` accepts the legacy integer `logprobs` (**0–32**; 0 means no log
probabilities at all, see below; the upper bound is the engine's top-32 read-out
interface, and anything above 32 is a named 400) and boolean `echo`;
`/v1/chat/completions` accepts boolean `logprobs` plus integer `top_logprobs` (0–32) and
returns `choices[].logprobs.content[]` (`{token, logprob, bytes, top_logprobs}` per
generated token) — chat has no `echo` concept and rejects one with a 400. Each endpoint
takes the OpenAI request shape for it and refuses the other's by name. A non-boolean
`echo` is a named 400 (`invalid_value`) on both endpoints, independent of whether
`logprobs` is requested at all. On chat, `top_logprobs` is type- and range-checked even
when `logprobs` is false or absent, so a malformed `top_logprobs` is a named 400 whether
or not the gate it would feed is open; a valid `top_logprobs` with `logprobs` off remains
a documented no-op.

The zero semantics are explicit, not a truthiness accident: on `/v1/completions`,
`logprobs: 0`, `false` and `null` all mean **no log probabilities** (the request succeeds
with `choices[].logprobs: null`, exactly as if the field were omitted), while boolean
`true` is a named 400 — the legacy field is an integer count, and a boolean carries no
count. On `/v1/chat/completions` the field is a boolean gate (`null` behaves like `false`;
any integer is a named 400). `echo: null` normalises to absent on both endpoints, so a
client that serialises its whole request model with nulls is never refused for a field it
did not mean to set. `logprobs` together with `stream` is a named 400: per-delta log
probabilities are not built.

`/v1/completions` with `echo: true` returns the full legacy `logprobs` object (`tokens`,
`token_logprobs`, `top_logprobs`, `text_offset`) covering the echoed prompt plus any
generated tokens, and `text` itself is the reconstructed prompt followed by the completion
(the standard OpenAI legacy behavior for `echo: true`) rather than the completion alone;
`echo: true` without an active `logprobs` request is a named 400 (`echo` requires
`logprobs`): the prompt echo is built out of the engine's per-token records, so without
them there is nothing to echo, and a request that asks for one is told so rather than
served without it. Echoing a prompt with no logprobs at all is offered as a separate
proposal. `text_offset` is a character offset into
that same returned `text` string, always counted from 0 — including when `echo` is false,
where `text` holds only the completion and the offsets describe only that text, not a
position within the (unreturned) prompt.

`"".join(tokens)` is the returned `text`: where a `stop` sequence matches partway through
a token, that token's `tokens` entry is truncated to the characters actually emitted (a
`stop` of `"lo"` against a token decoding to `"Hello"` reports `"Hel"`), rather than being
dropped or reporting characters the client did not receive. On chat, a truncated entry's
`bytes` — and its `top_logprobs` entries' `bytes` — are truncated with it, to the UTF-8 of
the characters that entry reports. An entry that was not truncated keeps its frame's own
payload, which need not be the encoding of its `token`: a frame carrying only part of a
multi-byte codepoint reports `token: ""` with that frame's bytes.

The requested top-k table is **unsorted** on the wire — do not assume the first entry is
the argmax. Per-token values are printed by the engine to six decimal digits of precision.
Non-finite values (a degenerate all-`-inf` logit row, say) serialize as JSON `null`, never
a clamped number.

These endpoints request the numeric per-token channel only from a glm or a MiMo engine,
the two that read out every prompt position `echo` needs; on every other engine the
request returns a named 400 rather than being silently ignored. That is a
statement about what these endpoints request, and about nothing else.

Known limitations, current build:

- **Cost.** Requesting `logprobs` at all — completions or chat, `echo` or not — asks the
  engine for a full read-out pass over the whole prompt, because the request carries one
  opt-in and not a separate "echo" one. Such a request normally forfeits prefix-cache
  reuse. There is no cap on prompt length for it, so a very long prompt pays a
  correspondingly large one-shot cost.
- **Waiting.** A logprobs request waits for the engine exactly as any other request waits.
  An engine that never acknowledges the submission — one older than this extension, or one
  whose parser disagrees about the header's shape — leaves the request waiting, as it
  would through a cold prefill. There is no separate bounded wait for the opt-in. A request
  whose per-token frames could not be read waits the same way: the turn belongs to the
  engine until it sends a terminal frame, so the refusal below is delivered then rather
  than the moment the unreadable frame arrives. The engine is sent one stop when that
  happens, so the turn does not spend the rest of its budget on a response nobody receives.
- **Cancellation.** A cancel may not take effect until the read-out this request asked for
  has finished, so the window in which a disconnect goes unnoticed is wider on a long
  prompt than it is without `logprobs`.
- **Alternative-token labels.** `top_logprobs` entries for candidate token ids other than
  the position's own actual token are not decoded text (no server-side tokenizer exists, by
  design) — they are labeled `<token_id:N>`. Only the position's own token, identified by
  an exact logprob match rather than by id, gets its real decoded text.
- **The sampled token is not guaranteed to appear in its own `top_logprobs` table.** The
  engine's numeric channel reports the top-k candidates by its own read-out; if the chosen
  token falls outside that table, no entry represents it, and the response's
  `token_logprobs`/`logprob` field is still the chosen token's own value read from the
  frame directly, not looked up in the table.
- **The arrays describe the text the client received, exactly, and nothing beyond it.**
  Every generated token is located in the returned text by its span in the raw engine
  stream, so the stage that consumed a character decides how much of that token's entry
  reaches the array: a token a matched `stop` cut partway through reports the characters
  that were emitted, and generated text that does not reach `message.content` — reasoning,
  template markers, tool-call syntax, a swallowed role marker — is not described there.
  Reasoning, template and tool-call tokens are therefore not described by
  `logprobs.content`; a separate field for the full stream is proposed separately. On
  every response that carries logprobs, `"".join(tokens)` is the returned `text` and
  `"".join` over `logprobs.content` is `message.content`. When the engine's records cannot
  support that — they stop short of the generated text, or none arrive at all — the
  request is refused by name rather than answered with arrays describing a prefix.
- **Engine-side faults are named, not generic.** When the engine's per-token records cannot
  answer the request, the 5xx body carries a `code` saying what the engine did:
  `engine_logprob_tail_malformed` (a numeric tail this server cannot read — it fails that
  one request and no other), `engine_echo_position_malformed` (an unreadable prompt-echo
  position, which is a different field of the same frame),
  `engine_duplicate_logprob_candidate` (a top-k table repeating a candidate at one
  position), `engine_logprob_records_incomplete` (records that stop
  short of the generated text, none at all, or — under `echo` — no prompt-echo records,
  any of which would leave the arrays describing a prefix), and
  `engine_pinned_prefix_not_echoed` (a KV slot holding a pin snapshot, so the echoed
  positions would not start at 0). No logprobs-bearing response is ever a truncated or
  half-described 200.
- **Server-side buffering.** A request that asks to see the echoed prompt (`echo: true` on
  `/v1/completions`) has its full echo table held in memory for the request's lifetime; no
  streaming is allowed together with `logprobs`, so that hold is bounded by one
  non-streaming response. A logprobs request that does not ask for the echo — all of chat,
  and every `echo: false` completion — retains nothing: the engine still sends an ECHO frame
  for every prompt position, and they are dropped as they arrive rather than held.

### Tool-calling support

| Engine | OpenAI `tools` | Anthropic `tool_use` | Native format |
|---|---|---|---|
| GLM-5.2 (`colibri`) | yes | yes | `<tool_call>` blocks |
| GLM-5.3-Flash | yes | yes | `<tool_call>` blocks, with the 5.3 declaration block |
| DeepSeek V4 | yes | yes | native DSML tool-call blocks |
| DeepSeek V4.1 | yes | yes | the checkpoint's own DSML format (`<｜DSML｜ calls>` blocks, `<tool_result>` replies) |
| Inkling | no | no | active tool declarations/choices return HTTP 400 |
| Kimi K3 | yes | yes | native XTML `tools`/`call`/`argument` blocks (#1143) |
| MiMo-V2.6 | yes | yes | native `<tools>` / `<tool_call>` blocks |
| Qwen3.6 and Qwen3-Coder (family `qwen36`) | yes | yes | native `<tool_call>`/`<tool_response>` blocks, the same XML-ish form as Qwen3.8; Qwen3-Coder's own `<function=…><parameter=…>` calls inside them |
| Qwen3.8-Flash-Next | yes | yes | native `<tool_call>`/`<tool_response>` blocks |
| Gemma 4 | yes | yes | native `<|tool>` declarations, `<|tool_call>call:f{key:<|"|>value<|"|>}` calls and `<|tool_response>` results; pictures (`image_url`) on every size, WAV audio (`input_audio`) on the E2B and E4B |
| JoyCaption Beta One | no | no | active tool declarations/choices return HTTP 400 (a captioner: Llama 3 turns, no tool syntax) |
| OLMoE | no | no | active tool declarations/choices return HTTP 400 |

The columns above and below are held to the code: `c/tests/test_family_registry.py` asks each family's renderer whether it
accepts tools, and `c/tests/test_api_matrix_docs.py` fails when a table here disagrees with the registry.

### Progress of a tool call being written

The gateway holds a tool call back while the model writes it and parses it from the whole reply when generation ends (so the `tool_calls` a stream ends with are always whole and correct). A long call, a big file in `write_file`, therefore showed a streaming client nothing but empty keepalives for minutes. A client that sends `X-Colibri-Progress: 1` with a streamed chat request that has `tools` now also gets an SSE *comment* about once a second while a call is written:

```
: colibri-tool {"chars":3412,"name":"write_file"}
```

`chars` is how much of the call's text has been written; `name` is the tool it names, read from what is written so far, and `null` until that can be read. A comment line is ignored by every SSE parser that does not look for it, adds no JSON event and changes nothing in the stream, and a client that does not send the header (or sends anything but `1`) gets the same stream as before, byte for byte. Not for engines that send tool calls on a side channel (Kimi K3). `COLI_TOOL_PROGRESS_GAP` (seconds, default 1) sets the time between two comments. The VS Code extension (0.22.0) uses it for its status line.

### What else each engine takes

| Engine | `response_format` accepted | Pictures in | Audio in |
|---|---|---|---|
| GLM-5.2 (`colibri`) | yes, as a speed-up only: the grammar's forced spans are drafts the model then verifies, so nothing constrains the output and it is not guaranteed to be JSON ([grammar-draft.md](grammar-draft.md)) | no | no |
| GLM-5.3-Flash | no (HTTP 400) | yes | no |
| DeepSeek V4 | no (HTTP 400) | no | no |
| DeepSeek V4.1 | no (HTTP 400) | yes | no |
| Inkling | no (HTTP 400) | no | DMel frames, command line only |
| Kimi K3 | no (HTTP 400) | no | no |
| MiMo-V2.6 | no (HTTP 400) | yes | no |
| Qwen3.6 and Qwen3-Coder (family `qwen36`) | yes, constrained: only tokens that keep the answer inside the grammar are chosen, so it is valid JSON ([json-mode.md](json-mode.md)) | yes, when the checkpoint ships a vision tower | no |
| Qwen3.8-Flash-Next | no (HTTP 400) | yes | no |
| Gemma 4 | yes, constrained: only tokens that keep the answer inside the grammar are chosen, so it is valid JSON ([json-mode.md](json-mode.md)) | yes, on every size | WAV in a chat message (`input_audio`), E2B and E4B only |
| JoyCaption Beta One | yes, constrained: only tokens that keep the answer inside the grammar are chosen, so it is valid JSON ([json-mode.md](json-mode.md)) | yes, up to 8 a conversation, each read at the start of the user message that holds it (the model was trained on one) | no |
| OLMoE | no (HTTP 400) | no | no |

"Pictures in" means the gateway can expand them for the family; whether the checkpoint being served loaded its vision tower is
the engine's word (`GET /v1/models`, `input_modalities`; `context_length`, in tokens, is the window it serves with, for the engines that
say: Gemma 4 and Qwen3.6/Qwen3-Coder). Speech to text has its own route on the Gemma E2B and E4B
([below](#speech-to-text-v1audiotranscriptions)), and the Qwen3-Embedding models have `/v1/embeddings`
([below](#embeddings-v1embeddings)) and the Qwen3-Reranker models `/v1/rerank` ([below](#rerank-v1rerank)). There is no `/v1/responses`. Text to speech is [`/v1/audio/speech`](#text-to-speech-v1audiospeech) and speech to text `/v1/audio/transcriptions`; chained with a chat model they are the [voice loop](voice-loop.md).

On supported engines, pass OpenAI `tools` and optionally `tool_choice` to
`/v1/chat/completions`. The Anthropic endpoint translates `tools`,
`tool_use`/`tool_result`, and the `auto`, `any`, `none`, and forced-tool choice
modes into the active engine's native prompt and back into protocol responses.
Protocol support does not guarantee that every quantized model emits valid
tool syntax; `COLI_TOOL_SALVAGE=1` is an opt-in recovery path for malformed GLM
int4 tool calls. DeepSeek V4 uses its strict native DSML parser instead.

`tool_choice: "required"` is a prompt-level instruction, not a sampling
constraint. Every renderer that offers a tool block appends the same one line to
it, and no renderer filters tokens or forces the sampler, so a model that
answers in prose anyway has done nothing the API said was impossible.
Grammar forcing is not a remedy: that path feeds a draft the engine then
verifies, so a schema the engine cannot compile costs the speedup and nothing
else. An engine with no tool block to attach the instruction to (Inkling, OLMoE
without `COLI_TOOL_FALLBACK=1`) answers HTTP 400 rather than accept the choice
and ignore it.

A forced choice, `tool_choice: {"type": "function", "function": {"name": …}}`,
is applied per engine and the engines do not agree on how: some narrow the
offered tools to the named one, some keep the full list and name the tool in
prose instead, and some (Qwen3.6, Qwen3.8) do neither. Read the rendered prompt
rather than assuming the request was honoured.

For GLM calls that will execute tools, an OpenAI chat request may set
`"strict_tool_calls": true`. This opt-in accepts only complete `<tool_call>`
blocks whose function and arguments match the declared tool schema. It returns
HTTP 502 with code `invalid_model_tool_call` for incomplete, duplicate, unknown,
or invalid arguments and for a tool call cut off by the generation limit. It
never recovers or salvages a malformed call. The default recovery behavior is
unchanged. Strict mode currently requires `stream: false` and does not support
`logprobs`; these combinations receive HTTP 400 before generation.

When a reverse proxy or MagicDNS hostname preserves a public `Host` header,
trust that exact hostname with repeatable `--allowed-host` options. The
comma-separated `COLI_ALLOWED_HOSTS` environment variable is equivalent:

```bash
COLI_ALLOWED_HOSTS=llm.example.com ./coli serve --model /nvme/glm52_i4
# or: ./coli serve --model /nvme/glm52_i4 --allowed-host llm.example.com
```

Only configure hostnames or IP addresses you control; there is no wildcard.
This setting extends the DNS-rebinding allowlist and is independent of CORS and
API-key authentication.

Browser access from the Vite development server and Tauri local origins is
enabled by default. Repeat `--cors-origin https://your-ui.example` to allow
another exact origin, or use `--cors-origin '*'` only on a trusted local
network.

The engine owns its KV contexts, so HTTP generation uses a bounded FIFO
admission queue instead of pretending to run unsafe parallel sequences.
Configure it with `--max-queue N` (default 8) and `--queue-timeout SECONDS`
(default 300), or the `COLI_MAX_QUEUE` / `COLI_QUEUE_TIMEOUT` environment
variables. Saturated and timed-out requests receive OpenAI-shaped HTTP 429
errors before streaming headers are sent. With `--max-queue 0`, a request
pinned to an occupied KV slot is rejected immediately even if another slot
is free. Queue deadlines are checked before slot assignment: an expired
waiter receives `queue_timeout` even if a slot is now available. `GET /health` exposes
active/queued/completed/rejected counters, and successful generation responses
include `x-colibri-queue-wait-ms`.
Requests targeting any slot may use a free slot not reserved by earlier waiters.
An earlier pinned request keeps priority for its target; an earlier any-slot
request keeps priority across all slots. A full waiting queue does not reject
a request that can immediately take an unreserved free slot; the queue limit
bounds waiting requests, independently of active capacity.

## Settings inside pictures and songs

A finished picture is a PNG with one `iTXt` chunk named `colibri` before the pixels, and a finished song is a WAV with a
`LIST`/`INFO` chunk after the samples whose `ICMT` comment is the same kind of record. The record is JSON: `app` (`"colibri"`),
`version` (1), `kind` (`"image"` or `"music"`), `model`, `prompt`, `seed`, `steps`, then `width` and `height` (a picture; `edit` is
how many pictures an edit started from) or `lyrics`, `language`, `duration`, `shift`, `bpm`, `key`, `time_signature` and `task` (a
song). Fields the request did not set are left out. The bytes are the same in the response (`b64_json`, the WAV download) and in
the saved file. A server started with `COLI_MEDIA_META=0` writes neither.

## The kept pictures and songs (library)

The server keeps every finished picture in `~/colibri-images` and every song in `~/colibri-music` (`COLI_IMAGE_DIR`,
`COLI_MUSIC_DIR`; [qwen-image](qwen-image.md#where-the-images-go), [acestep](acestep.md)). Two routes, on `coli serve` and `coli router`
alike, list and serve those two folders and nothing else; both need the key like everything under `/v1/`.

`GET /v1/library` lists them, newest first, with `kind` (`images` or `music`), `limit` (1 to 200, default 50) and `offset`:

```
{"object": "list", "total": 112, "has_more": true, "data": [
  {"kind": "images", "name": "20261116-153012-a-red-fox-s42.png", "url": "/v1/library/images/20261116-153012-a-red-fox-s42.png",
   "bytes": 1204331, "modified": 1795000000, "width": 768, "height": 512,
   "settings": {"app": "colibri", "kind": "image", "model": "qwen-image-2.1-colibri", "prompt": "a red fox", "seed": 42, "steps": 8, ...}},
  {"kind": "music", "name": "...-s7.wav", "url": "...", "bytes": 5760044, "modified": 1794990000, "duration": 30.0,
   "sample_rate": 48000, "channels": 2, "settings": {...}}]}
```

The size, the length and `settings` are read from the file's own header ([settings inside pictures and songs](#settings-inside-pictures-and-songs)),
never from its pixels or samples, so a long list is cheap. A file with no record (a picture from somewhere else) is listed without
`settings`. `GET /v1/library/{kind}/{name}` is the file, with `Cache-Control: private, max-age=86400` (a kept file is never
overwritten) and byte ranges, so a player can seek. A page cannot put the key on an `<img src>`, so it fetches the file with the
`Authorization` header and shows the bytes from a blob.

Only a plain file of the right kind directly inside the folder is served. A name with `..`, a separator or a drive letter, one
that is a link out of the folder, or one that is not there is the same 404. The answer to a picture or song request also says
which file it kept: `colibri.file` in the JSON (absent when the server keeps nothing).

## Background jobs

A picture can take an hour, and asked for the usual way it is one request: closing the tab, a browser that put the page to sleep or an
editor that reloaded cancels it. Add `Prefer: respond-async` to `POST /v1/images/generations`, `POST /v1/images/edits` or
`POST /v1/audio/music` on a `coli router` and the router answers at once with `202 Accepted`, a `Location` header and the job, then
makes the picture apart from the connection:

```
POST /v1/images/generations        Prefer: respond-async        X-Colibri-Job-Id: fox-1   (optional)
{"model": "qwen-image-2.1-colibri", "prompt": "a red fox", "size": "768x512", "steps": 8, "seed": 42}

202 Accepted     Location: /v1/jobs/fox-1     Preference-Applied: respond-async
{"id": "fox-1", "object": "job", "kind": "image", "model": "qwen-image-2.1-colibri", "status": "queued", "position": 1,
 "created": 1795000000, "started": null, "finished": null, "endpoint": "/v1/images/generations",
 "request": {"prompt": "a red fox", "size": "768x512", "steps": 8, "seed": 42}}
```

Everything about the request is checked before the 202 (an unknown model is the usual 404, not a failed job); a chat is a 400, since it is
answered while the connection is open. The request body is otherwise the same as ever. `stream`, `partial_images` and `response_format`
are ignored: the job follows the engine's progress itself and its result is a kept file.

| Route | |
|---|---|
| `GET /v1/jobs` | The jobs, newest first: `status` (`queued`, `running`, `succeeded`, `failed`, `cancelled`), `limit` (1 to 200, default 50), `offset`. |
| `GET /v1/jobs/{job}` | One job. 404 for an id nobody has (or older than the 200 kept). |
| `POST /v1/jobs/cancel` | `{"id": ...}`. |

A job is **queued** (with its `position`, 1 is next), **running** (with `progress`: `stage`, `step`, `steps`, `elapsed`, when the engine reports
it) and then **succeeded** (with `result`: `file`, `url` for `GET /v1/library/...`, and the size, seed, steps or length), **failed** (with
`error`: `code`, `message`) or **cancelled**. A page that was closed asks `GET /v1/jobs/{job}` again whenever it likes; nothing needs the
connection that made the request.

- **One at a time.** A picture or song takes the whole machine, so jobs run one after another, in order, behind any chat that is already
  waiting (they go in the router's low-priority lane, [router](router.md#priority)). Waiting jobs cost nothing but a record; 32 may wait at once,
  then a new one is a 429.
- **Cancel is one call in every state** and never an error for a job that is past help. A waiting job is removed and never runs. A running one has
  its connection to the model closed, and the model stops computing at once (as when a client that was waiting leaves). A finished job, or an
  id nobody knows, answers `{"cancelled": false, "status": "succeeded"}` (or `null`).
- **Resubmitting is safe.** Name the job yourself with `X-Colibri-Job-Id` (1 to 64 letters, digits, `_`, `-`); the same id again answers the
  job already there and starts nothing, so a retry after a dropped answer does not make a second render.
- **The list survives a restart.** Every change of state is appended to `jobs.jsonl` beside the router's other state (`COLI_JOBS` moves it;
  the 200 newest are kept). A job that was waiting or running when the router stopped is not coming back, because its model went with it: it is
  read back as `failed` with the code `router_restarted`.
- **The result is a file.** The model keeps every finished picture and song ([library](#the-kept-pictures-and-songs-library)); a job points at it.
  A model that was told to keep nothing (`COLI_IMAGE_SAVE=0`) still leaves a background job its file, because nobody holds the connection to take
  the picture from.
- With a [request log](request-log.md), the end of a job is a line of its own (`job`, the status, the seconds), since the request that asked for it
  only got the 202.

## Which features this server has

`GET /health` with the API key carries a `features` block, so a client (the dashboard, the editor extension) can hide a control
the server lacks instead of finding out from a 404. The client and the server are installed apart, so either can be the newer
one: a server that predates the block has no `features` at all, and a client then asks and treats a 404 as "not here". Without
the key `/health` still says only `{"status": "ok"}`.

```
"features": {"api": 1, "router": true, "installed_models": true, "model_switch": "load", "model_unload": true,
             "model_settings": true, "model_install": true, "presets": true, "request_log": false, "server_log": true, "priority": true,
             "library": true, "jobs": true, "json_mode": true, "cached_tokens": true}
```

| Name | Meaning |
|---|---|
| `api` | The version of this list. It goes up only when a name changes its meaning; new names are added without it. |
| `router` | True for `coli router` (several models on one port), false for `coli serve`. |
| `installed_models` | `GET /v1/models/installed` answers. |
| `model_switch` | `POST /v1/models/switch`: `load` starts the model beside the others (a router), `restart` replaces the one served. |
| `model_unload` | `POST /v1/models/unload`: a router only. |
| `model_settings` | `GET` and `POST /v1/models/settings`: a router started with a settings file. |
| `model_install` | `GET /v1/models/catalog`, `POST /v1/models/install`, `/install/cancel`, `/uninstall`, `GET /v1/models/installs`: models fetched and removed through the API ([model install](model-install.md)). |
| `presets` | `GET` and `POST /v1/presets`: a router started with a presets file ([presets](presets.md)). |
| `request_log` | `GET /v1/requests`: a router started with a request log ([request log](request-log.md)). |
| `server_log` | `GET /v1/logs`: the router's own output and its models' ([router](router.md)). |
| `priority` | The `X-Colibri-Priority` header, and pictures and songs waiting behind a chat ([router](router.md#priority)). |
| `tags` | The `X-Colibri-Tags` header, and `?tag=name:value` on `GET /v1/requests` and `GET /v1/jobs`: a router only ([client tags](#client-tags)). |
| `jobs` | `Prefer: respond-async` on pictures and songs, `GET /v1/jobs`, `GET /v1/jobs/{job}`, `POST /v1/jobs/cancel`: a router only ([background jobs](#background-jobs)). |
| `library` | `GET /v1/library` and `GET /v1/library/{kind}/{name}`: the kept pictures and songs ([library](#the-kept-pictures-and-songs-library)). |
| `json_mode` | `response_format` of `json_object` or `json_schema` ([JSON mode](json-mode.md)). |
| `cached_tokens` | `usage.prompt_tokens_details.cached_tokens`: how much of the prompt was already in the cache. |

What the loaded model can do (pictures, music, speech, tools, its context window) is not here: it changes with the model, so
it is in `capabilities` and on the model card of `GET /v1/models`.

## Client tags

`X-Colibri-Tags` puts a few labels of the client's own on a request, so what it did can be found again by chat or by app:

```
X-Colibri-Tags: {"app": "dashboard", "chat": "c-7f3a"}
```

A JSON object of at most 8 names (a letter, then letters, digits, `_`, `.` or `-`, up to 32), each value a string of up to 120 characters
with no control characters, a number or true/false; the whole header up to 1024 bytes. A router (`coli router`) writes them on the request's
line in the [request log](request-log.md), keeps them on a [background job](#background-jobs) (`tags` in the job, also once it has finished)
and lists by them: `GET /v1/requests?tag=chat:c-7f3a` and `GET /v1/jobs?tag=chat:c-7f3a`, where more than one `tag` must all match (compared
as text; only the first colon splits). The model never sees them. A header that does not fit is a `400` with code `invalid_tags` that says
what to change, before anything loads; a `tag` filter that is not `name:value` is a `400` too. The dashboard sends `app` and a `chat` per
conversation, and its Requests tab shows them and lists a chat's requests when its tag is clicked.

## Giving the graphics card back (`/v1/demote`)

`POST /v1/demote` (a model server, `coli serve`: the router sends it to a worker, a client does not need it) asks an idle
model that runs on the graphics card to give the card back and carry on on the CPU. It answers `200` with
`{"demoted": true, "reason": null}`, or `{"demoted": false, "reason": "..."}` and nothing changed: a request is running or
waiting (it never waits for one), the model is not on the card, or its engine cannot (only `qwen36`, the Qwen3 and Qwen3.5/3.6
models, can today). It takes seconds: the engine reads back into RAM the dense weights only the card held. It cannot be
undone: the model stays on the CPU until it is stopped, and the next start looks at the card again. The router does this by
itself when a model about to start would otherwise go to the CPU because an idle one holds the card ([router](router.md));
the engine's half is the `DEMOTE` frame ([serve protocol](serve_protocol.md)).

## Prometheus metrics

`GET /metrics` returns Prometheus text exposition (version 0.0.4). When an
API key is configured, supply the same `Authorization: Bearer ...` or
`x-api-key` header used for generation; missing or invalid credentials return
401. Without an API key, the endpoint follows the server's usual unauthenticated
access policy. Metrics contain no prompts, model paths, or request-ID labels.

All names start with `colibri_scheduler_`:

| Suffix | Type | Meaning |
|---|---|---|
| `active`, `queued`, `capacity`, `max_queue` | gauge | Admitted requests, waiters, KV slot capacity, and queue limit |
| `admitted_total` | counter | Requests admitted to a KV slot |
| `completed_total` | counter | Admitted requests that returned normally |
| `failed_total` | counter | Admitted requests that raised an error, excluding `ClientCancelled` |
| `rejected_total`, `timed_out_total` | counter | Queue-full refusals and queue timeouts |
| `cancelled_total` | counter | Cancellations detected before admission or during admitted work |
| `queue_wait_seconds` | histogram | Wait until admission, for admitted requests only |
| `slot_duration_seconds` | histogram | Slot occupancy until completion, failure, or cancellation |
| `first_output_seconds` | histogram | Engine-call start to first nonempty text or tool-output callback |
| `engine_call_seconds` | histogram | Duration of each finished engine generation call, including failure/cancellation |

Histogram buckets are 0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 300 seconds,
and `+Inf`; each histogram exposes `_bucket`, `_sum`, and `_count`.
Counters reset when the gateway restarts. Collection does not call the engine
or consume a generation slot. `failed` is also included in `/health`'s
authenticated scheduler snapshot; failures no longer increment `completed`.

Cancellation is checked before acquiring an available KV slot, including when a
waiting request wakes as capacity becomes free. A request cancelled at this
point increments `cancelled_total`, but not `admitted_total`, and contributes
no admission-wait or slot-duration sample. Queue-full and scheduler-closed
checks can still reject a request before the cancellation check is reached.


The engine-call histograms exclude admission queue wait and prompt rendering.
First output is observed before the gateway's stop filtering, reasoning split,
or HTTP serialization: it can be reasoning or tool data, not necessarily
user-visible answer text. Empty callbacks, ACCEPT frames, and SSE keepalives do
not count. Calls that finish or fail without output add no first-output sample;
a failure after output retains that sample. Engine-call duration includes callback
processing and response writes during generation. One request can invoke the
engine multiple times (for example System One scoring), so these histogram counts are
engine calls, not HTTP request counts.

These are gateway observations, not end-to-end client TTFT, per-token latency,
or GPU kernel measurements. Output callbacks need not correspond one-to-one to
tokens. Slot occupancy includes any response handling while the slot is held. Validation/authentication failures before admission are not counted.
`completed` means the admitted handler returned normally, not that the client
received every response byte. Request exceptions can include client input or
transport errors as well as engine failures.

Example PromQL for the admitted-request queue-wait p95:

```promql
histogram_quantile(0.95, sum by (le) (rate(colibri_scheduler_queue_wait_seconds_bucket[5m])))
```

## Anthropic-protocol endpoint (`/v1/messages`)

The same server also speaks the **Anthropic Messages API**, so clients that only talk
to Anthropic endpoints — Claude Code, the Anthropic SDKs — work against colibri
without a shim. Nothing to enable: `/v1/messages` is served alongside
`/v1/chat/completions` on the same port.

```bash
curl http://127.0.0.1:8000/v1/messages \
  -H 'x-api-key: local' -H 'content-type: application/json' \
  -d '{"model":"glm-5.2-colibri","max_tokens":128,
       "messages":[{"role":"user","content":"Hello"}]}'
```

For Claude Code, point it at the server and give it any non-empty key:

```bash
export ANTHROPIC_BASE_URL=http://localhost:8000
export ANTHROPIC_API_KEY=local            # only enforced if you set COLI_API_KEY
export ANTHROPIC_MODEL=glm-5.2-colibri
claude
```

Supported on every served architecture: system prompts (string or text blocks),
multi-turn `user`/`assistant` messages, streaming with the full named-event
sequence (`message_start` → `content_block_*` → `message_delta` → `message_stop`,
plus protocol `ping` keepalives during long prefills), `stop_reason`, Anthropic
`usage` field names, and `x-api-key` authentication (`Authorization: Bearer`
also works). The gateway renders each request with the active engine's native
chat template; GLM, Inkling, Kimi K3, Qwen3.8, OLMoE, and DeepSeek V4 prompts are not
interchangeable. Where the engine exposes a reasoning mode, extended thinking
is enabled with `{"thinking": {"type": "enabled"}}` and translated to that
architecture's reasoning protocol; OLMoE disables it explicitly.

Tool use follows the per-engine matrix above. Unsupported engines reject active
tool declarations and choices explicitly instead of feeding another
architecture's markers to an incompatible tokenizer.

Not supported, and refused explicitly rather than ignored: `stop_sequences`,
`top_k`, and non-text content blocks (images, documents). Errors use Anthropic's own
`{"type":"error","error":{...}}` envelope on this path. Architecture-local
features that have not been wired to this protocol are likewise rejected with
an explicit error.

A trailing `assistant` message continues that turn by default on both the
Anthropic- and OpenAI-compatible endpoints (`COLI_CONTINUE_ASSISTANT=0` restores
the old behavior, where this endpoint appended a fresh cue). Note this changes
what an existing Anthropic client sees on `/v1/messages`: a trailing assistant
turn now continues rather than starting fresh — which is the real Anthropic
contract — and the off-switch is the escape hatch for anyone relying on the old
behavior.

> The prefill warning below applies here too, and applies *hardest* to Claude Code:
> its system prompt and tool catalog are large, and on a disk-streaming CPU path
> that is a long silent wait before the first token. Read it before you connect.

## Responses API (`POST /v1/responses`, `coli router` only)

Codex speaks only the OpenAI **Responses** API. `coli router` serves `POST /v1/responses` by translating the request into a chat request, sending
it to its own `/v1/chat/completions` (so it is routed, loaded, queued and logged like any chat request, and the router's key and `X-Colibri-Tags` apply)
and translating the chat stream back into Responses events. The translator is `c/responses_shim.py`, from upstream colibri (JustVugg/colibri,
`ui/responses_shim.py`), with one change: an HTTP/1.1 handler gets the stream in chunks, the router (HTTP/1.0) gets it as the raw body of a response
that ends when the connection closes.

- **Supported**: text input and output (`input` as a string or as items, `instructions`), streaming (`stream: true`: `response.created`,
  `response.output_text.delta`, ..., `response.completed`) and not, reasoning (the effort and the structured-output settings are forwarded; a
  reasoning summary comes back as a reasoning item), function calls (`tools`, `tool_choice` including a named tool; `function_call` and
  `function_call_output` items), Codex's freeform tools (`type: "custom"`, the `apply_patch` grammar), which go to the model as a function of one
  string argument, `input`, and come back as `custom_tool_call` items, `usage`, `incomplete` when the generation was cut by the length limit.
- **Left out**: hosted tools (web search, image generation); reasoning items Codex sends back are dropped (a chat history has no place for them).
- **Errors**: a body that is not a Responses request is a 400; what the chat endpoint answers (an unknown model, a wrong key, a full queue) is passed
  on with its status; an upstream stream that ends before it finishes ends the response with an error event.
- **A client that goes away** cancels the chat request behind it, which stops the engine.
- A single `coli serve` gateway does not serve it (`coli launch codex` says so).

```sh
curl http://127.0.0.1:8000/v1/responses -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     -d '{"model": "qwen3-coder-30b-colibri", "input": "Say hello.", "stream": false}'
```

`coli launch codex` starts Codex pointed at it ([launch.md](launch.md)).

## Text to speech (`/v1/audio/speech`)

When the served model is a **Qwen3-TTS** (`qwen3-tts-0.6b`), `POST /v1/audio/speech` speaks a text in a named speaker's voice, in OpenAI's shape:
`input` (up to 4096 characters), `voice`, `response_format`. The answer is the audio itself: a WAV by default, `pcm` (16-bit mono, 24 kHz), and
`mp3`, `opus`, `aac` or `flac` when the server has ffmpeg. `voice` is one of the model's nine speakers or one of OpenAI's names, which stand for
speakers; `language` and `seed` are extensions. `instructions` is taken by the 1.7B models: a style for the CustomVoice, the voice itself for
VoiceDesign (which has no named speakers; `voice` is then ignored). The **Base** models clone a voice: `voice` names a saved voice (`GET`, `POST
/v1/audio/voices` and `POST /v1/audio/voices/delete` on the router; `coli voice`), or the request carries `reference_audio` (base64 of an audio file)
with `reference_text`, what it says (`x_vector_only` skips the text's use). `stream_format` `"sse"` (or `stream: true`, which sends a WAV or raw PCM
as chunks) sends the audio as it is made, the first piece after about half a second of speech. `speed` other than 1 and `instructions` on the 0.6B are
refused with the field named.

```sh
curl http://127.0.0.1:8000/v1/audio/speech -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     -d '{"model": "qwen3-tts-0.6b", "input": "Hello there.", "voice": "alloy", "response_format": "mp3"}' -o hello.mp3
```

The speakers, the languages, the mapping of OpenAI's names, the speed and how it was checked are in [qwen3-tts.md](qwen3-tts.md).

## Speech to text (`/v1/audio/transcriptions`)

**Qwen3-ASR** (`qwen3-asr-0.6b`, `qwen3-asr-1.7b`) is the dedicated recogniser: it takes the fields below, detects the language (or is told it
with `language`), takes `prompt` as context for the model, and hears up to 15 minutes in one request; `verbose_json` carries the language
it heard. Its rules and measurements are in [qwen3-asr.md](qwen3-asr.md); the rest of this section is about the Gemma 4 route, which has the
same request shape.

When the served model is a Gemma 4 E2B or E4B (the two with an audio tower), `POST /v1/audio/transcriptions` turns a WAV file
into text, in the shape OpenAI's SDKs and Whisper-style clients send: multipart/form-data with a `file`, `model`, and
optionally `language`, `prompt`, `response_format` and `temperature`.

```
curl http://127.0.0.1:8000/v1/audio/transcriptions -H "Authorization: Bearer $KEY"   -F model=gemma-4-e2b-colibri -F file=@speech.wav -F language=en
```

- **`response_format`:** `json` (the default, `{"text": ...}`), `text`, or `verbose_json` (adds `duration` and `segments`).
  `srt` and `vtt` are refused: the model gives no timestamps inside a stretch of speech. Word timestamps are refused too (the forced
  aligner gives them: `POST /v1/audio/alignments` with the audio and the `text` said in it, JSON words, `srt`, `vtt` or `text`; [qwen3-aligner.md](qwen3-aligner.md)).
- **File:** WAV (PCM of 8 to 32 bits or float, any rate, any number of channels), MP3, and with ffmpeg on the server FLAC, Ogg, M4A and
  more (read from the file's first bytes; mixed to mono and resampled to 16 kHz). Up to 25 MB and 15 minutes. A JSON body with `file` as base64 works as well.
- **Long files:** the model hears 30 seconds at a time. A longer file is cut where it is quietest, within the last four
  seconds of each piece, the pieces are transcribed one after another, and the texts are joined with a space. The `segments` of
  `verbose_json` are those pieces (`start` and `end` in seconds), not sentences. A piece with no sound is skipped: asked to
  transcribe silence, a model makes something up.
- **`language`** is an ISO-639-1 code and goes into the question the model is asked ("in Italian"); without it the model is
  asked for the original language, and the answer carries no `language`, as the model does not say what it heard. **`prompt`**
  is a hint (names, terms) added to the question, at most 1000 characters. Both are suggestions to a language model, not a
  setting of a recogniser.
- Any other model answers HTTP 400 (`unsupported_endpoint`), with the reason: no audio tower in this checkpoint, or not a
  Gemma 4 E model. Through `coli router` the request goes to the model named in `model`, like any other.

Checked with a scripted engine (the prompt, the frames, the cutting, the refusals); a real E2B has not transcribed through this
route yet. Quality is whatever Gemma's audio understanding gives: it is a chat model asked to transcribe, not a Whisper.

## Music (`/v1/audio/music`)

When the served model is ACE-Step (`coli serve --model <ace-step dir>`), `POST /v1/audio/music` makes a song: from a
description, as a **cover** of a clip you send, as a **repaint** of one span of it, and any of them in the style of a
**reference** clip. `GET /v1/models` says what the model takes (`audio.tasks`, `audio.audio_in`, `audio.dits`, `audio.planner` and `audio.guided` (the 5 Hz planner and
the guided DiTs the checkpoint has, with their defaults and the tracks), and the capability
`audio_input`); the engine itself is described in [acestep.md](acestep.md).

```bash
# text to music: a 20 s clip, as the WAV file
curl http://127.0.0.1:8000/v1/audio/music -H 'content-type: application/json' \
  -d '{"model":"ace-step-1.5-colibri","prompt":"calm piano with soft strings","duration":20,"seed":7,
       "response_format":"wav"}' -o piano.wav

# a cover: the same song in a new style. Send the clip as a file (multipart); the song is as long as the clip
curl http://127.0.0.1:8000/v1/audio/music -o cover.wav \
  -F model=ace-step-1.5-colibri -F task=cover -F 'prompt=bright ukulele and light percussion' \
  -F src_audio=@song.mp3 -F audio_cover_strength=0.8 -F response_format=wav

# a repaint: make 20 s to 35 s of the clip again and keep the rest (a start below 0 or an end past the clip adds silence)
curl http://127.0.0.1:8000/v1/audio/music -o repaint.wav \
  -F model=ace-step-1.5-colibri -F task=repaint -F 'prompt=add a soaring guitar solo' \
  -F src_audio=@song.wav -F repainting_start=20 -F repainting_end=35 -F repaint_mode=balanced -F response_format=wav

# a reference clip: a new song in the voice and style of a recording
curl http://127.0.0.1:8000/v1/audio/music -o styled.wav \
  -F model=ace-step-1.5-colibri -F 'prompt=an upbeat pop song' -F 'lyrics=la la la, sing it back to me' \
  -F reference_audio=@voice.wav -F duration=30 -F response_format=wav
```

The request's fields, with upstream's own names for the audio ones:

| field | meaning |
|---|---|
| `prompt` (or `caption`), `lyrics`, `language`, `duration`, `steps`, `shift`, `seed`, `bpm`, `key`, `time_signature`, `dcw` | as for text to music; a cover or a repaint may leave `prompt` empty, and for them `duration` is not read: the clip's length is the song's |
| `task` | `text2music` (default), `cover`, `repaint`, and with the base DiT installed `extract`, `lego` or `complete` |
| `src_audio` | the clip to cover, repaint, extract from or lego onto (required for those four; a `complete` may have one; refused for text to music) |
| `thinking` | text to music with the 5 Hz planner (needs `acestep-5Hz-lm-1.7B` in the checkpoint): the language model writes the song's metadata first (a `meta` stage: whatever of `bpm`, `key`, `time_signature` and `duration` you did not give, a rewritten caption that the DiT then follows, and the language), then the structure (a `plan` stage), and the DiT follows both. A bare `prompt` is enough: with no `duration` the model picks the length (10 to 600 seconds). With all four of `bpm`, `key`, `time_signature` and `duration` given the first phase is skipped, as upstream skips it. What it wrote is in `colibri.meta` |
| `use_cot_caption`, `use_cot_language` | with `thinking`, `false` keeps the model from rewriting the caption the DiT follows (yours is used), or from writing the language (default `true`, upstream's) |
| `lm_model`, `lm_temperature`, `lm_cfg_scale`, `lm_top_p`, `lm_top_k` | with `thinking`: the planner (`0.6B`, `1.7B` or `4B`) and its sampling: 0 to 2 (default 0.85, 0 is greedy), 0 to 20 (default 2), 0 to 1 (default 0.9), a whole number (default 0, off) |
| `dit` | `turbo` (default), `base` or `sft`: the guided DiTs take `guidance_scale`, up to 200 `steps` (default 32, no DCW) and the three tasks below; extract, lego and complete use the base when this is left out |
| `guidance_scale`, `cfg_interval_start`, `cfg_interval_end`, `use_adg` | base and sft: how hard the music is held to the description (0 to 100, default 7; 1 or less is off), the part of the schedule it applies to (0 to 1, t from the start to the end), and angle-based guidance instead of APG |
| `sampler_mode`, `infer_method`, `velocity_norm_threshold`, `velocity_ema_factor` | any DiT (upstream's, off by default): `euler` or `heun` (a second-order step, two evaluations a step), `ode` or `sde` (the clean sample predicted and noised to the next level each step; not with `heun`), a cap on each step's velocity as a multiple of the latents' norm (0 to 100, 0 is off) and a smoothing of it with the last step's (0 to 1, 0 is off). An engine that does not announce them refuses the fields. `colibri.sampler` in the answer says `euler`, `heun` or `sde` |
| `flow_edit_morph`, `flow_edit_source_caption`, `flow_edit_source_lyrics`, `flow_edit_n_min`, `flow_edit_n_max`, `flow_edit_n_avg` | flow-edit (upstream's overlay on text to music), with `src_audio` the clip to edit: `prompt` and `lyrics` are what it should become, `flow_edit_source_caption` and `flow_edit_source_lyrics` what it is; `flow_edit_n_min` and `flow_edit_n_max` (0 to 1, default 0 to 1; the end above 0) the part of the schedule that is edited, `flow_edit_n_avg` (1 to 16) the noise draws averaged a step; with `task` cover the overlay runs on a cover's context (the clip's own structure kept; no `audio_cover_strength` or `cover_noise_strength`; `audio.flow_edit_cover` in `/v1/models` says the engine has it). The clip's length is the song's (`duration` is not read); Euler only (no `sampler_mode` heun, `infer_method` sde, `use_adg` or `thinking`); the velocity fields apply. An engine that does not announce it refuses the request. `colibri.flow_edit` in the answer, `audio.flow_edit` in `/v1/models` |
| `track_name` | extract and lego: `woodwinds`, `brass`, `fx`, `synth`, `strings`, `percussion`, `keyboard`, `guitar`, `bass`, `drums`, `backing_vocals` or `vocals` (without one, "the track") |
| `complete_track_classes` | complete: the tracks to complete the input with, a list or a comma-separated string |
| `reference_audio` | a clip to take the voice and style from, with any task. A clip under 30 s is repeated to 30 s; a longer one is sampled in three places |
| `audio_cover_strength` | cover: 0 to 1 (default 1): the share of the steps that follow the clip's structure; less lets the text lead the last steps, and 0 lets it lead from the first (the clip then only matters through `cover_noise_strength`) |
| `cover_noise_strength` | cover: 0 to 1 (default 0): how near the clip the first step starts; 0 starts from noise |
| `repainting_start`, `repainting_end` | repaint and lego: the span in seconds of the clip (default 0 and the end). A start below 0 adds silence before the clip, an end past it silence after; the whole may not pass 600 s |
| `repaint_mode` | repaint: `balanced` (default), `conservative` (keeps the most of the source around the span) or `aggressive` (the span is freest, no splice back of the source's own samples) |
| `repaint_strength` | repaint, balanced mode: above 0, at most 1 (default 0.5): higher is freer. For the conservative end of the range, say `repaint_mode: conservative` |

A clip is a **WAV** (PCM 8 to 32 bit, or float; any rate and channel count) or an **MP3**, 1 to 600 seconds; the
format is told from the bytes, not the file name, and anything else (FLAC, Ogg, M4A, AIFF) is refused by name. It
may be sent as a file in a `multipart/form-data` body (fields named `src_audio` and `reference_audio`, every other
field a text field with the JSON body's names) or as base64 or a `data:audio/...;base64,` URL in a JSON body. Nothing
is fetched from a URL and no path on the server is read. At most **128 MiB** per clip and **192 MiB** together; the
body limit follows (a multipart body may be 193 MiB, a JSON body 4/3 of the pair as base64 and a MiB more), which
is why a long clip should go as a file. A server whose engine takes no audio in keeps the 4 MiB limit of every other
route and answers a clip with 400.

With `"stream": true` the answer is server-sent events: `music_generation.progress` events carrying `stage`, `step`
and `steps`, then `music_generation.completed` with the same payload as the plain answer, then `[DONE]`. The stages
are `encode` (reading the clip, only when a clip was sent), `text`, `condition`, `denoise` (the sampler's steps) and
`decode`. The `colibri` block of the answer says the `task` and the `src_seconds` of the clip (0 for text to music).
A client that hangs up cancels the song, and the clips the gateway wrote for the engine are removed at once.

## Embeddings (`/v1/embeddings`)

When the served model is Qwen3-Embedding (`coli serve --model <embedding dir>`, or one of the models of `coli router`),
`POST /v1/embeddings` turns text into vectors, in OpenAI's request and response shape. `input` is a string or a list of up to
2048 strings, `dimensions` keeps the first N numbers of each vector and normalises again, `encoding_format` is `float` or `base64`,
and two fields are Colibri's: `instruction` makes the inputs queries for a task (leave it out for documents) and `truncate: false`
refuses an input longer than the model takes (8192 tokens) instead of cutting it. Every vector has length 1. `GET /v1/models` says
what the model takes (the capability `embeddings` and the `embedding` block); the engine and its limits are described in
[embeddings.md](embeddings.md).

```bash
curl http://127.0.0.1:8000/v1/embeddings -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen3-embedding-0.6b", "input": ["How do I reset my password?", "Our refund policy"], "dimensions": 256}'
```

An embedding model answers 400 on the chat, completions, images and music routes, and a model that does not embed answers 400 here,
each naming the route to use.

## Rerank (`/v1/rerank`)

When the served model is Qwen3-Reranker (`coli serve --model <reranker dir>`, or one of the models of `coli router`),
`POST /v1/rerank` (and `/v2/rerank`, Cohere's path: the same endpoint) scores documents against a query, in the shape Jina's and
Cohere's rerank clients send and read. `query` is a string, `documents` is a list of up to 2048 strings (or of objects with a `text`
string), `top_n` keeps only the best N, `return_documents` echoes each text back. Two fields are Colibri's: `instruction` names the
task (the default is web search: "Given a web search query, retrieve relevant passages that answer the query") and `truncate: false`
refuses a pair longer than the model takes (8192 tokens) instead of cutting the document. The answer lists `results` best first,
each with its `index` in `documents` and a `relevance_score` from 0 to 1 (the model's chance of "yes" to "does this document meet the
requirements of the query"). `GET /v1/models` says what the model takes (the capability `rerank` and the `rerank` block); the engine
and its limits are described in [rerank.md](rerank.md).

```bash
curl http://127.0.0.1:8000/v1/rerank -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen3-reranker-0.6b", "query": "What is the capital of China?", "top_n": 1,
       "documents": ["Gravity pulls things together.", "The capital of China is Beijing."]}'
```

A reranking model answers 400 on the chat, completions, images, music and embeddings routes, and a model that does not rank answers
400 here, each naming the route to use.

## Connect a coding CLI or editor

The API is OpenAI-compatible, so most coding CLIs and editor extensions work by
pointing them at Colibri as an *OpenAI-compatible* provider. Three settings:

- **Base URL** — `http://localhost:8000/v1`
- **Model** — `glm-5.2-colibri` (or whatever you pass to `--model-id`)
- **API key** — any non-empty string, e.g. `local`

Colibri needs **no** API key by default, but many clients refuse to start without
one — give them any dummy value. The key is only enforced if you set `COLI_API_KEY`.

Smoke-test the endpoint first (no key needed unless you set one):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.2-colibri","messages":[{"role":"user","content":"hi"}]}'
```

**aider**

```bash
export OPENAI_API_BASE=http://localhost:8000/v1
export OPENAI_API_KEY=local
aider --model openai/glm-5.2-colibri     # the openai/ prefix routes to OPENAI_API_BASE
```

**crush** — add a provider to `crush.json` (`~/.config/crush/crush.json`, or
`%USERPROFILE%\AppData\Local\crush\crush.json` on Windows):

```json
{
  "$schema": "https://charm.land/crush.json",
  "providers": {
    "colibri": {
      "name": "Colibri",
      "type": "openai-compat",
      "base_url": "http://localhost:8000/v1/",
      "api_key": "local",
      "models": [
        { "name": "GLM-5.2 (Colibri)", "id": "glm-5.2-colibri",
          "context_window": 131072, "default_max_tokens": 1024 }
      ]
    }
  }
}
```

The `"api_key": "local"` dummy is what satisfies clients that demand a key.
`context_window` is only the client's budget display — set it to whatever your
KV configuration actually allows.

**pi** — add a custom provider to `~/.pi/agent/models.json` ([pi](https://github.com/earendil-works/pi-coding-agent) loads every OpenAI-compatible server through its `openai-completions` API):

```json
{
  "providers": {
    "colibri": {
      "baseUrl": "http://localhost:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false
      },
      "models": [
        {
          "id": "glm-5.2-colibri",
          "name": "GLM-5.2 (Colibri)",
          "contextWindow": 131072,
          "maxTokens": 1024
        }
      ]
    }
  }
}
```

The `apiKey` dummy satisfies pi's auth requirement; colibri only enforces a
key if you set `COLI_API_KEY`. The `compat` flags tell pi to send the system
prompt as a plain `system` message and to omit `reasoning_effort`, which keeps
the request inside what the gateway accepts by default. If you serve GLM-5.2
and want its reasoning block, set `"reasoning": true` on the model and drop
`supportsReasoningEffort` — the standard `reasoning_effort` field enables
thinking on that engine. Then select the model with `pi --list-models` or the
`/model` picker (`colibri / GLM-5.2 (Colibri)`).

`contextWindow` is only the client's budget display — set it to whatever your
KV configuration actually allows. Tool calling in pi works on the engines in
the [tool-calling matrix](#tool-calling-support) above; on unsupported engines
pi's tool calls fail the same way any OpenAI `tools` request does.

**Continue, Cline / Roo, `llm`, the OpenAI SDKs, …** — set the provider's base
URL to `http://localhost:8000/v1`, the model to `glm-5.2-colibri`, and any dummy
key (`OPENAI_API_KEY` / `OPENAI_BASE_URL` for env-based tools).

> **Set your expectations before connecting an agentic CLI.** Two costs dominate,
> and the first one is invisible until you know it's there:
>
> 1. **Prefill.** Coding agents (crush, aider in repo-map mode, Cline, …) send a
>    large system prompt plus tool definitions — often 10–20k tokens — *before
>    your first word*. Prefill on the CPU-streaming path runs at a few tokens per
>    second (it is attention-bound, see #153), so a 15k-token agent preamble is
>    **an hour of silent "thinking" before the first output token**. The client
>    looks hung; it isn't. Smoke-test with the tiny `curl` above first — if that
>    answers in about a minute, the pipeline works and what you're paying for is
>    prompt size.
> 2. **Decode.** Roughly 1 tok/s for a large model, so multi-turn agent loops
>    (which re-pay the growing context every turn) compound the cost.
>
> Practical guidance: single surgical asks with a short context work; iterative
> agent sessions against a disk-streaming 744B model do not resemble a hosted
> API and mostly won't be worth the wait. If your client lets you trim or disable
> its system preamble and tool catalog, do it.

## Isolated KV contexts

`coli serve --kv-slots N` allocates up to 16 independent sequence contexts.
Requests select one with the optional integer `cache_slot` field. A chat request that
leaves it out is placed by the server: a turn goes to the slot that already holds its
earlier turns (its messages begin with that slot's last request, as every turn of a chat
and every step of an agent loop does), and anything else is a new conversation that takes
an idle slot that was never used, else the one used longest ago. So a title or summary
request, or a second window, does not throw away the cache of the conversation you are
working in, and with a long prompt that is minutes saved. The engine reuses a cached prefix
only when the new prompt starts with everything it already read, which is why only a true
continuation is sent back. `GET /health` lists, per slot, how many messages it holds and how
long ago it was used. With one slot there is nothing to choose.

**For client authors: keep the start of the prompt the same.** The cache is only as good as the prefix match, so anything
that changes early in the messages (a task list, a clock, a list of recent files, notes rewritten into the system message)
makes the engine read the whole conversation again. Measured on the live router (Qwen3-Coder, one slot, a 15,600-token
prompt): a request that continued the last one answered in 2.4 to 3.4 s; the same prompt with one line added to its system
message took 163 s, as long as the first, cold request (159 s). Put what changes at the end (a new message), build the system
message once per conversation, and change earlier messages only when you must (trimming). With more than one slot the choice
of slot also needs the earlier messages to be the same bytes, so a rewritten first message looks like a new conversation and
goes to another slot. The response says how much was reused: `usage.prompt_tokens_details.cached_tokens`, the prompt tokens
the engine did not read again (the same field OpenAI uses). A continuation shows nearly all of `prompt_tokens`; a cold or
changed prompt shows 0 or only the part before the change. The field is left out when the engine does not report it (today
the Qwen3.6 family, Gemma 4 and DeepSeek V4 do), so a missing field is not the same as 0.

Each slot is a full-size context: a Qwen3-Coder-30B slot at a 32768-token window can grow
to about 6 GB (only the part in use is resident, about 0.2 MB a token), so keep it to the few
conversations you really run at once. Slots are used one at a time per request; several
requests in flight interleave their decoding, the models still share the CPU.

```json
{
  "model": "glm-5.2-colibri",
  "messages": [{"role": "user", "content": "Continue this conversation"}],
  "cache_slot": 1
}
```

Each slot owns its token history and its conversation's state: the KV cache, and
on the engines that have them the DeltaNet, KDA and convolution states and the
compressed DeepSeek attention. The engine matches each request's tokenized prompt
against the slot's history and reuses the common prefix, so stateless HTTP turns
keep their cache across requests. On GLM-5.2 each slot also has its MTP window and
a crash-safe persistence file (`.coli_kv`, `.coli_kv.1`, ...), so the cache
survives an engine restart too. Use `COLI_KV_SLOTS=N` as the environment
equivalent. Start small: at the default 4096-token context, every slot costs
hundreds of MB, and `coli plan` counts them.

Every text engine serves the slots at the same time. Requests on different slots
are decoded together: each step takes the next token of every active
conversation as one batch, so the weights and the routed experts a step reads
serve all of them, while each row's attention and recurrent state stay its own
conversation's. A request gets the tokens it would get alone (greedy on the CPU,
the same bytes; `tests/serve_mux_check.py` checks it on every engine). A prompt is
prefilled when it arrives, between two steps. With more than one slot, the
engines other than GLM-5.2 and GLM-5.3-Flash draft nothing (MTP, DSpark and
prompt lookup follow one conversation), and their Vulkan dense chain, DeltaNet on
the GPU and Metal paths stay off; the Vulkan expert tier serves every
conversation's experts.

## Web dashboard

One command serves the OpenAI-compatible API **and** the web console on the
same port, then opens your browser when the engine is ready:

```bash
cd web && npm install && npm run build   # once
./coli web --model <model-dir>
```

`coli web` differs from `coli serve` only in opening a browser — both serve the
dashboard on the same port. On a headless host (no display, often no GPU at all)
use `coli serve`, or `coli web --no-browser`, and point a browser at it from
another machine. Nothing in the dashboard needs a desktop session on the host.

What you get is one workspace with a dock to switch page:

- **Chat**: streaming answers, a reasoning toggle, image input where the engine
  supports it, the KV slot to answer in, and the conversation exported as a file;
- **System One**: closed-set answers. A document, a question and the only answers
  allowed; the engine reads the probability of each answer, generates nothing,
  and reports an entropy that says when it is not sure. Same thing as
  `POST /v1/systemone` (see [systemone.md](systemone.md));
- **Brain**, two views. *Explore* draws the
  [measured expert atlas](https://github.com/JustVugg/colibri/issues/175) of GLM-5.2 as a cortex with ten regions to
  enter (publish `experts.json` from `tools/expert_atlas/analyze.py --web`).
  *Live routing* shows the model actually running: one cell per expert,
  colour = tier, brightness = routing heat, and the experts routed in each
  turn flash white and decay;
- **Profiling**: where the engine spends each turn, by phase (I/O wait, expert
  matmul, attention, LM head, other), the disk service overlapped with compute,
  and the last 30 turns as a trend;
- a light and a dark theme.

### Switching between installed models

A server serves one model, so **Settings, Model** lists the models installed on
the machine and switches by restarting: the server refuses while a response is
being generated, then drains its engine, goes away while the new model loads (seconds for a small model, many minutes for the
largest) and comes back on the same address. If the new model does not start, the
launcher returns to the previous one and the dashboard says so.

- **Which models are listed.** Complete downloads, one folder deep, in the setup's
  models folder, in every folder of `COLI_MODELS_ROOT` (separated like `PATH`), in
  the folder that holds the served model, and in `~/colibri-models`. A download in
  progress is left out; a model fetched some other way is listed as *not verified*.
- **When it is offered.** Only on a server started by the `coli` launcher
  (`coli serve`, `coli web`, `coli start`), and not when `COLI_ENGINE` pins one engine
  for every model. A model is greyed out, with the reason, when its engine is not
  built, when `--kv-slots` is above what its family supports, or for cluster mode
  with a non-GLM model.
- **What carries over, and what does not.** Your launch flags (`--port`, `--ram`,
  `--api-key`, `--kv-slots`...) carry over; `--model-id` does not, because the new
  model announces its own. The switch lasts for this run: `coli start` still starts
  the model the setup installed.
- **From a script.** `GET /v1/models/installed` lists them, `POST /v1/models/switch`
  with `{"key": ...}` restarts, then poll `GET /v1/models` until the new id appears
  (see the [API reference](api-reference/overview.mdx)). The browser names a model
  by key, never by path, and a page on another origin cannot trigger a switch.

The dashboard talks to the engine over a small line protocol and plain JSON
endpoints — nothing heavier than the engine itself. `web/` is a pure OpenAI-API
client (React + TypeScript) and also works against any other compatible
endpoint; the terminal `coli chat` remains the first-class interface.

The layout is responsive down to phone widths; the per-turn time breakdown and
the tok/s trend live on the Profiling page:

<p align="center">
  <img src="media/colibri-mobile.png" width="270" alt="the dashboard on a phone-sized viewport" />
  &nbsp;&nbsp;
  <img src="media/colibri-profiling.png" width="560" alt="the Profiling page: where the engine spends each turn" />
</p>
