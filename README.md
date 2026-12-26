# sallama

A local model server that owns your GPUs: one process that serves LLMs,
embeddings, speech-to-text, text-to-speech and diarization, and decides
which model sits on which card, when to load it and when to evict it. It
speaks Ollama's API (`/api/*`) and OpenAI's (`/v1/*`), so Ollama clients
work unchanged. The name is sallm + llama (and a nod to Ollama).

It started as a replacement for Ollama on one workstation (two mixed
RTX 50-series cards, one user, a handful of background agents and speech
jobs) where Ollama's one-size-fits-all defaults were costing time and VRAM.
[PLAN.md](PLAN.md) has the measurements, design and milestones;
[deploy/cutover.md](deploy/cutover.md) is the switch-over.

Status: embeddings, chat and speech work, with a terminal UI, a scheduler
(priorities, eviction, pins, parked prompt caches, session affinity) and
Prometheus metrics. It is built for that one box and its workload, not
polished as a general product: expect rough edges on other hardware.

## Why not just Ollama?

Ollama is the right default for most people. sallama exists for the case
where several different clients share a few GPUs and you want control over
how. What we measured on Ollama here (2 days of logs): 24% of prompts
recomputed from token zero, 85 model loads (77 of them the embedder,
reloaded after each idle timeout), one slot per model so a helper call
overwrote the chat's cache, and speech models fighting it for VRAM until a
job ran out of memory.

| | Ollama | sallama |
|---|---|---|
| API | `/api/*`, `/v1/*` | the same chat, generate, embed, pull, show, tags, ps; plus `/v1/audio/*` and `/metrics` |
| Engine | llama.cpp, its own runner | llama.cpp `llama-server`, a pinned copy you choose (`engine install\|use`) |
| Model store | its own registry and blobs | the same layout and registry protocol; `import-ollama` shares blocks on btrfs, no extra disk |
| Hugging Face GGUF | via Modelfile | `pull hf.co/org/repo:quant` |
| GPU placement | per model, mostly automatic | scheduler estimates VRAM (measured after the first load), picks cards, splits big models, evicts the model least worth keeping |
| Contention | first come, first served | request classes `speech` > `interactive` > `helper` > `batch` by header, client rule or model |
| Prompt cache | one slot, cache lost on unload | slots per model with session affinity; caches parked in RAM on unload and restored on load (99.7% reused in a test) |
| Keeping models hot | keep-alive timer | keep-alive plus pins, anti-thrash residency and a warm tier |
| Speech | not included | transcription, TTS, diarization and voiceprints, placed on GPU or CPU by audio length |
| Speculative decoding | not exposed | on when a draft model ships (gemma4:26b about 1.5x faster) |
| Observability | logs | Prometheus metrics, a Grafana dashboard, a terminal UI (`sallama top`) |
| Platforms, polish | macOS, Windows, Linux; mature | Linux and NVIDIA only, one-box tuning, young |

Not implemented: `/api/create`, `/api/copy`, `/api/push` (model building and
publishing); use Ollama or the Hugging Face tools for those. Outcome so far:
on the benchmark workload, tuned Ollama reached 86.6% cache reuse and sallama
86.8% with a faster prompt phase (0.95 s vs 1.16 s); replaying the real
request log, loads fell from 152 to 46 with the embedder pinned. Details and
caveats are in [PLAN.md](PLAN.md) §8 and §9.

## How it works

```
clients (Ollama, OpenAI, curl)       sallama top / CLI
        │ HTTP :11434                       │ Unix socket (admin)
┌───────▼───────────────────────────────────▼────────┐
│ sallama: API, scheduler, VRAM estimator, metrics   │
└───┬──────────────┬──────────────┬──────────────────┘
 llama-server ×N  stt/tts workers  diarization workers   (one process each,
 (GPU0, GPU1,…)   (GPU or CPU)     (GPU or CPU)           loaded on demand)
```

Each model runs in its own process. The scheduler queues requests by class,
loads what is needed where there is room, and unloads the cheapest model to
reload when there is not. Speech models run in workers with the Python of a
separate environment (torch, NeMo, faster-whisper, kokoro).

## Coming from sallm-server

The project was renamed on 2026-12-13. The command is now `sallama`
(`sallm-server` stays as an alias for now). A `~/.config/sallm-server` or
`~/.local/share/sallm-server` folder keeps being used until you move it, and
the `SALLM_SERVER_*` variables and `X-Sallm-*` headers are still read. New
names: `SALLAMA_*`, `X-Sallama-*`, metrics prefixed `sallama_`, service
`sallama` (see [deploy/cutover.md](deploy/cutover.md)).

## Use

```bash
uv sync
uv run sallama pull qwen3-embedding:0.6b
uv run sallama serve --port 11435
```

```bash
curl -s localhost:11435/api/embed -d '{"model":"qwen3-embedding:0.6b","input":["hello world"]}'
```

```bash
curl -s localhost:11435/api/chat -d '{"model":"gemma4:e4b-it-qat","stream":false,"messages":[{"role":"user","content":"hi"}]}'
```

Other commands: `list`, `show <model>`, `rm <model>`, `ps`. `pull` also takes
`hf.co/org/repo:quant` (GGUF on Hugging Face) and speech models.

## Speech

Speech models run in worker processes with the Python of an environment that
has torch, NeMo, faster-whisper and kokoro, and parakeet's `pawn_core` /
`pawn_diarize` (default: `~/projects/parakeet/.venv/bin/python`; setting
`speech.python`). The scheduler places and evicts them like the LLMs
(default GPU1, 10 minutes idle, class `speech`).

```bash
uv run sallama pull stt/parakeet-tdt-0.6b-v3 tts/kokoro diarize/nemotron-3 voiceprint/titanet-large
curl -s localhost:11435/v1/audio/transcriptions -F file=@talk.mp3 -F model=whisper-1 -F response_format=verbose_json
curl -s localhost:11435/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"tts-1","input":"Hello there","voice":"af_heart"}' -o hello.mp3
curl -s localhost:11435/v1/audio/diarize -F file=@talk.mp3
```

Also `stt/whisper-large-v3`, `stt/whisper-medium`, `diarize/sortformer-4spk`,
`diarize/pyannote-community-1` (gated: `speech.env.HF_TOKEN`). `model` may be
the store name, the Hugging Face id it loads, or `whisper-1` / `tts-1`.

**Where it runs.** By default the scheduler picks per request from the
audio's length and free GPU memory, learned from earlier requests, with the
CPU as the last resort (`speech.cpu_fallback`). A request that runs out of
GPU memory is retried on the next placement. A client can choose with a
`device` field or the `X-Sallama-Device` header (`auto`, `cpu`, `gpu`, `CUDA0`,
`CUDA1`); a model's own `device` in the config wins. The reply's
`X-Sallama-Device` says where it ran. Transcriptions of 10 minutes or more are
cut at silences into 5-minute pieces and run on a worker per GPU with room
(`speech.split`).

```bash
curl -s localhost:11435/v1/audio/diarize -F file=@talk.mp3 -H 'X-Sallama-Device: cpu'
```

**Voice commands:** `stt/faster-whisper-{tiny,base,small,medium}` take
`prompt`, `language`, `languages=it,en` (pick among these) and `prompts`
(JSON per language). **XTTS:** `tts/xtts-v2` needs
`speech.accept_licenses: [tts/xtts-v2]` (Coqui Public Model License,
non-commercial). Cloned voices go to `POST /v1/audio/voices` (`name`,
`files`); then `"voice": "davide"`, or `"@Ana Florence"` for a built-in
speaker.

## Metrics

`GET /metrics` (Prometheus): requests, latency and queue-wait histograms,
cache reuse, tokens, loads and evictions, VRAM per model, GPU and RAM. A
Prometheus + Grafana stack with a ready dashboard:
`docker compose -f deploy/monitoring/docker-compose.yml up -d`, then
http://127.0.0.1:3000.

## Monitor and manage

```bash
uv sync --extra ui
uv run sallama top
```

Overview (GPUs, RAM, loaded models with queue, class, cache reuse and speed;
warm models with parked caches), Models (hot/warm/cold; load, unload, reload,
edit, pin with `P`, pull, delete), Requests (live list, filter by model or
client), Config (priority rules, pins, scheduler settings), Logs,
Congestion (what ran out of GPU memory and why, circuit breakers, safety
margins, recommendations; `b` closes a breaker, `A` applies a
recommendation) and Watch (better models). The same actions as commands, for scripts:

```bash
uv run sallama set gemma4:e4b-it-qat ctx_size 16k
uv run sallama reload gemma4:e4b-it-qat
uv run sallama pin qwen3-embedding:0.6b          # always loaded, never evicted
uv run sallama priority add --client pawn-memory batch
uv run sallama priority set --model qwen3-embedding:0.6b batch
uv run sallama scheduler cooldown 1h             # show all: `scheduler`
uv run sallama congestion                        # last 24 h; --since 1h, show MODEL
uv run sallama congestion apply qwen3-embedding:0.6b   # move it to the CPU, as recommended
uv run sallama config
```

**Where the time goes.** `sallama history` reads the request log: per model,
the time spent reading prompts and writing, prompt text that had to be read
again and why (the model was reloaded, another conversation took its slot,
...), speed by number of busy slots, and how many parked caches came back. It
is kept 90 days in `~/.local/share/sallama/requests.db`, without any text:
only salted hashes, counts and timings (`sallama scheduler request_log_days 0`
stops it).

```bash
sallama history --since 168h
```

**Learning from it.** From that log sallama measures how fast each model
reads and writes, and how often a parked conversation comes back. By default
(`self_tune: suggest`) it only keeps score: `sallama history` shows how many
caches were not worth parking and the seconds that would have saved. To follow
the learned rule, `sallama scheduler self_tune apply`; it stops following it
while it does worse than parking everything. `off` uses fixed rules only.

The same setting covers the number of slots of a chat model. When requests
keep waiting for a slot, and writing gets faster in all with every slot busy,
it advises one more (up to `slots_max`). With `apply` it makes the change while
the model is idle, with a larger context if needed, and takes it back if it did
not help. A `parallel` you set yourself is never changed.

Each night, when idle, it also replays the log of the last weeks with other
values of `keep_alive`, `min_residency` and `offload_protect`, and reports one
that would have saved time on days it was not chosen on (`sallama tune` does it
now). With `apply` it uses it, and goes back if real use gets worse.

**Better models.** Once a day sallama asks public lists (Arena's human votes,
Hugging Face's leaderboards and GGUF repositories, MTEB, the open ASR
leaderboard, Ollama's registry) whether something would serve you better than
what you use. It must run on this engine, fit your cards and keep the tools,
images and context you use. A maker's own scores are at most "worth a look".

```bash
sallama watch                    # what it found, why, and the command to pull it
sallama watch run                # check now, about half a minute
sallama watch dismiss 2          # hide one until its next version
sallama watch trial 1            # pull it and ask it and yours the same questions
sallama watch off
```

Nothing is pulled or replaced by itself. Your models are named to nobody but the
registry each came from. A trial can also use your own requests: `sallama watch
samples 20` keeps the text of the last 20 chat requests in
`~/.local/share/sallama/samples.jsonl` (off by default; `samples 0` deletes
them). In the terminal UI: tab 7.

**Scheduling.** Each request gets a class: `speech` > `interactive` > `helper`
> `batch`, from the `X-Sallama-Priority` header, else the first matching rule
on the client (`X-Sallama-Client` header, address, user agent), else a rule or
setting on the model, else `default_priority`. Classes order the wait for a
slot and for a load. Before loading, the server estimates the model's GPU
memory (measured after its first load) and unloads the loaded models least
worth keeping (reload cost × recent use ÷ memory freed); pinned, busy and
just-loaded models stay. Unloading a chat model saves its slots' prompt
caches to `/dev/shm` and loading it again restores them, so conversations keep
their cache (kept 30 min; across server restarts too).

**When a model does not fit.** Every time a load meets the limits of GPU
memory the server records why (needed and free memory per GPU when it
decided and when the engine failed, what it unloaded, what stood in the way,
memory held by other processes, estimate vs measured), in
`~/.local/share/sallama/congestion/` and `sallama_congestion_total`. Running
speech requests reserve the memory they will grow to, and the margin kept
free follows how far recent estimates were off. Then, in the order of
`on_congestion`: **substitute** (an already loaded model listed in the
model's `substitutes`, or `auto`: same architecture, not larger; checked for
context window, vision and tools; reported in `X-Sallama-Served-By`),
**cpu** (models allowed on the CPU: embeddings up to 2 GB by default, or
`cpu_fallback: true`), **refuse** (503 with `Retry-After`). A model whose
loads keep failing is refused at once by its circuit breaker for a while,
and one that keeps meeting congestion is recommended for the CPU
(`auto_demote: suggest`; `apply` moves it). On the CPU a model holds no GPU
memory at all.

**More models loaded, longer contexts.** Before any of the above, a
mixture-of-experts model (gemma4:26b, qwen4:35b-a3b) that would push out a
model used in the last 10 minutes is laid out another way instead: over both
GPUs with another split if that fits (as fast), else with some of its experts
in RAM, slower but loaded beside the others. Of the layouts that fit it takes
the one that slows requests least, counting how fast each GPU's PCIe link is.
It moves back when there is room (models unused for 10 minutes count as room):
while idle, or, when it gains much, between two requests, which then wait a
few seconds. Dense models never go partly to RAM this way (they would run
several times slower). Chat contexts start at
their configured size and double when a request needs more, up to `ctx_max`
(128k) or the model's own limit: the conversation's cache is parked and
restored, so only the new text is read. The size lasts until the model
unloads. `/api/show` reports `context_window` (now) and `context_window_max`
(what it can grow to here); a client that trims its prompts to the first
should use the second. Settings of yours win: a model with its own two-GPU
`device`, or `--n-cpu-moe` in `extra_args`, is left as it is.

```bash
sallama scheduler offload off          # or auto (default)
sallama scheduler ctx_max 32k          # contexts no longer grow
sallama set gemma4:26b offload 12      # always the experts of 12 layers in RAM
sallama set gemma4:26b ctx_max 256k
```

**Models llama-server cannot run** come as modules, each with an environment
of its own. The first is Neutrino-2 (Fermion Research; NVIDIA, text only,
131k context). Read its licence, accept it in the config, then install:

```yaml
modules:
  accept_licenses: [neutrino]
```
```bash
sallama module install neutrino        # a pinned version; never upgraded by itself
sallama pull neutrino-2                # 4.9 GB; reuses ~/.fermion/models
```
It serves one request at a time, so that its prompt cache works.

Speculative decoding is on for models that ship a draft model (gemma4:26b:
~1.5x faster); `sallama set <model> draft off` disables it.

These talk to the running server over a Unix socket
(`$XDG_RUNTIME_DIR/sallama.sock`), never over the network.

Models you already have in Ollama: `sudo .venv/bin/sallama
import-ollama` (shared blocks on btrfs, no extra disk). The engine is a
pinned copy of Ollama's llama-server: `sallama engine install|list|use`.

Models live in `~/.local/share/sallama/models` (same layout as Ollama's
store), logs in `~/.local/share/sallama/logs`. Settings:
`~/.config/sallama/config.yaml` (or `--config`, `$SALLAMA_CONFIG`);
see `src/sallama/config.py` for every default.

```yaml
port: 11434
keep_alive: 1800            # seconds after last request
models:
  "qwen3-embedding:0.6b":
    device: CUDA1
    ctx_size: 4096
  "some-big-model:70b":
    device: CUDA0,CUDA1     # split over both cards
  "qwen3-embedding:0.6b":
    pin: true               # loaded at start, never unloaded
    priority: batch
priority_rules:
  - {client: "pawn-memory", priority: batch}
  - {user_agent: "litellm*", priority: interactive}
scheduler:
  min_residency: 60s        # anti-thrash
  cooldown: 30m             # parked caches and warm weights kept this long
  park_ram_gb: 16
  page_cache_gb: 48
  on_congestion: substitute,cpu,refuse
  breaker_threshold: 3      # failed loads in breaker_window (10m) refuse it for breaker_cooldown (60s)
  auto_demote: suggest      # off, suggest, apply
  self_tune: suggest        # off, suggest, apply: rules learned from the request log
  slots_max: 4              # most slots self_tune gives a chat model
  offload: auto             # experts in RAM rather than unload a model in use; off
  offload_max_ram_gb: 48
  offload_protect: 10m      # used this recently: in use
  ctx_max: 128k             # chat contexts grow on demand up to this
watch:                      # or "watch: off"
  samples: 0                # chat requests kept, with their text, to try models on
  models:                   # whose scores stand for a model that does not say what it was made from
    "my-tune:9b": Qwen/Qwen3.5-9B
```
Per model, when it cannot be loaded: `substitutes: auto` (or a list),
`cpu_fallback: true`, `on_congestion: refuse`. `auto` never picks a medical
model for another, nor another for it; a list may.

Chat models default to GPU0, 32k context shared by 2 slots, 8-bit KV cache;
over 13 GB, both GPUs (more spills to RAM). Embedding models: GPU1, 8k.

## Tests

```bash
uv run pytest            # unit tests
uv run pytest -m live    # against llama-server and the GPU
```
