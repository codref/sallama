# sallm-server

Local model server for this box: owns both GPUs and serves models over an
Ollama-compatible API (`/api/*`) and an OpenAI-compatible one (`/v1/*`).
See [PLAN.md](PLAN.md) for the design and milestones.

Status: embeddings, chat and speech (transcription, text-to-speech,
diarization, voiceprints) work, with a terminal UI, a scheduler (priorities,
eviction, pins, parked prompt caches, session affinity) and Prometheus
metrics. Running it in place of Ollama:
[deploy/cutover.md](deploy/cutover.md).

## Use

```bash
uv sync
uv run sallm-server pull qwen3-embedding:0.6b
uv run sallm-server serve --port 11435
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
uv run sallm-server pull stt/parakeet-tdt-0.6b-v3 tts/kokoro diarize/nemotron-3 voiceprint/titanet-large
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
`device` field or the `X-Sallm-Device` header (`auto`, `cpu`, `gpu`, `CUDA0`,
`CUDA1`); a model's own `device` in the config wins. The reply's
`X-Sallm-Device` says where it ran. Transcriptions of 10 minutes or more are
cut at silences into 5-minute pieces and run on a worker per GPU with room
(`speech.split`).

```bash
curl -s localhost:11435/v1/audio/diarize -F file=@talk.mp3 -H 'X-Sallm-Device: cpu'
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
uv run sallm-server top
```

Overview (GPUs, RAM, loaded models with queue, class, cache reuse and speed;
warm models with parked caches), Models (hot/warm/cold; load, unload, reload,
edit, pin with `P`, pull, delete), Requests (live list, filter by model or
client), Config (priority rules, pins, scheduler settings) and Logs. The same
actions as commands, for scripts:

```bash
uv run sallm-server set gemma4:e4b-it-qat ctx_size 16k
uv run sallm-server reload gemma4:e4b-it-qat
uv run sallm-server pin qwen3-embedding:0.6b          # always loaded, never evicted
uv run sallm-server priority add --client pawn-memory batch
uv run sallm-server priority set --model qwen3-embedding:0.6b batch
uv run sallm-server scheduler cooldown 1h             # show all: `scheduler`
uv run sallm-server config
```

**Scheduling.** Each request gets a class: `speech` > `interactive` > `helper`
> `batch`, from the `X-Sallm-Priority` header, else the first matching rule
on the client (`X-Sallm-Client` header, address, user agent), else a rule or
setting on the model, else `default_priority`. Classes order the wait for a
slot and for a load. Before loading, the server estimates the model's GPU
memory (measured after its first load) and unloads the loaded models least
worth keeping (reload cost × recent use ÷ memory freed); pinned, busy and
just-loaded models stay. Unloading a chat model saves its slots' prompt
caches to `/dev/shm` and loading it again restores them, so conversations keep
their cache (kept 30 min; across server restarts too).

Speculative decoding is on for models that ship a draft model (gemma4:26b:
~1.5x faster); `sallm-server set <model> draft off` disables it.

These talk to the running server over a Unix socket
(`$XDG_RUNTIME_DIR/sallm-server.sock`), never over the network.

Models you already have in Ollama: `sudo .venv/bin/sallm-server
import-ollama` (shared blocks on btrfs, no extra disk). The engine is a
pinned copy of Ollama's llama-server: `sallm-server engine install|list|use`.

Models live in `~/.local/share/sallm-server/models` (same layout as Ollama's
store), logs in `~/.local/share/sallm-server/logs`. Settings:
`~/.config/sallm-server/config.yaml` (or `--config`, `$SALLM_SERVER_CONFIG`);
see `src/sallm_server/config.py` for every default.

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
```

Chat models default to GPU0, 32k context shared by 2 slots, 8-bit KV cache;
over 13 GB, both GPUs (more spills to RAM). Embedding models: GPU1, 8k.

## Tests

```bash
uv run pytest            # unit tests
uv run pytest -m live    # against llama-server and the GPU
```
