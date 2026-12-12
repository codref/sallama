# sallm-server

Local model server for this box: owns both GPUs and serves models over an
Ollama-compatible API (`/api/*`) and an OpenAI-compatible one (`/v1/*`).
See [PLAN.md](PLAN.md) for the design and milestones.

Status: embeddings and chat work (Ollama and OpenAI APIs), with a terminal UI
and a scheduler (priorities, eviction, pins, parked prompt caches); speech is
still to come. Running it in place of Ollama:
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

Other commands: `list`, `rm <model>`, `ps`.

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
