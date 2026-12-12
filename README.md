# sallm-server

Local model server for this box: owns both GPUs and serves models over an
Ollama-compatible API (`/api/*`) and an OpenAI-compatible one (`/v1/*`).
See [PLAN.md](PLAN.md) for the design and milestones.

Status: embeddings and chat work (Ollama and OpenAI APIs); the scheduler
and speech are still to come.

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

Models live in `~/.local/share/sallm-server/models` (same layout as Ollama's
store), engine logs in `~/.local/share/sallm-server/logs`. Settings: optional
YAML via `--config` or `$SALLM_SERVER_CONFIG`; see `src/sallm_server/config.py`.

```yaml
port: 11434
keep_alive: 1800            # seconds after last request
models:
  "qwen3-embedding:0.6b":
    device: CUDA1
    ctx_size: 4096
  "some-big-model:70b":
    device: CUDA0,CUDA1     # split over both cards
```

Chat models default to GPU0, 32k context shared by 2 slots, 8-bit KV cache;
embedding models to GPU1, 8k context.

## Tests

```bash
uv run pytest            # unit tests
uv run pytest -m live    # against llama-server and the GPU
```
