# sallama — plan

A replacement for Ollama on this server: one process that owns both GPUs and
serves LLMs, embeddings, speech-to-text and text-to-speech, loading and
unloading models based on what is waiting in the queues.

Status: M0 done; M1 built (2026-12-12) — its exit test, a day of pawn on
sallama, is running; UI-1 built; M2 and UI-2 built and deployed (system
service), both M2 exit checks pass. M3 deployed (session affinity,
per-slot parking, window reporting, checkpoint cap 4); its pawn exit test is
left. M4 (speech), M4b (placement by audio length, CPU/GPU choice,
parallel chunks, XTTS, command ASR) and M5 (hf.co pull, show, /metrics,
dashboard) built 2026-12-13, not deployed: needs a sallama restart,
then parakeet switched with `models.speech_server`. See §8.

---

## 1. Why: what we measured on this box

**Hardware**

| | GPU0 | GPU1 |
|---|---|---|
| Card | RTX 5070 Ti, 16 GB | RTX 5060 Ti, 16 GB |
| Memory bandwidth | ~900 GB/s | ~450 GB/s |
| PCIe link (current) | Gen5 x8 | **Gen4 x4 (~8 GB/s)** |

Plus a Ryzen 9 9950X (16 cores), 128 GB RAM, no NVLink. Both cards are
Blackwell (sm_120); PyTorch 2.9.1+cu128 in the parakeet environment supports
them.

**Workload** (Ollama logs, 2 days to 2026-12-12)

- 2,817 `/api/show`, 1,724 `/api/embed`, 863 `/api/chat`, 480 `/v1/chat/completions`.
- 85 model loads: swapping models is a real cost.
- Mostly one user plus background jobs (pawn agent, coworker, extraction), not
  many concurrent chats.
- Models in use are GGUF from `ollama pull`: `gemma4:26b`, `qwen4:35b-a3b`
  (36 GB, MoE), `bonsai-2:27b/9b`, `gemma4:e4b-it-qat`, embeddings
  (`qwen3-embedding:0.6b`, `nomic-embed-text`, snowflake).
- Speech runs outside Ollama, inside parakeet's own processes (`pawn-server`,
  `pawn-diarize`): parakeet-tdt, whisper (faster-whisper), Nemotron
  diarization, titanet, kokoro, xtts. They have their own 10-minute idle
  unload. Some jobs run on CUDA and one crashed with CUDA out of memory
  (Ollama held 11.1 GB of GPU0, pawn-diarize 3.75 GB); transcription now loads
  with `device=cpu`, most likely to avoid that.

**Where Ollama loses time and memory**

- 24% of prompts were recomputed from token zero. Of prompts with 3k+ tokens,
  72% reused less than a quarter. Prefill cost: 28k tokens ≈ 4.7 s, 54k ≈ 20 s.
- Context checkpoints (needed for sliding-window attention models) take
  150–200 MB each, up to 32 per slot: up to ~4 GB extra per model. The log
  shows "failed to find free space in the KV cache" 168 times.
- One slot per model (`n_slots = 1`): the agent's helper calls overwrite the
  chat's cache.
- Context window fixed at 32k, while sallm's `large.yaml` budgets ~51k.
- Ollama runs with defaults: no flash attention, no KV quantization, no
  `MAX_LOADED_MODELS` / `NUM_PARALLEL` / `KEEP_ALIVE` tuning.
- Ollama, parakeet and the speech models each manage GPU memory on their own,
  and none knows what the others hold.

## 2. Decisions

1. **One model per GPU. No tensor parallelism.** The cards have different
   bandwidth and GPU1 sits on a x4 link, so splitting each layer across both
   cards would wait on the slow card and the link. A model that does not fit
   on one card is split by layers (llama.cpp `--split-mode layer`), or spills
   to RAM.
2. **llama.cpp (`llama-server`) is the main LLM engine.** It runs the GGUF
   files `ollama pull` gives us, offloads to RAM, and starts in seconds. vLLM
   is optional and comes later, only for Hugging Face safetensors models that
   need high concurrency.
3. **Python control plane, native engines.** asyncio/FastAPI does routing,
   queues, scheduling and pulls. Engines run as separate processes: C++
   `llama-server`, plus Python workers for speech whose heavy work runs in
   CUDA kernels. Python never processes tokens one at a time: streamed
   responses are passed through as bytes.
4. **Every engine is a separate process.** Killing a process is the only
   reliable way to give memory back (PyTorch's caching allocator keeps it).
   It also isolates crashes.
5. **Compatible with what clients already use**: the Ollama API (`/api/*`)
   and the OpenAI API (`/v1/*`), including `/v1/audio/transcriptions` and
   `/v1/audio/speech`. pawn, sallm and other tools switch by changing
   `base_url` only.
6. **The server owns the context window and says so.** It reports each
   model's real context window and the tokens reused from cache on every
   response, so sallm can budget against real numbers.

## 3. Architecture

```
clients (pawn, sallm, coworker, Open WebUI, curl)
        │  Ollama API /api/*      OpenAI API /v1/*
        ▼
┌─────────────────────── sallama (Python, asyncio) ───────────────────────┐
│ API layer ── request → (model, session, priority, est. tokens)               │
│ Registry  ── manifests, blobs, metadata cache (/api/show answered here)      │
│ Queues    ── one per model; priority classes; session affinity               │
│ Scheduler ── watches queues + GPU/RAM state → load / unload / move / park    │
│ Placement ── memory estimator per (model, ctx, slots, KV type)               │
│ Puller    ── Ollama registry, hf.co, speech manifests                        │
│ Metrics   ── Prometheus: queue wait, load time, cache reuse, VRAM, tokens/s  │
│ Admin     ── Unix-socket API for `sallama top` and CLI (§7)             │
└──────┬──────────────────┬──────────────────┬─────────────────────────────────┘
       │ HTTP (local)     │                  │
       ▼                  ▼                  ▼
 llama-server ×N    stt-worker ×N      tts-worker ×N        (each its own process,
 (chat, embed)      (parakeet,         (kokoro, xtts)        pinned with
                     whisper,                                CUDA_VISIBLE_DEVICES)
                     diarization)
```

**Engine adapters**: one small class per engine type, with the same interface:
`estimate_memory(spec) → bytes per device`, `start(spec, device) → endpoint`,
`ready()`, `stop()`, `park()` / `restore()` when supported.

**Speech workers**: a thin FastAPI wrapper per model family, reusing the
loading code that already exists in parakeet (`pawn_diarize`). parakeet then
calls sallama rather than loading models itself, and that removes its own
idle-unload logic.

## 4. Scheduler

Every request enters a queue for its model. The scheduler wakes up on each new
request, each finished request, and a 1 s timer, and decides:

**Inputs**
- Per model: queue length, oldest wait, request rate (exponentially weighted),
  priority of waiting requests.
- Per model on disk: memory estimate (weights + KV for the configured context
  and slots + checkpoints), measured load time (cold from disk vs warm from
  page cache), last used.
- Per device: free VRAM (from NVML, not estimates alone), RAM free, page cache.

**Rules**
1. **Pins** (from config): models that are always loaded. Start with the
   embedding model and parakeet on GPU0: they are small and called
   constantly.
2. **Priorities**: live speech-to-text and TTS > interactive chat > agent
   helper calls > batch (embeddings backfill, extraction, summaries).
3. **Load** a model when it has waiting requests and is not loaded. Choose the
   device that fits without eviction; otherwise evict.
4. **Eviction score** = expected cost of reloading the model × how likely it
   is to be needed again soon (request rate) ÷ memory freed. Reload cost
   comes from the cool-down state (§5): weights still in page cache and
   prompt caches parked = cheap; weights evicted from RAM, or sessions with
   long prompts and nothing parked = expensive. Evict the lowest
   score first. Never evict a model with requests in flight; drain first.
5. **Placement**: the larger card (GPU0, faster) gets the main chat model.
   GPU1 takes helpers, speech and embeddings. A model larger than one card is
   split by layers or offloaded to RAM, and only when nothing with higher
   priority is waiting.
6. **Anti-thrash**: a minimum time a model stays loaded, and a hysteresis
   margin before swapping two models back and forth.
7. **Idle unload** after a timeout per model (like `keep_alive`), but only if
   something else needs the memory or the model was idle for a long time.

**Simulator first**: the scheduler is a pure function of (state, queues) →
actions. It is developed and tested against a replay of the real Ollama logs
before it ever drives a GPU.

## 5. Context and KV cache

This is the part of the plan that addresses slowdowns on long conversations.

- **Per-model launch defaults**: flash attention on, KV cache `q8_0`,
  `--ctx-checkpoints` capped at 4–8 (instead of 32), context window sized from
  config (default 64k for the main chat model if it fits).
- **Several slots for the main chat model** (`-np 2..4`), so helper calls and
  background jobs do not overwrite the chat's cache.
- **Session affinity**: clients send a session id (header
  `X-Session-Id`, or derived from a hash of the first messages). The same
  session goes to the same slot. Built in M3; see §8 for how it replaces
  llama-server's own idle-slot cache.
- **Park KV caches in RAM**: when a slot is needed for another session, or
  the model is unloaded, save the slot's cache to RAM / tmpfs
  (`llama-server --slot-save-path`, `POST /slots/{id}?action=save|restore`)
  and restore it when the session returns. 128 GB RAM makes this cheap.
  *To verify*: save/restore with sliding-window models (gemma4) and their
  checkpoints.
  Note: Ollama 0.40 already keeps a RAM prompt cache (8 GB, idle slots saved
  on a new task). It only helps when prompts share their start, which is why
  the sallm layout fix mattered more than the cache itself. What sallama
  adds is a larger cache, keyed by session, that survives model unloads.
- **Cool-down after unload** (added 2026-12-12). Unloading a model stops
  its llama-server process. What survives and what does not, measured right
  after the first evictions:
  - *Weights* stay in the Linux page cache by accident: qwen4:35b-a3b
    (33.6 GB), gemma4:26b (15.9 GB) and gemma4:e4b (4.8 GB) were fully cached
    after being unloaded, so reloads took 2–6 s instead of a cold disk read.
    Nothing protects them: any large file copy or another program's memory
    pushes them out, and sallama does not know whether they are still
    there.
  - *Prompt caches* are lost: the KV cache on the GPU and llama-server's RAM
    prompt cache (8 GB, including gemma's checkpoints) live inside the
    process. A conversation whose model was unloaded starts again at 0%
    reuse: the 6–12 s turns of M0 instead of 1–3 s. This is the real cost of
    an eviction.

  The cool-down keeps an unloaded model warm for a while, in two parts:
  1. **Park its prompt caches.** Before stopping the engine, save each busy
     slot (`--slot-save-path`, `POST /slots/{id}?action=save`) to a tmpfs
     folder; key the file by model, session (or a hash of the prompt's
     start) and slot settings. On reload, restore the slots of sessions that
     come back, before their first request. Kept for `cooldown` (default
     30 min), within a RAM budget (default 16 GB); the oldest go to NVMe
     beyond it, and are deleted after the cool-down. Files from a model
     reloaded with a different context, KV type or build are discarded.
  2. **Keep its weights in page cache on purpose.** Recently unloaded models
     within a RAM budget (default 48 GB) are kept resident: check with
     `mincore`, warm again with `posix_fadvise(WILLNEED)` in the background
     when they were pushed out, release when the cool-down ends or RAM is
     needed (speech workers, other programs come first). Not `mlock`: it
     would take the memory from everything else.

  The Overview shows unloaded-but-warm models with their parked sessions and
  how much of the weights is cached; the Models tab shows each model as hot
  (loaded), warm (cool-down) or cold.
  *To verify*: slot save/restore keeps gemma's checkpoints, size of a saved
  32k slot for gemma4:26b and qwen4:35b-a3b, and time to restore vs to
  reprocess the prompt.
- **Report reuse**: every response carries
  `usage.prompt_tokens_details.cached_tokens` and the model's real context window
  (`/api/show` → `context_length`, and an `X-Context-Window` header).
- **Reject or warn** when a prompt is larger than the window, instead of
  silently truncating.

## 6. Models and downloads

- **`sallama pull gemma4:26b`** speaks the Ollama registry protocol (an
  OCI-style manifest plus blobs, at `registry.ollama.ai`). Same names, same
  tags.
- **Import the existing Ollama store** (`/usr/share/ollama/.ollama/models`,
  50 models) by reading its manifests and pointing at the same blobs (hardlinks
  or read access; it is owned by the `ollama` user). No downloads again.
- **`hf.co/org/repo:quant`** for GGUFs from Hugging Face, the same syntax
  Ollama uses.
- **Speech models** are pulled from Hugging Face with a small manifest that
  says which worker runs them, e.g. `stt/parakeet-tdt-0.6b-v3`,
  `tts/kokoro:af_heart`.
- **Chat templates and parameters** come from the Ollama manifest layers
  (template, params, system). *Risk*: Ollama converts some Go templates and
  some models only run on Ollama's own engine. Each model in use is tested on
  upstream `llama-server` in M1.

## 7. Operator UI (terminal)

One place to see what the server is doing and to change it, without editing
YAML or reading logs. It runs in a terminal, so it also works over SSH.

**Two front ends, one admin API**
- `sallama top`: a full-screen terminal UI (Textual, an optional
  `[ui]` extra) that refreshes about once a second. Read and write.
- Plain subcommands for scripts and quick changes, the same actions without
  the screen: `pull`, `rm`, `list`, `ps` (exist), plus `load`, `unload`,
  `pin`, `unpin`, `set <model> <key> <value>`, `priority`, `config show`,
  `config reload`.
- Both talk to an **admin API** on the server (`/admin/*`), never to files or
  engines directly, so what the UI shows is what the server believes. The
  admin API listens only on a Unix socket
  (`$XDG_RUNTIME_DIR/sallama.sock`, mode 600), not on port 11434: LAN
  clients get inference, only the local user gets control. A live event
  stream (`/admin/events`, server-sent events) feeds the screen; snapshots
  (`/admin/state`) serve the subcommands.

**Screens**

```
 sallama 0.2 · up 3h12m · 11434                       [1]Overview [2]Models [3]Requests [4]Config [5]Logs
 GPU0 5070 Ti  ███████████░░░░░  11.2/16 GB  64%  58°C   gemma4:26b (chat, 2 slots, 1 busy)
 GPU1 5060 Ti  ████░░░░░░░░░░░░   4.1/16 GB   3%  41°C   qwen3-embedding:0.6b 📌 · parakeet 📌
 RAM           ██████░░░░░░░░░░  38/128 GB   ctx checkpoints 1.4 GB

 MODEL                 PRIO     STATE    QUEUE  WAIT   REUSE  TOK/S  EXPIRES
 gemma4:26b            chat     running  1      0.2s   88%    61     29m
 qwen3-embedding:0.6b  batch    pinned   0      -      -      -      never
 gemma4:e4b-it-qat     helper   idle     0      -      91%    165    4m

 last 5 min: 42 req · 0 failed · 2 loads (6.1 s) · 0 evictions
 l load  u unload  p pin  e edit  d delete  ↵ details  / filter  ? help
```

1. **Overview**: per GPU, memory used and by whom, utilisation and temperature
   (NVML); RAM and checkpoint memory; loaded models with state (loading,
   running, idle, draining, pinned), queue length and oldest wait, cache reuse,
   tokens per second, time to unload; counters for the last 5 minutes
   (requests, failures, loads and their time, evictions).
2. **Models**: everything in the store, with size, kind, capabilities and
   effective settings (device, context, slots, keep_alive, priority, pin),
   marking values that differ from the defaults. Actions: pull (progress
   bar), delete (asks first; refused while loaded), load, unload, pin, edit
   settings.
3. **Requests**: a live list of recent requests: time, client, model,
   priority, prompt tokens and how many were reused, time to first token,
   tokens per second, result. Filter by model or client. The quickest way to
   see whether a client breaks the prompt cache.
4. **Config**: priority classes and the rules that put requests in them,
   pins, defaults per kind, scheduler knobs (minimum residency, idle
   timeout). Edits are checked before they apply.
5. **Logs**: tail of the server log and of one engine's log, with the engine
   picked from the model list.

**Priorities need to know who is asking.** A request's class comes from the
first rule that matches, in this order:
1. a header `X-Sallama-Priority: interactive|helper|batch` (sallm can send it;
   most clients cannot);
2. a rule on the client: header `X-Sallama-Client`, source address, or user
   agent (e.g. litellm vs Open WebUI);
3. a rule on the model (e.g. the embedding model is `batch` unless the request
   says otherwise);
4. a default (`interactive`).
Speech has its own class above all of these (§4 rule 2).

**How a change takes effect**
- Applied at once: priorities and rules, pins, keep_alive, scheduler knobs.
- Applied on the next load: device, context, slots, extra engine flags. The
  UI shows "pending restart" on the model and offers to reload it now
  (drain, then restart; refused while busy unless forced).
- Saved to the config YAML, keeping comments and order (ruamel.yaml), with a
  backup of the previous file. Hand edits still work: `config reload` (or
  SIGHUP) reads the file again, and the UI shows what changed.

**Not in scope**: a web UI, user accounts, editing chat templates, charts
over days (that is what the Prometheus metrics in M5 are for).

**Tests**: admin API with the fake engine (state, actions, refusals);
config round trip keeps comments; screens driven headless with Textual's
test pilot against a fake server.

## 8. Milestones

Each milestone ends with something measurable against the baseline from M0.

**M0 — Baseline (no new code)** — done 2026-12-12, except the numbers below
- [x] Verify the sallm prompt-cache changes: measured, see §9.1.
- [x] Tune Ollama with `deploy/ollama-m0-tuning.conf` (flash attention, KV
  `q8_0`, 2 slots, 30 min keep-alive). Installed and benchmarked; results in
  §9.1.
  - [x] **Context length: reinstalled with 32k** (active 2026-12-12 14:52).
    Verified: gemma4:26b + qwen3-embedding stay 100% on GPU together;
    loading gemma4:e4b still evicts both (Ollama's estimate, not real use).
    The first install used 52k
    (to match `large.yaml`). With 2 slots, Ollama's memory estimate doubles:
    gemma4:26b and gemma4:e4b evicted each other at both 52k and 32k, and
    the embedding model ran 41% on CPU. At 32k, gemma4:26b + qwen3.5:0.8b +
    qwen3-embedding all stay 100% on GPU. The real memory use was far
    lower than Ollama's estimate (e4b: 3.6 GB actual, yet it still evicted
    26b), which is a point for sallama's own placement.
  - [x] pawn `large.yaml` (2026-12-12, uncommitted in parakeet): prompt
    22,528 + output 8,192 (2k spare under 32k), history 11,000, retrieval
    6,000, `history_step_tokens: 3000`. **`helper_model` left unset**: with 2
    slots it adds only 3 points of reuse (87% → 90%), and the small models
    route skills worse than gemma4:26b (8 test messages): qwen3.5:0.8b
    poorly, with 1 JSON failure; gemma4:e2b acceptably but prefers
    `converse`; qwen3.5:4b well but ~2 s per call, vs 0.4 s for 26b.
  - [x] pawn-server restarted on the new sallm code (14:52, no errors).
    Note: pawn's active model is `openrouter@deepseek/deepseek-v4.1-flash`
    (set with `/model`), so `large.yaml` and the Ollama tuning only apply
    after switching back to an Ollama model. The new prompt layout applies
    to OpenRouter too, where providers with prefix caching bill reused tokens
    for less.
- Lesson for sallama: context size and slot count must be per model
  (embeddings need ~8k and 1 slot; chat needs 32–64k and 2+ slots). Ollama
  only has one global setting.
- [x] `/api/show` calls: not a problem. ~1,000 come from litellm (two
  model-info lookups before each `ollama_chat` call); ~1,800 from a UI that
  listed all 50 models 19 times on 2026-12-10 between 17:00 and 18:00. Each takes
  1–10 ms and never touches the GPU. sallama answers them from its
  registry anyway.
- [~] Speech on GPU: **dropped from M0.** It already used CUDA and hit an OOM
  next to Ollama; moving it back now would bring the crashes back. This is
  M4's job (one owner for GPU memory).
- [ ] Record numbers: time to first token, prefill time, cache reuse %, model
  loads/day, peak VRAM. These are the targets to beat.

**Decided 2026-12-12: no side-by-side phase.** Build until sallama works
well, then stop Ollama and run it on port 11434; comparison tests come after.
Until the cut-over, test only what does not compete with Ollama for GPU
memory. pawn's chats run on OpenRouter for now, but its memory search still
calls Ollama for embeddings, so the cut-over needs at least chat-free
embeddings working (done, below).

**M1 progress (2026-12-12): embeddings work end to end.**
- Package `src/sallama/`: Ollama-layout store, GGUF metadata reader,
  `pull` from registry.ollama.ai (resumable, digest-checked), one
  `llama-server` process per model, load on demand, `keep_alive` unload,
  `/api/{version,tags,show,ps,embed,embeddings,pull,delete}` and
  `/v1/{models,embeddings}`. CLI: `serve`, `pull`,
  `list`, `rm`, `ps`.
- Engine: Ollama's own `llama-server` build
  (`/usr/local/lib/ollama/llama-server`), which needs
  `GGML_BACKEND_PATH=.../cuda_v13/libggml-cuda.so` to see the GPUs. It is
  tied to Ollama's version; replace it with a llama.cpp release build before
  uninstalling Ollama.
- `pull qwen3-embedding:0.6b`: 639 MB in 7.6 s; model id `ac6da0dfba84`,
  the same as Ollama's, so the layout matches byte for byte.
- Embeddings vs Ollama: identical for short texts, cosine ≈ 0.9995 for
  longer ones, after matching Ollama's q8_0 KV cache. Too small to change
  search results. pawn's litellm embedder works against it unchanged.
- Speed: 28–34 ms for 8 texts warm; reload 0.6 s; the first load ever took
  20 s (one-time GPU warm-up).
- Engines die with the server, even on `kill -9` (`PR_SET_PDEATHSIG`).
- Tests: 42 unit, 2 live (`uv run pytest -m live`).
- Not done: reading the existing Ollama store (needs read access to
  `/usr/share/ollama`, mode 700); embedding model uses ~2 GB at 8k context
  (pawn's chunks are 512 tokens, so 2–4k would do); pawn's own RAG embedder
  (sentence-transformers on CPU) not moved.

**M1 progress (2026-12-12): chat works end to end.**
- `/api/chat`, `/api/generate` (incl. `raw`), `/v1/chat/completions`,
  `/v1/completions`; streaming, tools, thinking (`think` bool or level,
  OpenRouter-style `reasoning`, `reasoning_effort`), images, `format` (json
  or schema), Modelfile params as defaults, Modelfile SYSTEM, empty request
  = load/unload. llama-server renders the model's own Jinja template and
  parses tool calls and reasoning; `chat.py` only maps fields.
- Replies carry an extra `prompt_cache_count` (tokens reused from the KV
  cache), so reuse is visible without logs. `bench/cache_bench.py --url`
  now targets any server.
- Chat launch defaults, measured with the M0 benchmark (gemma4:e4b, 20
  turns, sallm's cache-friendly layout):

  | setting | reuse | prompt time | wall |
  |---|---|---|---|
  | tuned Ollama (M0) | 86.6% | 1.16 s | 20.9 s |
  | sallama, split over both GPUs | 75.6% | 3.53 s | 22.2 s |
  | + one GPU (CUDA0) | 75.4% | 1.17 s | 13.1 s |
  | + checkpoint every request (default now) | 86.8% | 0.95 s | 16.1 s* |
  | one GPU, separate slots instead | 86.2% | 0.82 s | 13.1 s |

  *Longer answers in that run (2,431 vs 1,909 tokens), same 165 tok/s.
  Splitting crossed GPU1's x4 link. Sliding-window models (gemma) reuse the
  cache only up to a checkpoint, and llama-server spaces them 8,192 tokens
  apart by default; `--checkpoint-min-step 0 --ctx-checkpoints 8` fixes it
  for ~0.2 GB host RAM each. Separate slots did as well but cost +0.4 GB
  VRAM and +1.4 GB RAM, so slots share one 32k pool (`--kv-unified`).
- Verified live: pawn's litellm paths (`openai/` with sallm's `reasoning`
  options, `ollama_chat/`, `ollama/`), tool calls, thinking split out,
  vision (projector from the Ollama manifest loads), JSON schema, client
  disconnect cancels generation, two requests run on two slots. Tests: 73
  unit, 5 live.
- First load of a model ever: 10–20 s (one-time GPU warm-up); later loads
  ~1–5 s.
- Gaps: `num_ctx` is ignored (context is per-model config, not per
  request); qwen3.5's `draft` layer (speculative decoding) is not used yet;
  two parallel requests reached ~125 tok/s total vs 165 for one, which is
  worth a look in M3; `/api/generate` returns no `context` tokens.
- Left for M1 exit: cut-over (stop Ollama, serve on 11434 as a systemd user
  or system service), then pawn runs on it for a day.

**M1 finished (2026-12-12), except its exit test**
- *Own engine*: `sallama engine install` clones Ollama's llama-server,
  its libraries and the CUDA 13 backend (1.1 GB, shared blocks on btrfs: no
  extra disk) into `~/.local/share/sallama/engine/<name>`, with
  `current` pointing at the one in use (`engine list|use`). Ollama upgrades
  or uninstalls no longer touch it. Decision: keep Ollama's build rather
  than upstream llama.cpp for now: it supports gemma4, qwen3.5/4, the
  decision models and the draft models Ollama ships, and it is what we
  measured. Trying upstream is a later step.
- *Speculative decoding*: manifests with a `draft` layer (gemma4:26b's
  `gemma4-assistant`, qwen3.5:0.8b) get it attached as
  `--model-draft … --spec-type draft-mtp` (as a plain draft model the engine
  aborts), tokens per step from the model's `draft_num_predict`. gemma4:26b:
  116 → 169–193 tok/s single requests, ~60% accepted; 20-turn bench 150
  tok/s and 35.2 s wall vs tuned Ollama's 38.2 s (Ollama never used this
  draft). Per-model `draft: off`. qwen4:35b-a3b's built-in MTP heads (which
  Ollama used) were slightly slower here (34% accepted): left off.
  gemma4:26b's split moved to 70/30 so the draft fits on GPU0.
- *Import*: `sudo …/sallama import-ollama [models] [--dry-run]` reads
  Ollama's store (root only), clones blobs into the user's store (shared
  blocks) and gives them to the user. Not run yet.
- *Upstream llama.cpp test* (planned below) replaced by: every model used in
  the last two weeks loads and answers on the pinned engine (12/12).
- Left: the exit test. Install the user service, run pawn on it for a day,
  then compare with M0.

**M1 — Proxy with one engine**
- Install `llama-server` (CUDA build for sm_120; no CUDA toolkit is installed
  yet, so use a prebuilt release or a container).
- Registry that reads the Ollama store; Ollama + OpenAI chat and embed APIs;
  streaming pass-through; static config (which model on which GPU).
- Test every model from §1 on upstream llama.cpp; list those that fail.
- Exit: pawn runs against sallama for a full day with nothing else
  changed.

**UI-1 progress (2026-12-12): built.**
- Admin API (`admin.py`) on `$XDG_RUNTIME_DIR/sallama.sock`, mode 600;
  not reachable on the network port. State, models, logs, config; load,
  unload, reload (waits for in-flight requests), set, config reload, pull,
  delete. The UI polls `/admin/state` once a second instead of an event
  stream: simpler, and fast enough.
- `sallama top` (Textual, `[ui]` extra): Overview, Models (edit dialog,
  pull with progress, delete with confirm), Logs. Subcommands `load`,
  `unload`, `reload`, `set`, `config [show|reload]`.
- Edits go to `~/.config/sallama/config.yaml` (default path now) with
  comments kept and a `.bak`; values are checked first. keep_alive applies at
  once; device, context and slots flag the model "settings changed" until
  reloaded. Per-model `keep_alive` added.
- Request and load stats kept in memory for 15 minutes (`stats.py`): reuse %,
  tok/s, failures, loads.
- Tests: 88 unit (admin API, config round trip, stats, the UI driven
  headless against the fake engine), 5 live.

**Found while preparing the cut-over (2026-12-12)**
- Used in the last two weeks (Ollama's log): 12 models, all pulled (95 GB).
  The registry now has newer builds of three tags than Ollama's copies
  (gemma4:26b 18.7 GB vs 17 GB, qwen3.5:0.8b, qwen3.5:4b).
- All chat models carry their own Jinja template; all load and answer.
  `d1-omni:600m` and `d3:4b` are "decision" models served only on
  llama-server's `/v1/systemone`: any other `/v1/*` path is now forwarded to
  the model's engine.
- Engines see only their own GPUs (`CUDA_VISIBLE_DEVICES`, PCI order):
  llama-server opened a context on every visible card, ~0.3 GB wasted each.
- `--n-gpu-layers 999` removed: it overrode `--fit`, so a model larger than
  the cards could not spill to RAM. qwen4:35b-a3b (37 GB) now loads in 7.6 s.
- Chat models over 13 GB use both GPUs unless set otherwise.
- gemma4:26b on both GPUs: 106 tok/s, prompt 6.0 s over the 20-turn bench
  (tuned Ollama: 125 tok/s, 3.4 s, but with the older, smaller build).
  `--tensor-split 75,25` (more on the faster GPU0): 116 tok/s, 5.0 s, set in
  the config. Separate slots, batch 1024 or checkpoint spacing did not move
  generation speed. Re-measure after the cut-over with GPU0 free.
- Files: `deploy/sallama.service` (user service), `deploy/check.sh`,
  `deploy/cutover.md`.

**First use after stopping Ollama (2026-12-12)**: qwen4:35b-a3b, then
gemma4:26b failed: qwen4 still held 24 GB over both cards for its
keep_alive, and M1 never unloaded anything to make room (Ollama does).
Stopgap until M2: a load that fails for lack of GPU memory unloads one idle
model (on the GPUs it needs, largest first, never one with requests in
flight) and tries again, until it fits or nothing idle is left. Checked live:
qwen4 → 26b → qwen4 → e4b → 26b, 2–6 s each, the embedder stayed loaded.
Notes: a fixed `--tensor-split` turns off `--fit`, so that model fails
instead of spilling to RAM; llama-server sometimes aborts on an assert
rather than reporting out of memory (detected from the whole run's log). Load
errors now show llama-server's error lines, not the log. M2 should place
models before loading instead of reacting to failures.

**UI-1 (with the cut-over, before M2)**: admin API on the Unix socket;
`sallama top` with Overview, Models and Logs; subcommands `load`,
`unload`, `set`, `config show|reload`; edits saved to the YAML. Exit: a
model can be pulled, configured, loaded and deleted without opening the
config file, and the Overview matches `nvidia-smi`.

**M2 progress (2026-12-12): built; deployed as a system service.**
- *Verified first*: slot save/restore on our engine keeps gemma's
  sliding-window cache across a restart. gemma4:e2b on CPU, 3k-token prompt:
  after a restart with restore, 3,037 of 3,056 tokens reused, against 0
  without; save 7 ms, restore 5 ms, 30 MB (~10 KB per token). Slots that hold
  a cache report `n_prompt_tokens` in `/slots`.
- `scheduler.py` (pure): classes and `classify` (header, client rules, model
  rule or setting, default); `PriorityGate` (by class, then arrival); memory
  estimate from GGUF (per-layer KV, sliding-window layers sized by window,
  shared-KV layers skipped, `--tensor-split` honoured; gemma4:26b at 32k:
  0.63 GB KV); eviction score = reload cost × (requests/h + recency) × class
  weight ÷ GB freed; `choose_victims` skips pinned, busy and young models
  (`min_residency`, unless the request outranks what the model serves).
- `manager.py`: per-model gate admits as many requests as slots, by class;
  loads go one at a time by class; before a load, unload by score what the
  estimate says is in the way (a measurement from an earlier load of the
  same settings replaces the estimate, `measured.json`); a model without its
  own device moves to the other GPU when that avoids an eviction
  (`move_to_fit`); out-of-memory is still caught: unload one more by score,
  or wait up to `load_wait` for busy models. Models larger than the cards ask
  for 80% of each card (they spill to RAM anyway). Estimate checked live:
  embedder 2.17 GB est. vs 1.87 GB real.
- Pins: `pin: true` per model; loaded at start (and again if the engine
  dies), never evicted or unloaded when idle.
- Cool-down (`cooldown.py`): unloading a chat model saves its busy slots to
  `/dev/shm/sallama-<uid>/<model>/<fingerprint>/` (fingerprint = weights,
  context, slots, KV flags, draft, engine build); loading it again restores
  them before the first request. 30 min, 16 GB in RAM, the oldest beyond that
  move to `~/.local/share/sallama/parked`. Also on server shutdown, so a
  restart keeps the caches. Weights: page-cache share measured with
  `mincore` every 30 s for loaded and warm models (input to the reload cost);
  warm models' weights read back with `posix_fadvise(WILLNEED)` within 48 GB,
  leaving 16 GB of RAM free.
- Request classes reach the scheduler through a context variable set by an
  ASGI middleware; each request's class, client and queue wait are logged.
- Tests: 110 unit (17 new for the scheduler: rules, gate order and
  cancellation, KV estimate, victims, eviction before load, move to fit, pins,
  park/restore round trip and discard on changed settings, disk spill and
  expiry, priority admission, classification, knobs, measured VRAM, mincore).
- Hysteresis beyond `min_residency` not done; not needed by the replay.

**M2 exit checks (2026-12-12): both pass.**
- *Unload/reload keeps the cache* (live, system service, gemma4:26b, 12k-token
  conversation, `bench/reload_check.py`): turns 2–3 reused 99.7%;
  `admin unload` took 0.52 s including parking 12,107 tokens (914 MB, ~75 KB
  per token: a full 32k slot ≈ 2.4 GB); the next turn reloaded the model,
  restored the slot and reused **99.7%** (12,090 of 12,126 tokens; target
  ≥ 80%, was 0%), 3.6 s including the load. Making room for 26b, the
  scheduler unloaded gemma4:e4b before the load (no out-of-memory retry) and
  left the embedder on GPU1.
- *Replay* (`bench/replay.py`): the Ollama journal from 2026-12-10 to
  2026-12-12 15:00, 5,078 requests over 2.6 days (2,026 embed, 2,020 chat,
  1,032 systemone), through the same scheduler code on a virtual clock with
  sallama's settings and measured memory. Ollama: 152 loads (77 of them
  the embedder, reloaded after every idle timeout).

  | sallama setting | loads | failed for memory | loads that waited |
  |---|---|---|---|
  | keep_alive 5m (Ollama's default then) | 125 | 0 | 2 (max 33 s) |
  | defaults (keep_alive 30m) | **85** | 0 | 1 (28 s) |
  | + embedder pinned | **46** | 0 | 1 (28 s) |

  The waits are in the M0 benchmark (14:37–14:48 on 12-12): gemma4:26b
  needing GPU0 while the helper model had loaded < 60 s before for the same
  class (anti-thrash, as designed). The replay found one estimator gap: a
  model measured on one GPU and placed on the other fell back to the formula
  (gemma4:e4b: 7.5 GB by formula, 4.8 GB real; gemma's per-layer embeddings
  stay in RAM). Fixed: a single-GPU measurement now carries over to the other
  card. Limits: Ollama's log does not name each request's model, so requests
  are given the model loaded most recently for their kind; a helper used next
  to a main model counts as one model for both servers. Loads take no time in
  the replay.
- Suggested: pin the embedder (`sallama pin qwen3-embedding:0.6b`).

**UI-2 progress (2026-12-12): built.**
- Overview: class, queue and oldest wait, requests/min per model; pinned,
  "moved to fit" and "restored N tok" marks; warm models with parked caches,
  page-cache share and cool-down left; loads waiting; evictions and parked
  RAM in the 5-minute line.
- Models: temperature (hot / warm / cold with cached share), pin (`P`),
  class; priority editable in the dialog.
- Requests (tab 3): time, client, model, class, prompt and reused tokens,
  wait, time, tok/s, result; filter by model or client.
- Config (tab 4): scheduler settings (`e` edits), priority rules (`a` adds,
  `x` removes), pins and model classes. Logs moved to tab 5.
- Admin API: `/admin/scheduler`, `/admin/scheduler/set`, `/admin/priority`,
  `/admin/requests?q=`; `pin` and `priority` via `/admin/set`. CLI: `pin`,
  `unpin`, `priority [add|rm|set]`, `scheduler [KEY VALUE]`.

**M3 progress (2026-12-12): session affinity and per-slot parking.**
- Found first (CPU probe, our engine build): with `--kv-unified`,
  llama-server's `--cache-idle-slots` (on by default) moves every *idle*
  slot into its in-process RAM cache (`--cache-ram`, 8 GB) and clears it as
  soon as another slot gets a task. Saving such a slot gives `n_saved: 0`.
  So M2's unload parking only kept the slot used last; the other
  conversations lived in the engine's RAM cache and were lost with the
  process. With `--cache-ram 0` idle slots keep their caches, `id_slot` is
  honoured on `/v1/chat/completions`, and save → erase → restore gives the
  cache back (165 of 169 tokens reused).
- So sallama now owns the slots (`scheduler.affinity`, on by default;
  chat engines start with `--cache-ram 0`):
  - Session key (`sessions.py`): `X-Session-Id`, else a hash of the system
    prompt + first user message (raw prompts: their first 8k characters),
    stable turn after turn. Also a system-prompt hash.
  - Each request gets a slot (`id_slot` added to the body): the
    conversation's own idle slot; else an empty one; else, for a new
    conversation, one with the same system prompt (prefix reuse); else the
    least recently used. A second turn of the same conversation in flight
    takes another slot.
  - A slot given to another conversation is parked first (one file per
    conversation, `s-<hash>.bin`, same folder, budget and cool-down as M2);
    a conversation with a parked cache gets it restored into its new slot
    before the request. Caches under `park_min_tokens` (512) are not parked.
  - KV pool: before a request, if the other slots + this request's estimate
    (characters / 3 + `max_tokens` or 4096) would not fit in the context,
    the least recently used idle slots are parked and erased.
  - Unload parks every slot under its conversation; reload restores each
    into the slot it held, with its owner, and parked conversations wait
    for their next turn. M2's parked files (`slot<N>.bin`) are still read.
- UI: Overview notes "N conv in slots, M parked"; Requests has a SLOT column
  (⇡ when the parked cache came back); Config has `affinity` and
  `park_min_tokens`. Admin state: per-slot owner/tokens, parks, restores.
- Checked end to end against the real engine on CPU (qwen3.5:0.8b, 926-token
  prompts, two conversations alternating): with 1 slot every return turn
  restored its parked cache and reused 922/926 tokens; with 2 slots each
  stayed in its slot, nothing parked. Unit tests: 120 (10 new).
- Deployed 2026-12-12 (service restarted, smoke test passed).
- Reporting: `/v1` already carried `usage.prompt_tokens_details.cached_tokens`
  (from llama-server, streamed and not) and `/api/chat` `prompt_cache_count`.
  Added (not deployed yet): `X-Context-Window` header on chat/generate/`/v1` replies, and in
  `/api/show` a `context_window` field plus `num_ctx` in `parameters` (the
  window as served; `model_info` keeps the trained length). pawn and sallm do
  not read it yet: pawn's `large.yaml` hard-codes a 32k budget.
- **30-turn baseline (2026-12-12, live, gemma4:26b, `bench/cache_bench.py`
  with pawn's large.yaml budgets 22,528 / 11,000, controller call before
  every answer, results `bench/results/sallama_m3_26b_30t.json`):**
  - Prompt time is flat: 192 ms average on turns 2–10, 208 ms on the last
    10, while the prompt grows from 1.8k to 8.7k tokens. Overall reuse 91.1%.
  - Per turn reuse ≥ 90% from turn 13 on; turns 2–12 are at 80–90%.
  - Not a server miss: every turn recomputes the same ~400 tokens, i.e. the
    previous answer (its gen tokens, 44–300) + ~180. sallm puts the goal and
    retrieved memories after the history, so the new prompt diverges where
    last turn's tail began: last question, last answer, new tail and new
    question are recomputed. Constant in tokens, so falling in %: < 90% only
    while the prompt is under ~4k tokens. Keeping each turn's tail in the
    history would reuse the answer too, at the cost of a longer history.
  - Affinity worked: controller and conversation each kept a slot; 1 park
    (a leftover session from before the run), 0 restores. History was not
    trimmed (8.7k < 11k), so dropping old messages is still untested.
  - Read on the exit test: "≥ 90% per turn" fails on short prompts by
    construction; "flat time to first token" passes. Suggest judging by
    recomputed tokens per turn (≈ last answer + new input) on real pawn
    prompts, which start larger (skills, tools).
- **Checkpoint cap (2026-12-12):** chat engines already ran with
  `--ctx-checkpoints 8 --checkpoint-min-step 0` (since M1). Each gemma4:26b
  checkpoint is 106 MB, and they go into every parked cache: M2's 914 MB file
  for 12k tokens was mostly checkpoints. Same 30-turn bench per cap, each
  with its own `X-Session-Id`, then unloaded to measure the parked file:

  | cap | reuse | prompt ms, turns 2–10 → last 10 | parked (≈9k tok) | unload + park |
  |---|---|---|---|---|
  | 8 | 91.1% | 192 → 208 | 1.10 GB | 0.57 s |
  | 4 | 90.9% | 191 → 214 | 0.66 GB | 0.44 s |
  | 2 | 60.9% | 314 → 763 | 0.43 GB | 0.38 s |

  Default now 4 (not deployed): same reuse, 40% smaller parked caches
  (~24 conversations in the 16 GB budget instead of ~14). 2 breaks: each
  request makes 2 checkpoints, so the one the next turn needs is gone; 4
  keeps two requests' worth, which is thin if a client interleaves more
  requests in one session (per-model `extra_args` can raise it). Changing
  it changes the fingerprint: chat caches parked under 8 are discarded once,
  and memory is measured again on the first load.
- **sallm side (2026-12-12, sallm-agent branch `server-session-window`, not
  committed):** `sallm/server.py`.
  - `X-Session-Id: <session_id>` on the main ReAct calls only (added in
    `react_kwargs`); controller, extraction and HyDE calls send none, so the
    server keys them by their prompt and they share a slot of their own
    instead of taking the conversation's. Matters most once history is
    trimmed: the derived key (system + first user message) changes at every
    drop, the header does not. litellm forwards the header for `openai/`,
    `ollama_chat/` and `ollama/` (checked with an echo server).
  - At startup the Agent reads `context_window` from `/api/show` and, if
    prompt + reply + 2k spare would not fit, shrinks the budgets (reply gives
    way only once the prompt would get under half; history, retrieval and
    history step in proportion). Never grows them; plain Ollama has no field,
    so nothing changes there.
  - Both only for local or private-network servers (`send_session_id`,
    `fit_window`: None = auto), so conversation ids never go to OpenRouter
    and the like. pawn needs no change: it already passes its conversation
    id as `session_id`.
  - 199 sallm tests pass (7 new). Live: a sallm conversation's slot showed
    owner `h:m3-live-check`, second turn 353/375 reused in the same slot.
    The window fit waits for this server's restart (`/api/show` field).
- Not done yet in M3: a run long enough to trim history, the real pawn exit
  test (pawn is on OpenRouter now; needs switching to the local model).

**M4 progress (2026-12-13): speech built, not deployed.**
- **Models:** a speech model is a manifest under a family namespace whose
  config layer (`application/vnd.sallm.speech.config.v1+json`) names the
  worker family, backend and Hugging Face model; no blobs, the files stay in
  the HF cache (parakeet's, via `speech.env.HF_HUB_CACHE`). Catalog
  (`speech.py`): `stt/parakeet-tdt-0.6b-v3`, `stt/whisper-large-v3`,
  `stt/whisper-medium`, `tts/kokoro`, `diarize/nemotron-3`,
  `diarize/sortformer-4spk`, `diarize/pyannote-community-1` (gated),
  `voiceprint/titanet-large`. `sallama pull <name>` fills the cache and
  writes the manifest; the first five used here are pulled.
- **Workers:** `speech_worker.py`, one process per loaded speech model, run
  with parakeet's Python (`speech.python`, default parakeet's venv) and
  `-P`. Stdlib HTTP server; loading and inference are parakeet's own code
  (`pawn_core.transcription`, `pawn_core.tts`, `pawn_diarize` backends and
  extractors), so results match what parakeet did in-process. Audio is
  converted with ffmpeg to 16 kHz mono first. `SpeechWorker` subclasses the
  llama-server engine (start, health, stop, log, out-of-memory detection),
  so the scheduler places, measures, evicts and unloads speech models like
  any other: defaults GPU1, keep_alive 10m, class `speech` (above chat, §4
  rule 2), one request at a time.
- **Endpoints** (`audio.py`): OpenAI `/v1/audio/transcriptions` (json,
  text, verbose_json with word/segment granularity, srt, vtt; extras:
  `char` granularity, `duration`) and `/v1/audio/speech` (mp3, opus, aac,
  flac, wav, pcm via ffmpeg; extra `language`); not OpenAI: `/v1/audio/
  diarize` (turns) and `/v1/audio/voiceprints` (float32 PCM crops ->
  L2-normalised embeddings, several per request). `model` may be the store
  name, the HF id it loads (what parakeet is configured with) or an OpenAI
  name (`whisper-1`, `tts-1` -> `speech.defaults` or the first installed).
- **Measured on GPU1** (cold load to ready / VRAM after load):

  | model | load | VRAM |
  |---|---|---|
  | parakeet-tdt-0.6b-v3 | 10–12 s | 2.9 GB |
  | whisper large-v3 (fp16) | 4.4 s | 2.8 GB |
  | kokoro | 4–15 s | 0.4–0.9 GB |
  | Nemotron-3 -> sortformer 4spk | 5.6 s | 0.7 GB |
  | titanet-large | 4.7 s | 0.4 GB |

  Nemotron-3 resolves to sortformer 4spk because parakeet's NeMo lacks RoPE
  (same fallback as in-process). Round trip Kokoro -> parakeet transcribes
  its own sentence (one word off: "sallm" -> "Sound"); whisper with
  `language=it` exact.
- **parakeet side** (branch `sallama-speech`, not committed):
  `pawn_core/speech_client.py`. With `models.speech_server` set,
  `TranscriptionEngine` (nemo and whisper), `TTSEngine` (Kokoro) and
  `DiarizationEngine` (backend + voiceprint extractor) send the work to
  sallama and load nothing; chunking, timestamps and gallery matching
  stay in parakeet. Live against a test instance: chunked parakeet,
  multi-file conversation offsets, whisper, Italian Kokoro and a full
  `diarize()` with voiceprints. 9 new tests; the 7 failing parakeet tests
  fail without this change too. `speech_server` is commented out in
  pawnai.yaml until sallama is restarted with the audio endpoints.
- **Left in parakeet:** ~~XTTS and the edge command ASR~~ moved in M4b
  (below); parakeet loads no speech model once `speech_server` is set.
- **UI-3:** Overview marks speech workers (♪ family · source, no ctx/slots);
  Models lists them as stt/tts/diarize/voiceprint, size "HF cache"; `ps` and
  `list` show them. 138 sallama tests pass (17 new, metrics and show included).

**M4b (2026-12-13): speech placement by payload, CPU/GPU choice, parallel
chunks, XTTS and command ASR. Built, not deployed.**
- **Why:** pawn kept transcription and diarization on the CPU because long
  recordings ran out of GPU memory; the memory that runs out is the work for
  long audio, not the weights. Measured: parakeet on 25 minutes in one pass
  asks for 20.6 GiB ("Tried to allocate"), Sortformer for 25.8 GiB; attention
  grows faster than the audio.
- **Instances:** a speech model may run as several workers, one per
  placement: the default (`stt/x`) and `stt/x@cpu`, `stt/x@CUDA0` …
  (`manager.instance_key`). Each has its own lock, gate, keep_alive and
  measurement; pins hold only the default one; `unload_all` / delete stop
  them all; `ps` and admin state show the instance key.
- **Device choice:** `device` field (form, JSON, query) or `X-Sallama-Device`
  header: `auto` (default), `cpu`, `gpu`, `CUDA0`, `CUDA1`. A model's own
  `device` under `models:` wins; `speech.client_device: false` ignores the
  client. Replies carry `X-Sallama-Device` (where it ran).
- **Payload-aware placement** (`manager.speech_options`): uploads are decoded
  once (ffmpeg, 16 kHz mono) so the length is exact. The worker empties
  PyTorch's cache after each request; sallama samples the worker's GPU
  memory (nvidia-smi, every 0.5 s) during it, and keeps (seconds, peak bytes)
  per model (`speech-work.json`, last 20). Need = largest bytes per second
  seen × 1.25, never under a longer request's peak. Order: GPUs where it fits
  now (default first) → default GPU after unloading lower-class models in the
  way → CPU (`speech.cpu_fallback`) → the rest. Out of memory: learn the need
  from PyTorch's message, re-rank, try the next (so a 25 min diarization
  went CUDA1 → CPU, the next one straight to the CPU).
  PyTorch's own peak counters read 0 under NeMo; NeMo's CUDA-graph TDT
  decoder crashes ("illegal memory access") after `empty_cache`, so the
  worker turns graph decoding off (same output, 0.04 s per 8 s clip).
- **Long transcriptions** (`chunks.py`, `speech.split`): ≥ 600 s are cut near
  every 300 s at the middle of a silence (ffmpeg silencedetect, ±15 s), the
  pieces run on a worker per GPU with room (a work queue: whoever is free
  takes the next), timestamps moved by each piece's start. Cut even with one
  worker: cutting is what avoids the 20 GiB pass. Live, 25 min (192 × a
  6.8 s sentence + 1 s pause): single CUDA1 request → out of memory; auto →
  5 pieces on CUDA1 + CUDA0, all 192 sentences, words in order, 21.6 s with
  both cold loads (≈2 s per 300 s piece; 3.3–3.9 GB work per piece). A
  second GPU pays off only when warm or for much longer audio.
- **Edge command ASR:** `stt/faster-whisper-{tiny,base,small,medium}`
  (backend `fwcommand`, int8 as pawn ran them). The decode moved to
  `pawn_core/command_asr.py` (used by pawn-server locally and by the
  worker); `/v1/audio/transcriptions` takes `prompt`, `language`, plus
  `languages` (comma list) and `prompts` (JSON), and verbose_json returns
  `language_probability`. Command models are never the default for
  `whisper-1`. Live: 4.4 s cold, 0.25 s warm; prompt honoured; `it,en` → en.
- **XTTS:** `tts/xtts-v2` (resident worker; latents cached per voice), only
  with `speech.accept_licenses: [tts/xtts-v2]` (Coqui CPML). Cloned voices
  via `GET/POST /v1/audio/voices`, `DELETE /v1/audio/voices/{name}`
  (stored as 24 kHz WAV under `~/.local/share/sallama/voices`); `voice`
  `@Name` for built-in speakers. Long input is cut at sentences (≤ 200
  chars). Live: cloned voice 21.5 s cold (upload included), built-in 0.9 s
  warm for 6.3 s of Italian; both transcribe back correctly.
- **parakeet** (`sallama-speech`): `RemoteXTTS` (same `run` as the
  subprocess worker; uploads a voice once as `name-<hash of samples>`, so a
  re-recorded voice gets a new copy), `EdgeASR` remote path and warm,
  `models.speech_device` → `X-Sallama-Device`. pawnai.yaml's sm_120 comment was
  stale (torch 2.9.1+cu128 has sm_120).
- **Metrics:** `sallama_speech_placement_total{event=cpu_fallback|oom_retry|
  split_requests}`, `sallama_speech_chunks_total`. check.sh also forces a CPU
  transcription. 153 sallama tests pass (15 new for M4b); parakeet:
  1274 pass, the 6 failures predate this work.
- **Open:** the TUI Requests tab does not show the device yet (the reply
  header and `ps` do). Work memory is learned per model, not per GPU.

**M5 progress (2026-12-13): built, not deployed.**
- `pull hf.co/org/repo:quant` worked already (registry protocol); checked
  live with `hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M`: pulled,
  chatted on a test instance, removed. `pull` takes several names.
- Speech manifests: see M4.
- `sallama show <model>` (`--json`, `--modelfile`, `--template`,
  `--system`, `--license`, `--parameters`): kind, architecture, quant,
  trained and served context, capabilities, files, effective settings and
  overrides; for speech models the backend, HF model, worker Python.
- systemd unit: done in M2 (`deploy/sallama-system.service`).
- `GET /metrics` (Prometheus text format, no dependency): requests by
  model/class/outcome, request and queue-wait histograms, prompt / cached /
  generated / restored tokens, generation time, loads, load time, unloads by
  reason; gauges for loaded models, VRAM per model and GPU, queue length,
  slot tokens, warm models, page-cache residency, parked caches, GPU memory /
  utilisation / temperature, memory of other processes, RAM.
- `deploy/monitoring/`: docker compose with Prometheus (90 days) and
  Grafana (anonymous viewer) on 127.0.0.1, host network, dashboard
  "sallama" provisioned (15 panels: requests, failures, cache reuse,
  tokens/s, p95 request time and queue wait, loads and unloads per hour,
  loaded-models timeline, VRAM by model, GPU memory and use, queue, parked
  caches, restored tokens). Verified against a test instance: target up,
  every panel query returns data; then taken down. Not running.
- `deploy/check.sh` also checks speech (Kokoro says a sentence, parakeet
  hears "lazy dog") and `/metrics`.

**M2 — Scheduler**
- Queues, priorities, pins, eviction, placement, memory estimator; simulator
  and replay of the Ollama logs.
- Cool-down part 1 moved here from M3: park prompt caches when the
  scheduler (or today's out-of-memory stopgap) unloads a model, restore on
  reload. Unloads already happen, and each one costs a full prompt reprocess
  for every open conversation on that model. Part 2 (weights kept in page
  cache) with it, as an input to the eviction score.
- Exit: in the replay, fewer loads than Ollama's 85 / 2 days, and no requests
  failing for lack of memory.
- Exit also: unloading gemma4:26b mid-conversation and reloading it within
  the cool-down keeps the next turn's reuse ≥ 80% (now 0%).
- UI-2: hot / warm / cold state, parked sessions and page-cache residency;
  queues, priority classes and rules, pins and evictions in the UI
  (Overview queue columns, Requests screen, Config screen, `pin`,
  `priority`).

**M3 — Context and KV**
- Several slots, session affinity, checkpoint cap, parking idle slots when
  a slot is needed for another session (parking on unload is in M2),
  reporting of `cached_tokens` and window size. sallm reads the window size
  from the server.
- Exit: on a 30-turn pawn conversation, ≥ 90% of prompt tokens reused per
  turn and flat time to first token as the conversation grows.

**M4 — Speech**
- STT and TTS workers, OpenAI audio endpoints, parakeet switched to them.
- Exit: one scheduler sees all GPU memory; parakeet no longer loads models
  itself.
- UI-3: speech workers in the Overview and Models screens.

**M5 — Pull and polish**
- `pull` from hf.co, speech manifests, `show` subcommand, systemd unit,
  Prometheus metrics and dashboard for history (the terminal UI shows only
  the present). Ollama-registry `pull`, `list`, `ps`, `rm` are already done
  (M1).

**M6 — Memory congestion (planned 2026-12-19, revised after review)**

Problem: a model arrives that does not fit. `_make_room` estimates and
evicts; `_start` then retries on `OutOfMemory`, evicting one more model each
time and waiting up to `load_wait` (60 s), then fails with a generic 500.
Nothing records how often this happens or why. Candidate causes, not yet
told apart (phase 1 does that before any tuning):
- a wrong estimate (the fixed `SAFETY` margin is 256 MB per GPU);
- speech working memory growing after load, during a request: `_make_room`
  reads `used` once and reserves nothing for it;
- another process taking VRAM;
- two models that cannot both fit evicting each other (thrash).

Two ways it hides today:
- llama-server runs with `--fit` and no `--n-gpu-layers`: short of memory it
  moves layers to RAM and loads anyway, slow, with no `OutOfMemory`.
- `device: cpu` passes `--device cpu` and leaves `CUDA_VISIBLE_DEVICES`
  unset, so the engine likely still opens a CUDA context (~350 MB) on every
  GPU, which `_make_room` (early return for CPU) does not count.

Design (decided with the owner):
- **Congestion events.** One log for LLM and speech (`audio.run` emits into
  it too). Reasons:
  - `oom_failed`: load failed after all retries;
  - `load_wait_timeout`: gave up waiting for busy models;
  - `partial_offload`: loaded, but layers went to RAM (from the load log
    "offloaded N/M layers", or measured VRAM well below the estimate);
  - `thrash`: a model reloaded within `cooldown` of being evicted for the
    same partner (A↔B ping-pong);
  - `evicted_for`: informational only, never counted by the breaker;
  - `substituted`, `refused`, `demoted_cpu`: actions taken.

  Each event records model, client, priority, need and free bytes per GPU
  *at decision time* (in `_make_room`, not only after the failure),
  victims, blocked models, and who else held VRAM (`gpu.vram_by_pid`, best
  effort). Every load also records **estimate vs measured** (`_measure`):
  the cheapest way to tell a wrong estimate from an outside process.
  Stored as JSONL in the data dir with rotation (size cap plus retention
  days). Prometheus `sallama_congestion_total{model,reason,action}` and
  `sallama_estimate_error_bytes`. The existing speech counters
  (`oom_retry`, `cpu_fallback` in `audio.py`, exported by `metrics.py`) are
  folded in or kept with distinct names: no clash. `/admin/congestion`
  returns per-model counts, recent events, estimate error and
  recommendations ("X hit OOM 14 times, 9 from client Y"; "A and B
  ping-pong on GPU0: pin one, or move one with `device`").
- **Reserve speech working memory.** When computing free memory, subtract
  the expected working memory (`work_need`) of busy speech residents still
  running, not only what they use at the instant of the reading.
- **Adaptive safety margin.** `SAFETY` grows per GPU from the observed
  estimate error (e.g. p90 of measured minus estimated), within bounds, and
  shrinks back as estimates hold. It is the cheapest congestion avoidance.
- **Decide early, not after `load_wait`.** The ladder is entered in
  `_make_room` when `choice.enough` is false. If what is in the way is pinned,
  or busy and not freeing soon, step down at once; otherwise wait at most
  `substitute_after` (seconds, short) before stepping down. `load_wait`
  stays the ceiling for the last step only.
- **Degradation ladder** `on_congestion`, default `[substitute, cpu,
  refuse]`, used only when the model cannot be loaded (never instead of
  normal eviction).
  - *Substitute*: route to an already loaded compatible model. **Opt-in
    by default**: a per-model `substitutes: [...]` list, or `auto` per
    model (same kind and architecture family, loaded size not above the
    requested one). Every candidate, listed or auto, must also have a
    context window large enough for the prompt (else `InputTooLong`) and
    the needed capabilities (vision projector if the request has images,
    tools if it has tools). Embeddings are never substituted, even when
    listed, unless the output dimensions match. The substituted turn does
    not claim a slot or park a cache under the original model's session.
    Response keeps the requested name in `model` by default (strict clients)
    and names the real one in `X-Sallama-Routed-From`; setting
    `substitute_report: header | model` changes that. Clients opt out with
    `X-Sallama-No-Substitute`.
  - *CPU*: run on CPU where the model allows it. A CPU engine gets
    `CUDA_VISIBLE_DEVICES=""` and `--device none`, so it opens no CUDA
    context; phase 4 verifies zero VRAM on every GPU, not only that it
    starts.
  - *Refuse*: the breaker below.
- **Circuit breaker per instance** (model and placement, as `instance_key`).
  Counts only `oom_failed` and `load_wait_timeout` (not evictions, not
  thrash): `breaker_threshold` within `breaker_window` opens it. While open,
  no VRAM is touched and requests get 503, `Retry-After` and error code
  `model_unavailable` with the reason. Lower classes are refused first: an
  open breaker still lets a `speech`/`interactive` request through as a
  probe unless it opened on one of those. The cool-down grows exponentially
  and always exceeds the OpenAI SDK's retry backoff, so automatic client
  retries do not keep it open. Half-open: the first real request after the
  cool-down is the probe, with a short `load_wait`; success closes it.
- **Auto-pin to CPU.** `auto_demote: off | suggest | apply`, **default
  `suggest`**, after `auto_demote_threshold` events. Only for models
  allowed by `auto_demote_kinds` (default `[embedding]`) and under
  `auto_demote_max_bytes`; a large chat model on CPU is not a remedy and is
  never suggested. `suggest` shows it in the UI and the recommendations;
  `apply` writes `device: cpu` and `pin: true` through `config_edit` and
  hot-reloads.
- **Knobs** (all through `/admin/scheduler/set` and `/admin/congestion`):
  scheduler keys `on_congestion`, `substitute_after`, `substitute_report`,
  `breaker_threshold`, `breaker_window`, `breaker_cooldown`, `auto_demote`,
  `auto_demote_threshold`, `auto_demote_kinds`, `auto_demote_max_bytes`,
  `safety_adaptive`, `congestion_log_days`; per-model `substitutes`,
  `on_congestion`, `device`. TUI Scheduler screen gets a Congestion section
  (breaker state, counts, estimate error, recommendations with apply); CLI
  `sallama congestion`.
- **Tests.** `FakeGpuHost` in `tests/helpers.py`: a VRAM ledger per GPU with
  a capacity, an injectable external consumer, speech working memory that
  grows during a request, `--fit` behaviour (load succeeds with layers moved
  to RAM when short), readings that can be stale, and CPU placement that
  always fits and uses no VRAM. It plugs into `ModelManager` through
  `engine_factory` and `_gpu_reader`. Scenarios:
  - an LLM load while a long transcription grows: the reservation prevents
    OOM, or the event names speech growth as the cause;
  - concurrent big models: early substitution, no 60 s wait;
  - substitute rejected for a short context window or missing vision;
  - embeddings never substituted;
  - normal evictions do not trip the breaker; repeated `oom_failed` does,
    and the half-open probe recovers it;
  - the A↔B ping-pong produces `thrash` and a recommendation;
  - partial offload is recorded;
  - ladder falls through to CPU (zero VRAM), then refuse;
  - auto-demote suggested for the embedder, never for a large chat model;
  - an outside VRAM grab mid-load is recorded with the right cause;
  - the adaptive margin grows after underestimates.

Phases:
1. `FakeGpuHost`, a test reproducing the race, the congestion log
   (LLM and speech), estimate-vs-measured, `partial_offload` and `thrash`
   detection, metrics, `/admin/congestion`.
2. Speech working-memory reservation and adaptive `SAFETY`.
3. Early ladder entry, breaker with 503 refusal, scheduler knobs.
4. Substitution routing with compatibility checks and headers.
5. CPU step (no CUDA context), auto-demote suggest/apply.
6. TUI section and CLI command.

Exit:
- In the simulator, no request fails with a bare 500 for lack of memory:
  each ends served, substituted, on CPU, or refused with a clear 503, and
  none waits `load_wait` when an earlier step was available.
- On the box: a replay of the real request log (`bench/replay.py`) shows
  every congestion event in metrics and `/admin/congestion` with a cause,
  and `deploy/check.sh` checks that a CPU-pinned model holds no VRAM.

**M6 progress (2026-12-19): phase 1 built, not deployed.**
- `congestion.py`: events in memory and in `home/congestion/congestion-
  YYYYMMDD.jsonl` (kept `congestion_log_days`, default 14, a new scheduler
  knob; 50 MB a day at most). Two reasons beyond the plan: `no_room` (by
  estimate it does not fit even after the allowed evictions, tried anyway:
  the point where phase 3 will decide early) and `oom_retry` (the engine ran
  out of memory although the estimate said it fits: the race itself). Each
  load-time event carries need/free/other per GPU at decision time and free
  per GPU when the engine failed; their difference shows memory taken
  mid-load or a stale reading.
- Manager: `_make_room` keeps the decision per instance; evictions go
  through `_evict_for` (records `evicted_for`, and `thrash` when A comes back
  and evicts the B it was unloaded for, within `cooldown`); `_start`
  records `oom_retry`, `oom_failed`, `load_wait_timeout`; a load whose log
  says "offloaded N/M layers" with N < M is `partial_offload` unless the
  weights are larger than its cards; `_measure` records estimate vs measured.
- Speech: `work_oom` for an out-of-memory during the work (load failures are
  already recorded at load), `cpu_fallback` when it ran on the CPU without
  being configured to. The existing `speech_placement_total` metric is kept
  as is (dashboard); congestion is a separate family, so no clash.
- `/metrics`: `sallama_congestion_total{model,reason}`,
  `sallama_estimate_error_bytes{model,gpu}`, `sallama_congestion_dropped_total`.
  `/admin/congestion?since=&model=` returns per-model counts, failures,
  clients, partners, estimate error, recent events, recommendations.
- Tests: `FakeGpuHost` / `FakeGpuEngine` in `tests/helpers.py` (ledger per
  GPU, external memory, `before_alloc` hook, `fit` mode, `grow`, frozen
  readings); `tests/test_congestion.py` covers memory taken mid-load, a
  stale reading, a pinned model in the way, a busy one until timeout,
  thrash and its cool-down, partial offload (and not for an oversized
  model), the log parse, estimate error, the day files, recommendations,
  admin and metrics. 170 tests pass.
- Not yet: the race has not been seen on the box with this logging; next is
  running it there and reading `/admin/congestion` before phase 2.

**M6 progress (2026-12-19): phase 2 built, not deployed.**
- Speech working memory: `audio.run` reserves `work_need(model, seconds)`
  on the worker's GPU for as long as the request runs
  (`manager.reserve_work`). `outstanding_work` counts what is reserved but
  not yet visible in nvidia-smi: reserved minus how far the worker grew
  above its idle size (`base_vram`, measured a second after load; unknown
  means the whole reservation counts). `_make_room` and `speech_options`
  take free memory from `free_for_decision`, which subtracts it, so a model
  loading during a long transcription goes elsewhere or makes room instead
  of taking the memory the transcription is about to use. The decision and
  its events carry `reserved`. Nothing is reserved before the first
  measurement of a model's work (`work_need` is None).
- Adaptive margin: `manager.safety(gpu)` is the 90th percentile of how much
  the last 20 estimates on that GPU (within 24 h) were low, between 256 MB
  and `safety_max_gb` (default 2). Estimates that were high count as 0;
  models whose weights are larger than their cards (spill by design) are
  left out. Accurate loads push old errors out, so it falls back. The
  congestion log reloads the last day from disk at start, so the margin
  survives a restart. Knobs `safety_adaptive` (default on), `safety_max_gb`.
  The spill check of `estimate` itself keeps the fixed 256 MB.
- `/metrics`: `sallama_safety_margin_bytes{gpu}`,
  `sallama_speech_work_reserved_bytes{gpu}`; `/admin/congestion` adds
  `safety` and `reserved` per GPU.
- Tests: a reservation moves a 10 GB load to the other GPU and the
  transcription then reaches its peak (without it, the load takes the GPU
  and the work runs out of memory); outstanding work shrinks as the worker
  grows; the margin follows errors, caps, falls back, ignores spills and
  over-estimates, survives a restart, makes a load evict by estimate instead
  of failing in the engine; knobs and metrics; a real speech request holds
  its reservation while it runs and releases it. 178 tests pass.
- Caveat: the reservation starts once the request holds its slot, so a load
  decided in the instant between the worker's placement and its first call
  does not see it.

**M6 progress (2026-12-19): phase 3 built, not deployed.**
- Circuit breaker per instance (`manager.breakers`, `congestion.Breaker`):
  `breaker_threshold` (3) failed loads (`oom_failed`, `load_wait_timeout`)
  within `breaker_window` (10 min) open it for `breaker_cooldown` (60 s),
  doubling on each reopen up to an hour; 0 turns it off. While open, a
  request that needs the model loaded gets `ModelUnavailable` (503) at once,
  with no memory touched and no failure counted (event `refused`); a loaded
  model is never refused. A request of a higher class than every failure
  that opened it goes through as a probe. After the cool-down the first
  request is a half-open probe with a short wait (10 s, at most
  `load_wait`); others are refused meanwhile; success closes it, failure
  reopens it for twice as long. Transitions are `breaker` events. An
  operator's `/admin/load` closes it first; `POST /admin/congestion/reset`
  closes one or all.
- HTTP: any `OutOfMemory` is now 503, not 500. `ModelUnavailable` adds
  `Retry-After` (the breaker's remaining cool-down, else up to 30 s) and code
  `model_unavailable` (Ollama: top-level `code`; OpenAI: `error.code`, type
  `server_error`). The OpenAI SDK honours `Retry-After`; its retries are
  refused without counting, so they cannot keep the breaker open. A failed
  load through `manager.use` also ends as `ModelUnavailable`; speech still
  moves on to its next placement (it is an `OutOfMemory`).
- Ladder: `on_congestion` (scheduler, default `substitute,cpu,refuse`, and
  per model) is parsed and validated; "refuse" is always last. Steps are
  pluggable (`manager.fallbacks`), none registered yet, so behaviour stays
  as before until phases 4 and 5 add `substitute` and `cpu`. With steps
  available, `use()` gives up early (`NoRoom`, internal): at once in
  `_make_room` when it does not fit and nothing in the way can free up
  (pinned, or nothing left to unload), before unloading anything; or after
  `substitute_after` (5 s) waiting for busy models, instead of `load_wait`.
  If no step applies it tries the load in full and refuses on failure; a
  load that already failed is not tried twice. A request served by a step
  claims no slot of its conversation there; `lease.routed_from` names the
  model asked for (headers come with phase 4).
- Knobs: `on_congestion`, `substitute_after`, `breaker_threshold`,
  `breaker_window`, `breaker_cooldown`; per model `on_congestion`.
  `/admin/congestion` adds `breakers` and `ladder_steps`; `/metrics`
  `sallama_breaker_state{model,state}`; a recommendation for refusals.
- Tests: opens after 3 failures and refuses without touching memory; off at
  0; a higher class probes and reopens it twice as long; half-open refuses
  during a probe, reopens on failure, closes on success; evictions and
  thrash never trip it; operator load and reset close it; with a step
  registered, a pinned model in the way steps down without a load attempt,
  a busy one after `substitute_after` (not `load_wait`); no step applying
  means a full try then 503; one attempt only after a failure; a model's
  own `refuse` ladder skips steps; 503 bodies and `Retry-After` on both
  APIs; knobs. 191 tests pass.

**M6 progress (2026-12-19): phase 4 built, not deployed.**
- Per-model `substitutes` (opt-in; config, `/admin/set`, `off` clears):
  a list of models in order, or `auto` (loaded models of the same kind and
  architecture, no larger by file size, largest first). Only models already
  loaded are candidates: substitution never loads anything. The step counts
  as available only for models with `substitutes` set, so every other model
  keeps the full `load_wait` and no early step-down.
- Checks per request (`RequestInfo.needs`, set by the API from the body
  before `use()`): the candidate's slot window must hold the prompt
  (estimated at 3 characters a token, plus the reply limit), a projector
  when the request has images, "tools" in its chat template when it has
  tools. Embeddings: never with `auto`; a listed one only with the same
  output size (`embedding_length`). Speech: never (its own placement
  ladder). `X-Sallama-No-Substitute: 1` opts a request out.
- Responses: `X-Sallama-Routed-From` (asked for) and `X-Sallama-Served-By`
  (answered) on chat, generate, OpenAI chat/completions, embeddings and the
  `/v1/*` passthrough. The body's `model` stays the requested name unless
  `substitute_report: model`. Limitation: a streamed OpenAI passthrough
  forwards the engine's bytes unchanged, so its `model` field is whatever
  the serving engine writes; the headers are still right.
- The substituted request runs in the serving model without a session, so
  it claims no slot of the conversation there and leaves its cache alone;
  the event `substituted` names the partner and the reason (`no_room`,
  `load_wait`, `oom_failed`).
- Tests (`subbox`: a pinned model keeps the requested one out, candidates on
  the other GPU): auto picks the largest same-architecture model not larger
  than the request, without a load attempt; listed order; window, tools and
  vision checks; opt-in (no early step-down without `substitutes`), client
  opt-out, a model's own `refuse` ladder; unloaded listed models skipped;
  embeddings only listed and same size; HTTP headers and `model` field both
  ways, embeddings headers; knobs. 199 tests pass.

**M6 progress (2026-12-19): phase 5 built, not deployed.**
- CPU engines: `device_env("cpu")` sets `CUDA_VISIBLE_DEVICES=""` and passes
  `--device none`, so a llama-server on the CPU opens no CUDA context (it
  used to pass `--device cpu` with every GPU visible). `devices_of("cpu")`
  is now `[]` and `estimate` returns `{}` for any CPU spec, so a CPU model
  never counts as GPU memory in eviction or waiting; `partial_offload` is
  not reported for it. `device: cpu` is now accepted by `/admin/set`.
- Ladder step `cpu`: when the model may run on the CPU (`cpu_allowed`: its
  own `cpu_fallback`, else its kind in `cpu_kinds`, default `embedding`, and
  weights at most `cpu_max_gb`, default 2) and there is RAM for it (1.5×
  its weights available), the request runs on a `name@cpu` instance, as
  speech does; event `cpu_fallback`, headers `X-Sallama-Served-By:
  name@cpu`. Order against `substitute` follows `on_congestion`. Speech is
  left to its own CPU fallback. Deviation from the plan's names: the
  allowance knobs are `cpu_kinds` / `cpu_max_gb` (one rule for the CPU step
  and for auto-demote), not `auto_demote_kinds` / `auto_demote_max_bytes`.
- Auto-demote: congestion of a model in the last day (`no_room`,
  `oom_retry`, `oom_failed`, `load_wait_timeout`, `thrash`,
  `partial_offload`, `cpu_fallback`, `substituted`; any instance) reaching
  `auto_demote_threshold` (5), for a model allowed on the CPU and not
  already there: `suggest` (default) adds a `demote` recommendation to
  `/admin/congestion` (with the endpoint to apply it) and logs once;
  `apply` does it; `off` neither. Applying (`POST /admin/congestion/apply`
  or automatically) writes `device: cpu` and `pin: true` to the config,
  reloads settings, unloads its GPU instance and any ladder CPU instance
  once idle, closes its breaker and loads it as a pin; event `demoted_cpu`.
- Knobs: `cpu_kinds`, `cpu_max_gb`, `auto_demote`, `auto_demote_threshold`;
  per model `cpu_fallback`. `on_congestion` set in memory without "refuse"
  is normalised (refuse appended).
- `deploy/check.sh`: congestion metrics exported, and every model loaded
  with device cpu holds no GPU memory (from `/metrics`).
- Tests: CUDA hidden and `--device none` for CPU; no GPU estimate for a CPU
  spec; the step serves on `name@cpu` with no GPU memory taken and no GPU
  load attempt; refused for a chat model by default, over the size cap, or
  short of RAM; ladder order both ways; over HTTP; demote suggested after
  enough events, not for a model not allowed, not for evictions, not when
  off, and changes nothing; applied by admin (config written, GPU instance
  unloaded, reloaded on the CPU as a pin, zero GPU memory) and
  automatically; knobs. 209 tests pass.

**M6 progress (2026-12-19): phase 6 built; M6 complete, not deployed.**
- CLI `sallama congestion [show|reset|apply] [MODEL] [--since 24h]
  [--events 10]`: safety margin and reserved speech work per GPU, open
  breakers, counts per model (only the columns with events), estimate
  error, top clients, recommendations (with the command that applies a
  demote), recent events. `reset` closes breakers, `apply` moves a model to
  the CPU. `sallama set` takes `substitutes`, `cpu_fallback`,
  `on_congestion`; `sallama scheduler` lists and explains the new keys.
- TUI: a CONGESTION tab (key 6): header with margins, reserved work and
  breakers; a table per model (breaker state, failures, OOM retries, no
  room, thrash, offload, work OOM, substituted, CPU, refused, estimate
  error, clients); recommendations (`A` applies a demote, after a
  confirmation); recent events. `b` closes the selected model's breaker.
  The Config tab lists the 13 congestion knobs with what each means, and
  `e` edits them as before.
- README: what happens when a model does not fit, the new commands and
  config keys.
- Tests: the CLI against the admin API (columns, breakers, hints, reset,
  apply, window and model filter); the TUI tab headless (tables fill,
  breaker closed and demote applied by keys, knobs listed). 211 tests pass.
  A test fix worth knowing: a pilot click's trailing events can answer the
  next dialog if it opens at once; the test lets them drain first.
- Exit check against the plan: in the simulator, a model that does not fit
  ends served, substituted, on the CPU, or refused with a clear 503 (no
  bare 500), and with a step available it no longer waits `load_wait`;
  every congestion event is in metrics and `/admin/congestion`. Still to do
  on the box: deploy, replay the request log (`bench/replay.py`), run
  `deploy/check.sh`, and confirm llama-server starts with `--device none`
  and no CUDA context.

**M7 — Memory layouts, growing contexts, engine modules (2026-12-24): deployed 2026-12-24.**

Why: bonsai-2:27b and gemma4:26b had unloaded each other 31 times (15
`thrash`, 18 `oom_retry`), and 32k of context is often too little.

- **Measured first** (`bench/layouts.py`, `bench/results/m7_layouts.jsonl`,
  GPU1). gemma4:26b with the experts of 15 layers in RAM: 10.8 GB and 52
  tok/s; of all 30: 4.2 GB and 38 (45 with its draft model). `--ubatch-size
  2048` makes it read prompts 2.4 times faster in that layout (653 -> 1567
  tok/s). `--moe-cache-mib` is slower: not used. A slot saved at 32k restores
  at 64k, with other experts in RAM (7914 of 7919 tokens).
- **Estimates** (`gguf.read_tensors`): bytes of experts per layer, layers
  without a KV cache (qwen35, qwen4exp), embeddings that stay in RAM.
- **Planner** (`layout.py`, `manager._make_room`): fully on a GPU, unloading
  nothing or only what nobody used for `offload_protect`; else the fewest
  experts in RAM (steps of 3 layers) that keep models in use loaded; else a
  loaded model that can shrink gives way and comes back smaller, even if
  just loaded; else M6. Out of memory on load: more experts to RAM before
  anything is unloaded. Back to the GPU after `offload_protect`, when idle
  for a minute. Not a step of `on_congestion`: it runs before the ladder;
  `offload: off` turns it off.
- **Contexts** (`manager._fit_context`): the prompt is estimated, counted by
  the engine when that decides, and the engine's own "too long" error is
  retried once with its exact count. Sizes double up to `ctx_max`. Requests
  running finish first; new ones wait. `num_ctx` raises, never shrinks.
- **Modules** (`modules.py`, `neutrino.py`): Neutrino-2, always with its
  4-bit cache and one conversation slot (with two, or with the standard cache
  at 131k, it forgot its prompt cache), at 131k from the start: 0.8 GB more
  than 32k. 1.5 GB is kept free for what long prompts add.
- **Fixed on the way**: a model squeezed in with layers in RAM had that
  smaller size remembered as its need (bonsai: 6.4 GB for 9.6), so it was
  squeezed again; now it is not, and it moves back too. An engine that did
  not fit was restarted every few seconds while waiting; now when something
  frees up.
- **On the box** (second server, real models): bonsai and gemma in turn: no
  unloading after the first load, 79 and 91 tok/s. gemma from 32k to 131k
  over an 83k-token conversation, cache kept, first fact recalled; bonsai to
  64k likewise. bonsai, gemma, neutrino-2, transcription and voice together:
  all loaded at the end; too much for two cards, so bonsai ran at 15 tok/s
  with layers in RAM. neutrino-2: 115 tok/s on GPU0, tools, thinking,
  122k-token prompt in 36 s. `cache_bench`: reuse unchanged (77.9%).
  `replay.py`, which does not simulate offloading: 46 loads against 45.
- 267 tests pass; `deploy/check.sh` 14 of 14 after the restart. **Still to do**: sallm reading
  `context_window_max`.

**M7 fix (2026-12-25): the image part of a model, and crashed engines; built,
not deployed.** medgemma2:26b next to gemma4:26b, with the experts of 27
layers in RAM, said it was ready and died on the first image; the requests
just after it failed too.

- **Cause**: free memory was counted as total - used, but the driver keeps 370
  MiB of each card for itself, more than the 256 MiB margin. The load lacked 4
  MB for the 151 MB the image part works in. llama-server only logs that,
  answers text, and crashes on an image. gemma4:e4b-it-qat had started like
  that 17 times since 2026-12-12, qwen4:35b-a3b once.
- `gpu.py`: a card's `total` is now used + free, what programs can have.
- `estimate` counts `IMAGE_BUFFER` (256 MiB) for models with a projector.
- `engine.image_part_failed` finds it in the log at load: `ImageOutOfMemory`,
  handled like any load that did not fit (more experts to RAM, or unload
  something), and at last the image part goes to the CPU (`image_cpu`,
  `--no-mmproj-offload`) until the next load.
- A crash before the first byte of an answer is `EngineCrashed`: the request
  is sent once more, to a new engine (chat, generate, completions). A second
  crash is an error that says so. Embeddings only get the clear error.
- **On the box** (second server, GPU0 filled up to 6988 MiB free): auto takes
  30 layers and reads images in 0.6-0.8 s; with 27 forced, the same buffer
  fails, the image part moves to the CPU, images in 0.9-1.1 s. The 26 s of the
  very first image did not come back; not explained, probably the experts'
  first read from disk.
- `tests/test_image_memory.py`: 12 tests, some on a stand-in process that
  really dies. 375 tests pass.

**M8 — Self-tuning from our own logs (planned 2026-12-24; phases 1 to 4 built, not deployed)**

Measured from the logs of 2026-12-12 to 24 (the first two days include
tests; nearly all of it predates M7, so thrash and repeated engine starts are
left out here: M7 is meant to have fixed them).

| Where the time goes | Measured | Lever |
|---|---|---|
| Writing tokens: 81% of LLM engine time (19,100 s against 4,400 s reading prompts) | bonsai-2:27b writes 69 tok/s alone and 65 per slot with two busy, so two slots give ~1.9x. On 12-24, 8 of 56 requests queued, 172 s in all | more slots when requests queue; speculative decoding without a draft model |
| Long prompts on bonsai-2:27b | 522 prompts of 8k+ tokens took 2,419 s to read; 44% reused, and over half of them reused less than a quarter | unknown until we log why (new text, or a cache lost) |
| Parking for another conversation | 1,388 saves, 223 came back (11% from 12-14 on). Up to 450 MB each, 0.15-0.45 s, and the other slot slows down meanwhile | park only when a return is likely |
| Speech memory estimate | 126 s of audio on parakeet: 5.0 GB predicted; 300 s: 11.9 GB. A straight line through the same samples says 0.3 and 0.6 GB (they stop at 13 s, so the truth is in between) | fit a fixed part plus a slope, not the worst ratio |
| Reloads | 1.5 s (bonsai) and 3.3 s (gemma4:26b) from page cache | little to gain: no demand forecasting for now |

Defects found on the way (small, fix first):
- **A pin leaks to extra instances.** `use()` sets keep_alive to -1 for any
  instance of a pinned model, so `tts/kokoro@cpu` never unloads: 8.8 GB of RAM
  held on 12-24. `is_pinned` already says pins hold the default instance only.
- **`work_need` inflates itself.** After an out-of-memory, `audio.run` records
  its own estimate, margin included, as if measured; the next one adds the
  margin again (diarization: 22.1 then 27.7 GB, on 16 GB cards). And one short
  clip sets the ratio for all lengths (90 MB for 2.8 s). Requests with device
  `auto` would be sent to the CPU for it. Today parakeet's go there because
  the client asks (`cpu`): 27x real time, against 138-177x in the few long
  GPU runs we have.
- `server.log` is 27.9 MB, 95% of it access lines, mostly the TUI's polls, and
  is never rotated.

Why no learning today: requests live 15 minutes in memory (`stats.py`) and
`/metrics` keeps totals, not cases. Nothing can be fitted or replayed.

Phases:
1. **Defects above, and a request log.** SQLite in the data dir: requests
   (model, client, class, tokens, reused, wait, slots busy, speed), loads,
   parks and whether each came back, speech memory. No text: salted hashes of
   the prompt's blocks (1,024 characters, ~300 tokens), which tell new text
   from a lost cache. 90 days.
2. **Estimators** (`learn.py`, plain Python, no LLM, no numpy). Each has a
   fallback to today's rule below a minimum of samples:
   - parking: return rate per model, size and client (Beta counts that fade);
     park when rate × time saved > time to save;
   - speech memory: fixed part + slope per model, high quantile; an
     out-of-memory is a lower bound, not a sample;
   - reading and writing speed per layout, for eviction scores (replaces the
     fixed `PREFILL_S_PER_TOKEN`).
3. **Slots that follow the queue.** 2 to 4 for models whose measured speed
   scales; changed only when idle, kept only if tokens/s in all went up.
   Try `--spec-type ngram-mod` on bonsai (the engine has it; untested on this
   architecture).
4. **Offline tuner.** Replay the request log through the simulator
   (`bench/replay.py`, extended to parking, contexts and M7 layouts) and search
   the scheduler knobs nightly on the CPU, at idle. Fit on older days, judge on
   the latest.

Safety: `self_tune: off | suggest | apply`, default `suggest`, like
`auto_demote`. A change is logged with what it was expected to gain, checked
against what it did, and undone if worse. Pins and values set by hand win.

Backtest of the parking rule, on the real sequence of parks (net seconds over
the 12 days, by the time a save takes):

| Rule | 0.15 s | 0.20 s | 0.40 s |
|---|---|---|---|
| today (512+ tokens) | +242 | +172 | -105 |
| fixed 3,000+ tokens | +239 | +210 | +93 |
| learned return rate | +365 | +345 | +263 |
| perfect foresight | +416 | +405 | +369 |

So it learns well but is worth minutes, not hours: slots and long prompts
(phases 1 and 3) are where the large gains can be.

Exit: 450+ requests logged with a cause for every prompt read again; bonsai
tokens/s in all up 30% when requests queue; speech memory within 30% of
measured at 30, 120 and 300 s; no setting changed without a record.

**M8 progress (2026-12-24): phase 1 built, not deployed.**
- Pins: an extra instance (`name@cpu`, `name@CUDA0`) of a pinned model now
  has the model's own keep_alive and unloads when idle.
- Speech memory (`fit_work`): a fixed part plus a slope, raised to cover every
  measurement; beyond the longest one, in proportion to it. An out-of-memory
  is stored as a lower bound (7 days, dropped when longer audio fits in
  less), and stored "measurements" larger than any card are discarded.
  Measured on GPU1 against what the samples up to 13 s predicted: parakeet at
  30 s 0.24 GB (0.32 predicted; 1.19 before), 120 s 0.90 (1.27; 4.76), 300 s
  3.94 (3.17; 11.91). At 300 s it is 20% low, since memory grows faster than
  the audio: one long request corrects it, and an out-of-memory moves on to
  the next device as before.
- `server.log`: 5 files of 10 MB; successful admin GETs are left out
  (uvicorn's `access_log=False` did not do it: the logger is shared).
- Request log (`reqlog.py`, `home/requests.db`, mode 600): requests, loads,
  unloads, parked caches and how each ended, speech memory. Written by its own
  thread from server start; `request_log_days` (90; 0 stops recording).
  `sallama history [MODEL] [--since 24h] [--json]`, `/admin/history`: time
  reading and writing, tokens read again by cause (`reload`, `slot_taken`,
  `other_conversation`, `engine`), speed by slots busy, parks by outcome.
- Checked on a second server with real models: reuse, parking, restoring and
  a reload recorded as they happened, and a shared start that was read again
  got its cause. 285 tests pass.

**M8 progress (2026-12-24): phase 2 built, not deployed.** `learn.py`; what it
knows is rebuilt at start from the last 14 days of the request log.
- `self_tune: off | suggest | apply` (default `suggest`). Measured speeds
  replace guesses in `suggest` and `apply`; the parking rule is scored in both
  and followed only in `apply`.
- Speeds: a fading straight line (fixed part + slope) of seconds to read and to
  write, per instance, device and experts in RAM. Reading replaces
  `PREFILL_S_PER_TOKEN` in eviction scores after 5 measurements. Writing is
  only reported until phase 3.
- Parking: return rate by model, client and size (wider groups until there
  are 10 cases), times what a return saves (measured reading, less restoring,
  by the share of restored caches that was really reused), against measured
  saving time. Whether a conversation came back is known for skipped caches
  too, so the rule is always scored against parking everything, and is not
  followed while it is more than 5 s behind. 1 skip in 20 is parked anyway.
  At unload everything is parked as before.
- Backtest of this code on the logged parks (1,562, of which 254 came back;
  net seconds, by the time a save takes):

  | Rule | 0.15 s | 0.20 s | 0.40 s |
  |---|---|---|---|
  | today | +421 | +343 | +31 |
  | learned | +545 | +524 | +441 |
  | perfect foresight | +617 | +605 | +562 |

  It saves 551 caches instead of 1,562 (at 0.20 s) and keeps 205 of the 254
  returns. The old logs have no client, and reading speeds were fixed per
  model.
- Known bias: a return is known at once, a cache that is not needed only after
  the cool-down (30 min). In a burst the return rate reads high, so it parks
  more than it should, never less.
- Speech memory: between measured lengths it goes from one to the next (a line
  through all of them would say twice too much at 120 s); 5 measurements are
  kept per doubling of the length, so short clips no longer push out a long
  one. Beyond the longest it is the phase 1 estimate, 20% low at 300 s.
- Checked on a second server (gemma4:e2b, one slot, `apply`, cool-down 3 s):
  one conversation among one-off prompts: 33 of 33 returns restored, 19
  one-offs not parked, none missed. 304 tests pass.
- Next: restart, a few days in `suggest`, look at `sallama history`, then
  `apply`.

**M8 progress (2026-12-24): phase 3 built, not deployed.**
- What slots give, from bonsai's engine log by the average number of requests
  running while each was written: 71 tok/s with one, 118 in all with two (1.66x;
  the 1.9x in the table above compared single requests). Three and four are not
  measured on the GPU: both cards were in use. The rule measures them itself.
- `learn.SlotRule`: one more slot (up to `slots_max`, 4) when 3 or more requests
  waited 10 s or more in all for a slot within a day, and the last slot makes
  writing at least 1.1x faster in all. Once 5 requests were written with all
  slots busy the change is judged by the same 1.1x: kept, or undone and not
  tried again for a week. Never below the settings; a `parallel` set by hand is
  left alone.
- Slots share one context, so it grows with them: 9 in 10 requests must fit
  beside each other (bonsai's end at up to 18k tokens, so 3 slots mean 64k). It
  must fit on the GPU without unloading anything, else it is tried again in an
  hour.
- Changed only after 60 s idle, one model at a time, in `self_tune: apply`;
  `suggest` logs the advice and shows it in `sallama history`. Changes are kept
  in the request log (`changes`: reason, expected, measured, outcome) and stand
  after a restart.
- Parked caches survive a change: saved with 2 slots, restored with 3, 603 of
  614 tokens reused. So the number of slots left the fingerprint, which means
  caches parked by the version before are dropped once.
- `--spec-type ngram-mod` runs on this architecture (bonsai-2:9b, on the CPU):
  copying code with one fix 18.5 -> 24.0 tok/s (268 of 311 drafted tokens
  accepted); code with an edit every few lines 20.2 -> 16.0; new text the same.
  It depends on the work, so it stays off; `extra_args` can turn it on.
- `bench/slots.py` measures all this on a GPU with room (12 GB for bonsai).
- Checked on a second server (qwen3.5:0.8b on the CPU, `apply`, idle time cut to
  2 s): requests queued, 2 -> 3 slots, 94 -> 125 tok/s in all, still 3 after a
  restart. 315 tests pass.
- Next: the +30% of the exit line is to be seen on bonsai in real use.

**M8 progress (2026-12-24): phase 4 built, not deployed.**
- `tuner.py`, not `bench/replay.py` extended: the simulator has to know placement,
  evictions, parked caches and M7 layouts, and to run on the server. Each night
  after 03:00, once idle for 10 minutes, a separate process at the lowest
  priority replays up to 28 days of the request log and searches `keep_alive`,
  `min_residency` and `offload_protect`. `sallama tune` runs it now.
- What it minimises: seconds requests waited for loads, for room and for prompts
  read again.
- Guards: 200+ requests over 4+ days; the simulation must give the loads that
  really happened (within 35%), else it says nothing; searched on the older 70%
  of the days, and must win on the latest 30% by 5% and 20 s a day, and still
  by 10 s without its best day (one busy hour made a 10 minute `keep_alive` look
  good). Values set by hand are left alone.
- `self_tune: apply` sets the change without touching the config file, judges it
  after 3 days and 100 requests, and undoes it if worse, or after 14 days
  without enough requests. `suggest` shows it in `sallama history`.
- Checked on the engine logs of 12-14 to 12-24 (12,062 requests; conversations
  unknown): 301 loads simulated, 306 real; 0.75 s to run. It finds nothing worth
  changing: the best is 14 s a day of about 172, chat models only. On the
  scheduler from before M7 it finds the waits M7 removed (423 s a day). So the
  settings are near the best it can find, and its use is to notice when the
  work changes.
- The terminal UI: switching tabs in the first seconds made the old and the new
  tab take turns for up to 10 s and lose keys; fixed.

**M9 — Model watch (planned 2026-12-24; phases 1 to 3 built, not deployed)**

Once a day: is there a model that would serve us better than one we use?
Tried the sources on 12-24, all without a login:

| Source | Gives | Limits |
|---|---|---|
| `registry.ollama.ai` manifests | a newer build under a tag we have (digest differs) | all 9 checked were current |
| `/api/datasets?filter=benchmark:official`, `/api/datasets/{id}/leaderboard` | 50 official benchmarks, scores with model size | GPQA and SWE-bench Verified: 222 rows, none verified; GPQA's first is an unknown model claiming 100% |
| `/api/models/{id}?expand[]=evalResults` | one model's scores | not a documented REST path (documented for the Python client) |
| `lmarena-ai/leaderboard-dataset` (`/rows`, see below) | human votes with error margins, updated daily (434 text models, 233 open) | chat taste; few small models |
| `/api/models?filter=gguf&sort=trendingScore` | new GGUFs, architecture, context, licence, base model | popularity, many "uncensored" copies |
| `mteb/results`, `hf-audio/open-asr-leaderboard` | embeddings, speech-to-text | to be read in phase 2 |

HF calls its eval results "a work in progress feature": each source is an
adapter that may fail alone, and the page says how old its data is.

Pipeline (`watch.py`, in the server; daily with a random offset, cached with
ETags; `sallama watch run` by hand):
1. **What we use**: from the M8 request log: share of requests, tasks (tools,
   images, long context, embeddings, speech), speed, memory.
2. **Gates**: the engine knows the architecture (`muse-glimmer` yes,
   `nemochonk` no, on the current build; otherwise "needs an engine update"),
   a quant fits these cards at a useful speed (`estimate_vram`, M7 layouts),
   context, tools and vision not lost, licence.
3. **Score** against the model in use, only on benchmarks both have. One
   self-reported score never alerts: two independent sources, or Arena with
   margins that do not overlap. Copies and fine-tunes count as their base.
   The base is often missing from a GGUF (bonsai-2, qwen4, gemma4 e4b have
   none), so a small hand-kept `watch.models` map completes it.
4. **Trial** (asked for, never automatic): pull it, run it on the idle GPU at
   `batch`, compare speed, memory and answers on our own prompts. Those need
   an opt-in sample of real requests, kept on this machine.
5. **Tell**: `sallama watch`, a TUI tab, `/admin/watch`, a metric. Levels:
   update of a tag we have; better at the same size; worth a look. Each says
   why, the size on our cards, and the command to pull. `dismiss` silences a
   model until its next version. Embedding models carry a warning: a new one
   means computing every stored vector again.

Privacy: only public lists are fetched and matched here, without a token or
our model names, except tag checks, which ask Ollama's registry about the tags
we have, as `pull` does. `watch: off` stops it all. Nothing is ever pulled or
replaced by itself.

Phases: (1) tag updates, gates, Arena and HF benchmarks, CLI; (2) embeddings,
speech, TUI, metric; (3) trials. Phase 1 needs nothing from M8.

Exit: a week of daily runs with no failed day unnoticed and no alert on a
single self-reported score; one trial ending in a switch or a reasoned no.

**M9 progress (2026-12-24): phases 1 to 3 built, not deployed.** `watch.py`,
`trial.py`; what differs from the plan:
- Arena is read through the dataset server's `/rows`, a page at a time. `/filter`
  hung after ten questions at once. No ETags: a check is about 30 s and some
  hundred small requests a day.
- The architecture test reads the names in `libllama.so`; the size test uses the
  real file sizes of each repository, at 4 bits or more unless the model was
  made for fewer. A mixture-of-experts model that does not say so in its name
  is judged as a dense one, so some are held back as too large.
- "Newer version" (same family, higher number, about the same size) is a level
  of its own evidence: worth a look, whatever the scores.
- Embeddings: MTEB's results repository, five retrieval tasks, 25 models a run
  (GitHub allows 60 questions an hour without a login), kept 30 days. Speech: only
  rows the open ASR leaderboard measured itself; parakeet-tdt-0.6b-v3 has none,
  so it is not compared.
- What it cannot match is not compared and not mentioned: a fine-tune under its
  own name (d3, qwythos) needs a line in `watch.models`.
- What was scored higher but fails a gate is listed apart, with the reason.
- Trials: ten questions a program can check, and the last `watch.samples`
  requests, off by default, the only place prompts are written.
- First real check, with no request log yet, so against every model installed:
  Ternary-Bonsai-2.5-27B (newer version of bonsai-2:27b, 8.3 GB, one card);
  gemma-4-31B (Arena 1452 against 1435, but both cards); Qwen3-Embedding-4B
  (0.678 against 0.585 on five tasks); ARK-ASR-3B (4.8% against whisper's 7.4%, no
  worker for it). Held back as too large: GLM-5.3-Flash, Qwen3.8-Flash-Next,
  Ornith-1.5-397B. All tags current.
- First real trial, two installed models, 80 s: qwen3.5:4b 10 of 10, 207 tok/s,
  4.7 GB; qwen3.5:0.8b 2 of 10, 757 tok/s, 2.3 GB (it thinks until it runs out).
- 363 tests pass. The exit line needs a week of use.

**Later, only if the numbers ask for it**: vLLM engine for safetensors models
with high concurrency.

**M7 fix (2026-12-26): layouts over two GPUs; built, not deployed.** On
2026-12-25 gemma4:26b ran with the experts of 18 layers in RAM for 1,099
requests: prompts at 182 tok/s instead of 2,798, 2,718 s of reading. 91% of
that was two runs of 40 minutes that did not need it.

- **Why**: when the configured split (70/30) did not fit, only one GPU was
  tried. GPU1 was taken for having more room, but its link is PCIe x4, and the
  experts in RAM are copied over it for every prompt, however short (about 1 s).
  And it moved back only after 60 s without requests: they were 0.4 s apart.
- **Measured** (430-440-token prompt, writing): 18 layers in RAM on GPU1 1.08 s, 59
  tok/s; 21 on GPU0 0.41 s, 69; both cards 50/50 0.11 s, 131; 70/30 0.10 s,
  135. `GGML_OP_OFFLOAD_MIN_BATCH` (experts computed on the CPU instead of
  copied): 0.74 s, but slower from about 1,000 tokens; not used.
- **Layouts** (`layout.layouts`, `cheapest`): every split of two GPUs in steps
  of 5%, and each GPU alone, with 0, 3, 6... layers of experts in RAM, ordered by
  what they cost a request: the copy over the link of the GPU that holds each
  layer, and slower writing. The first that fits is taken; between equals the
  split nearest the configured one. `gpu.py` reads the link's speed.
- **Estimate** (`estimate_split`): layer by layer from the file. With experts
  in RAM the larger batches also grow the draft model's buffers (0.6 to 1.7 GB
  over both cards): missed at first, and a layout did not fit.
- **Moving back** (`_restore_full`): models unused for `offload_protect` count
  as room; a model in steady use reloads between two requests if at least a
  third of its layers come back. New requests wait up to 20 s for the running
  ones, else it is tried again after `offload_protect`.
- **On the box** (private manager, real engines, the free memory of that day):
  14:01 both cards 50/50, nothing in RAM, 0.12 s and 121 tok/s; 16:26 40/60 with
  9 layers, 0.27 s and 79 tok/s; 17:39 as before, memory was really short. Under
  two clients without pauses it moved back in 4.6 s; the longest request took
  4.2 s. 393 tests pass. **To do**: deploy (restart the service).

## 9. Testing

### 9.1 sallm prompt-cache changes (done and measured 2026-12-12)

**Result** — `bench/cache_bench.py`, 20 turns, `gemma4:e4b-it-qat`, default
Ollama, goal and memory changing every turn, a controller call before each
answer (raw data in `bench/results/`):

| Run | Prompt tokens reused | Total prompt time | Prompt time, turn 20 |
|---|---|---|---|
| Old sallm layout | 0% | 6.1 s | 443 ms |
| New layout, controller on the same model | 54% | 3.0 s | 158 ms |
| New layout, controller on `qwen3.5:0.8b` (`helper_model`) | **90%** | **1.1 s** | **60 ms** |

**On tuned Ollama** (flash attention, KV q8_0, 2 slots, keep-alive 30 min):

| Run | Model | Reused | Total prompt time | Prompt time, turn 20 |
|---|---|---|---|---|
| Old layout | e4b | 0% | 6.2 s | 459 ms |
| New layout, controller on same model | e4b | 87% | 1.2 s | 57 ms |
| New layout + helper model | e4b | 90% | 1.0 s | 57 ms |
| Old layout | gemma4:26b | 0% | 11.7 s | 782 ms |
| New layout, controller on same model | gemma4:26b | 83% | 3.4 s | 154 ms |

Tuning alone does nothing for the old layout. With the new layout, the second
slot does what `helper_model` did on default Ollama: the controller no longer
takes the chat's slot. Flash attention made no visible difference to prompt
time at these sizes (under 6k tokens).

With the old layout every prompt was recomputed in full, and prompt time grew
with the conversation. With the new layout plus a helper model it stays flat.
Without the helper model, the controller call takes Ollama's single slot,
and the chat comes back only as far as the last context checkpoint (~1,000
tokens recomputed per turn). sallm unit tests: 175 pass; e2e tests against
live Ollama: 9 pass.

Still to do: set `helper_model` in pawn's `large.yaml`, and repeat the
benchmark on `gemma4:26b` (pawn's default), where prompts are slower and the
gain is larger in seconds.

Changes in `~/projects/sallm-agent` (uncommitted):

- The system prompt no longer contains the goal or the vision instructions.
- Order is now: system → history → one turn-context message (retrieved
  memory + `[Turn notes]` with the goal) → current question → tool steps.
- History is dropped from the front in blocks (`history_step_tokens`,
  default ¼ of the history budget) instead of one message per turn.
- New `helper_model` profile option for controller and HyDE calls.

**Before/after measurement against Ollama**

1. Note the current time. Run a scripted pawn conversation of ~15 turns with
   memory retrieval on and a long-ish history (so the history budget
   overflows at least once). Same script before and after.
   "Before" = stash the sallm changes or use the released 0.2.3.
2. Extract from the Ollama log, per `new prompt` line, `task.n_tokens` and the
   first `cached n_tokens` that follows:

   ```bash
   journalctl -u ollama --since "<start time>" --no-pager \
     | grep -E 'new prompt|cached n_tokens|prompt eval time'
   ```

3. Compare per turn: the share of prompt tokens reused, and prefill time
   (`prompt eval time`).
4. Expected: before, long prompts reuse only ~1–2k tokens (the system
   prompt); after, almost everything up to the new question, except on
   turns where the history drops a block.
5. Then run again with `helper_model: gemma4:e4b-it-qat` in `large.yaml`
   and check that the controller calls no longer reset the chat's reuse.
6. Run the sallm e2e tests against a live model
   (`tests/test_e2e_*.py`, they skip without one).

**Follow-ups found in sallm**
- Memory extraction and image captioning still use the main model.
- The offline optimizer (`optimization/program.py`) still trains with memory
  right after the system prompt; align it with the runtime layout before
  compiling new profiles.
- `estimate_tokens` (4 characters/token) undercounts Italian and code;
  use the server's tokenizer endpoint once sallama reports it.

### 9.2 Server tests

- **Unit**: memory estimator against measured VRAM per model; scheduler rules
  as pure functions; registry parsing of real Ollama manifests.
- **Replay**: the 2 days of Ollama logs as a request trace through the
  simulator, then through the real server at accelerated speed.
- **Compatibility**: the same requests sent to Ollama and to sallama,
  compared for format (streaming chunks, `done` fields, embeddings shape,
  tool calls).
- **Soak**: 24 h of pawn traffic; watch VRAM, RAM, open processes and
  descriptors for leaks.
- **Failure**: kill an engine mid-stream; fill VRAM from outside (another
  process); pull interrupted half-way.

## 10. Risks and open questions

- Do all Ollama-pulled models run on upstream llama.cpp with identical
  templates? (M1 answers it.)
- Slot save/restore with sliding-window and hybrid models: does it keep the
  checkpoints, and how large are the files?
- Cold start of NeMo models (parakeet, diarization) on GPU: seconds or tens of
  seconds? Decides whether they must be pinned. **Answered (M4):** parakeet
  10–12 s, diarization 5.6 s, titanet 4.7 s, whisper 4.4 s. Not pinned by
  default (10-minute keep_alive, as parakeet had); pin parakeet if live
  transcription waits on it.
- GPU1 on Gen4 x4: loading weights to it is slower (~8 GB/s). Fine for small
  models; measure for large ones.
- Who else uses Ollama on this box (Open WebUI, scripts, the `/api/show`
  poller)? All must keep working during the migration; run both servers side
  by side on different ports until M2.
