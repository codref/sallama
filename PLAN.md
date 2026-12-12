# sallm-server — plan

A replacement for Ollama on this server: one process that owns both GPUs and
serves LLMs, embeddings, speech-to-text and text-to-speech, loading and
unloading models based on what is waiting in the queues.

Status: plan only, nothing built. Written 2026-12-12.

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
┌─────────────────────── sallm-server (Python, asyncio) ───────────────────────┐
│ API layer ── request → (model, session, priority, est. tokens)               │
│ Registry  ── manifests, blobs, metadata cache (/api/show answered here)      │
│ Queues    ── one per model; priority classes; session affinity               │
│ Scheduler ── watches queues + GPU/RAM state → load / unload / move / park    │
│ Placement ── memory estimator per (model, ctx, slots, KV type)               │
│ Puller    ── Ollama registry, hf.co, speech manifests                        │
│ Metrics   ── Prometheus: queue wait, load time, cache reuse, VRAM, tokens/s  │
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
calls sallm-server rather than loading models itself, and that removes its own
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
   is to be needed again soon (request rate) ÷ memory freed. Evict the lowest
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
  session goes to the same slot.
- **Park KV caches in RAM**: when a slot is needed for another session, or
  the model is unloaded, save the slot's cache to RAM / tmpfs
  (`llama-server --slot-save-path`, `POST /slots/{id}?action=save|restore`)
  and restore it when the session returns. 128 GB RAM makes this cheap.
  *To verify*: save/restore with sliding-window models (gemma4) and their
  checkpoints.
  Note: Ollama 0.40 already keeps a RAM prompt cache (8 GB, idle slots saved
  on a new task). It only helps when prompts share their start, which is why
  the sallm layout fix mattered more than the cache itself. What sallm-server
  adds is a larger cache, keyed by session, that survives model unloads.
- **Report reuse**: every response carries
  `usage.prompt_tokens_details.cached_tokens` and the model's real context window
  (`/api/show` → `context_length`, and an `X-Context-Window` header).
- **Reject or warn** when a prompt is larger than the window, instead of
  silently truncating.

## 6. Models and downloads

- **`sallm-server pull gemma4:26b`** speaks the Ollama registry protocol (an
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

## 7. Milestones

Each milestone ends with something measurable against the baseline from M0.

**M0 — Baseline (no new code)** — done 2026-12-12, except the numbers below
- [x] Verify the sallm prompt-cache changes: measured, see §8.1.
- [x] Tune Ollama with `deploy/ollama-m0-tuning.conf` (flash attention, KV
  `q8_0`, 2 slots, 30 min keep-alive). Installed and benchmarked; results in
  §8.1.
  - [x] **Context length: reinstalled with 32k** (active 2026-12-12 14:52).
    Verified: gemma4:26b + qwen3-embedding stay 100% on GPU together;
    loading gemma4:e4b still evicts both (Ollama's estimate, not real use).
    The first install used 52k
    (to match `large.yaml`). With 2 slots, Ollama's memory estimate doubles:
    gemma4:26b and gemma4:e4b evicted each other at both 52k and 32k, and
    the embedding model ran 41% on CPU. At 32k, gemma4:26b + qwen3.5:0.8b +
    qwen3-embedding all stay 100% on GPU. The real memory use was far
    lower than Ollama's estimate (e4b: 3.6 GB actual, yet it still evicted
    26b), which is a point for sallm-server's own placement.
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
- Lesson for sallm-server: context size and slot count must be per model
  (embeddings need ~8k and 1 slot; chat needs 32–64k and 2+ slots). Ollama
  only has one global setting.
- [x] `/api/show` calls: not a problem. ~1,000 come from litellm (two
  model-info lookups before each `ollama_chat` call); ~1,800 from a UI that
  listed all 50 models 19 times on 2026-12-10 between 17:00 and 18:00. Each takes
  1–10 ms and never touches the GPU. sallm-server answers them from its
  registry anyway.
- [~] Speech on GPU: **dropped from M0.** It already used CUDA and hit an OOM
  next to Ollama; moving it back now would bring the crashes back. This is
  M4's job (one owner for GPU memory).
- [ ] Record numbers: time to first token, prefill time, cache reuse %, model
  loads/day, peak VRAM. These are the targets to beat.

**Decided 2026-12-12: no side-by-side phase.** Build until sallm-server works
well, then stop Ollama and run it on port 11434; comparison tests come after.
Until the cut-over, test only what does not compete with Ollama for GPU
memory. pawn's chats run on OpenRouter for now, but its memory search still
calls Ollama for embeddings, so the cut-over needs at least chat-free
embeddings working (done, below).

**M1 progress (2026-12-12): embeddings work end to end.**
- Package `src/sallm_server/`: Ollama-layout store, GGUF metadata reader,
  `pull` from registry.ollama.ai (resumable, digest-checked), one
  `llama-server` process per model, load on demand, `keep_alive` unload,
  `/api/{version,tags,show,ps,embed,embeddings,pull,delete}` and
  `/v1/{models,embeddings}`. Chat endpoints answer 501. CLI: `serve`, `pull`,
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

**M1 — Proxy with one engine**
- Install `llama-server` (CUDA build for sm_120; no CUDA toolkit is installed
  yet, so use a prebuilt release or a container).
- Registry that reads the Ollama store; Ollama + OpenAI chat and embed APIs;
  streaming pass-through; static config (which model on which GPU).
- Test every model from §1 on upstream llama.cpp; list those that fail.
- Exit: pawn runs against sallm-server for a full day with nothing else
  changed.

**M2 — Scheduler**
- Queues, priorities, pins, eviction, placement, memory estimator; simulator
  and replay of the Ollama logs.
- Exit: in the replay, fewer loads than Ollama's 85 / 2 days, and no requests
  failing for lack of memory.

**M3 — Context and KV**
- Several slots, session affinity, checkpoint cap, KV parking in RAM,
  reporting of `cached_tokens` and window size. sallm reads the window size
  from the server.
- Exit: on a 30-turn pawn conversation, ≥ 90% of prompt tokens reused per
  turn and flat time to first token as the conversation grows.

**M4 — Speech**
- STT and TTS workers, OpenAI audio endpoints, parakeet switched to them.
- Exit: one scheduler sees all GPU memory; parakeet no longer loads models
  itself.

**M5 — Pull and polish**
- `pull` from Ollama registry and hf.co, speech manifests, CLI
  (`pull`, `list`, `ps`, `rm`, `show`), systemd unit, Prometheus dashboard.

**Later, only if the numbers ask for it**: vLLM engine for safetensors models
with high concurrency; MoE expert offload with ik_llama.cpp for
`qwen4:35b-a3b`.

## 8. Testing

### 8.1 sallm prompt-cache changes (done and measured 2026-12-12)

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
  use the server's tokenizer endpoint once sallm-server reports it.

### 8.2 Server tests

- **Unit**: memory estimator against measured VRAM per model; scheduler rules
  as pure functions; registry parsing of real Ollama manifests.
- **Replay**: the 2 days of Ollama logs as a request trace through the
  simulator, then through the real server at accelerated speed.
- **Compatibility**: the same requests sent to Ollama and to sallm-server,
  compared for format (streaming chunks, `done` fields, embeddings shape,
  tool calls).
- **Soak**: 24 h of pawn traffic; watch VRAM, RAM, open processes and
  descriptors for leaks.
- **Failure**: kill an engine mid-stream; fill VRAM from outside (another
  process); pull interrupted half-way.

## 9. Risks and open questions

- Do all Ollama-pulled models run on upstream llama.cpp with identical
  templates? (M1 answers it.)
- Slot save/restore with sliding-window and hybrid models: does it keep the
  checkpoints, and how large are the files?
- Cold start of NeMo models (parakeet, diarization) on GPU: seconds or tens of
  seconds? Decides whether they must be pinned.
- GPU1 on Gen4 x4: loading weights to it is slower (~8 GB/s). Fine for small
  models; measure for large ones.
- Who else uses Ollama on this box (Open WebUI, scripts, the `/api/show`
  poller)? All must keep working during the migration; run both servers side
  by side on different ports until M2.
