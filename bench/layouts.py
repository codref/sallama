"""Measure memory layouts of one model (PLAN.md M7, phase 0).

    python bench/layouts.py MODEL --device 1 --name NAME [--ctx 32768]
        [--prompt 8000] [--save FILE_DIR | --restore FILE_DIR] [-- engine flags]

Starts sallama's pinned llama-server by itself (not the running sallama),
reads a prompt nothing has cached, writes 150 tokens, and appends one JSON
line to bench/results/m7_layouts.jsonl: GPU and RAM use, prompt and writing
speed. --save keeps the slot's cache in a folder; --restore loads it into this
engine and reports how much of the same prompt was reused.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sallama.config import load_settings  # noqa: E402
from sallama.engine import free_port  # noqa: E402
from sallama.store import Store  # noqa: E402


def post(url: str, body: dict, timeout: float = 280) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as exc:
        return {"error": exc.read().decode(errors="replace")[:300]}


def filler(tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    words = "river stone copper lantern orchard winter signal harbor meadow engine paper violet".split()
    # About 16 tokens a line for these tokenizers.
    return " ".join(f"Note {i}: the {rng.choice(words)} {rng.choice(words)} has value {rng.randint(100, 999)}."
                    for i in range(tokens // 16))


def gpu_mib(pid: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(pid))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="1")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--prompt", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0, help="same seed, same prompt (for --restore)")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--restore", type=Path)
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a, flags = ap.parse_args(argv[:cut]), argv[cut + 1:]

    s = load_settings()
    store = Store(s.models_dir)
    m = store.get(a.model)
    port = free_port()
    cmd = [s.engine.llama_server, "--model", str(store.weights_path(m)), "--host", "127.0.0.1", "--port", str(port),
           "--no-webui", "--ctx-size", str(a.ctx), "--parallel", "2", "--kv-unified", "--jinja", "--cache-ram", "0",
           *s.completion_defaults.extra_args]
    if a.draft:
        cmd += ["--model-draft", str(store.draft_path(m)), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    slots = a.save or a.restore
    if slots:
        slots.mkdir(parents=True, exist_ok=True)
        cmd += ["--slot-save-path", str(slots)]
    env = {**os.environ, **s.engine.env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": a.device}
    out = {"name": a.name, "model": a.model, "ctx": a.ctx, "flags": flags, "draft": a.draft}
    log = open(f"/tmp/sallama-layouts-{port}.log", "w+")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd + flags, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        while True:
            if proc.poll() is not None or time.monotonic() - t0 > 180:
                log.seek(0)
                out["error"] = " | ".join(l.strip() for l in log.read().splitlines()[-4:])[:500]
                return
            try:
                if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
                    break
            except OSError:
                time.sleep(0.25)
        out["load_s"] = round(time.monotonic() - t0, 1)
        out["gpu_mib"] = gpu_mib(proc.pid)
        out["ram_mib"] = int(next(l for l in open(f"/proc/{proc.pid}/status") if l.startswith("VmRSS")).split()[1]) // 1024
        if a.restore:
            out["restore"] = {k: v for k, v in post(base + "/slots/0?action=restore", {"filename": "slot"}).items()
                              if k in ("n_restored", "error")}
        body = {"messages": [{"role": "user", "content": filler(a.prompt, a.seed or time.time_ns())
                              + "\n\nWrite a 300-word story using some of these words."}],
                "max_tokens": 150, "temperature": 0, "id_slot": 0, "chat_template_kwargs": {"enable_thinking": False}}
        r = post(base + "/v1/chat/completions", body)
        t = r.get("timings") or {}
        out |= {"prompt_n": t.get("prompt_n"), "cached": t.get("cache_n"), "prompt_tok_s": round(t.get("prompt_per_second", 0)),
                "gen_tok_s": round(t.get("predicted_per_second", 0), 1)}
        if "error" in r:
            out["error"] = str(r["error"])[:300]
        out["gpu_mib_after"] = gpu_mib(proc.pid)
        if a.save:
            out["saved"] = {k: v for k, v in post(base + "/slots/0?action=save", {"filename": "slot"}).items()
                            if k in ("n_saved", "n_written", "error")}
    finally:
        proc.terminate()
        proc.wait(20)
        log.close()
        results = ROOT / "bench" / "results" / "m7_layouts.jsonl"
        with open(results, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
