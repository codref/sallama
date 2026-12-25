"""How a model's writing speed scales with busy slots, what n-gram speculation
gives it, and whether a parked cache survives a change in the number of slots
(M8 phase 3, PLAN.md §8).

Starts its own llama-server on one GPU (stopped at the end) and leaves the
sallama service alone; refuses if the GPU lacks the room asked for.

    python bench/slots.py --model WEIGHTS.gguf --device 1 --need-gb 11 -- --cache-type-k q8_0 ...
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ENGINE = Path.home() / ".local/share/sallm-server/engine/current/llama-server"
FREE = "Write a detailed, original essay about {}. Do not repeat yourself."
TOPICS = ("tides", "bridges", "glass", "bread", "maps", "clocks", "rivers", "salt")
CODE = "\n".join(
    f"def step_{i}(state, value):\n    \"\"\"Apply step {i} to the state.\"\"\"\n    state['total'] += value * {i}\n"
    f"    state['steps'].append('step_{i}')\n    return state\n" for i in range(12))
EDIT = "Rename the argument `value` to `amount` in all of this code. Answer with the whole code only.\n\n" + CODE


class Engine:
    def __init__(self, args, parallel: int, extra: list[str], folder: str):
        self.url = f"http://127.0.0.1:{args.port}"
        cmd = [str(ENGINE), "--model", args.model, "--host", "127.0.0.1", "--port", str(args.port), "--no-webui",
               "--ctx-size", "32768", "--parallel", str(parallel), "--device",
               "none" if args.device == "cpu" else "CUDA0", "--kv-unified", "--jinja",
               "--slot-save-path", folder, "--cache-ram", "0", *args.engine_args, *extra]
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "" if args.device == "cpu" else args.device}
        self.log = open(Path(folder) / "engine.log", "a")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=self.log)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited: {Path(self.log.name).read_text()[-1500:]}")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1).read()
                return
            except OSError:
                time.sleep(0.1)
        raise SystemExit("llama-server did not start")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(20)

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=120))

    def chat(self, text: str, tokens: int, slot: int = -1) -> dict:
        return self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0,
            "id_slot": slot, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})["timings"]


def together(engine: Engine, prompts: list[str], tokens: int) -> tuple[float, float]:
    """(tok/s of each, tokens per second in all while they write)."""
    out: list[dict] = []
    threads = [threading.Thread(target=lambda p=p, i=i: out.append(engine.chat(p, tokens, i)))
               for i, p in enumerate(prompts)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if len(out) != len(prompts):
        raise SystemExit("a request failed")
    each = sum(t["predicted_per_second"] for t in out) / len(out)
    return each, sum(t["predicted_n"] for t in out) / max(t["predicted_ms"] for t in out) * 1000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="1", help="GPU, as nvidia-smi numbers them, or cpu (then only reuse and "
                   "acceptance mean something)")
    p.add_argument("--busy", type=int, default=4, help="most slots to try at once")
    p.add_argument("--need-gb", type=float, default=12, help="refuse with less than this free")
    p.add_argument("--port", type=int, default=11598)
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("engine_args", nargs="*")
    args = p.parse_args()
    if args.device != "cpu":
        free = int(subprocess.check_output(["nvidia-smi", "-i", args.device, "--query-gpu=memory.free",
                                            "--format=csv,noheader,nounits"], text=True)) / 1024
        if free < args.need_gb:
            raise SystemExit(f"GPU {args.device} has {free:.1f} GB free, less than {args.need_gb}")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        with Engine(args, 4, [], folder) as e:
            e.chat("Hello", 8)
            for n in range(1, args.busy + 1):
                each, total = together(e, [FREE.format(t) for t in TOPICS[:n]], args.tokens)
                print(f"{n} busy: {each:6.1f} tok/s each, {total:6.1f} in all", flush=True)
            plain = [e.chat(FREE.format(TOPICS[5]), args.tokens), e.chat(EDIT, 2 * args.tokens)]
        with Engine(args, 2, ["--spec-type", "ngram-mod"], folder) as e:
            e.chat("Hello", 8)
            fast = [e.chat(FREE.format(TOPICS[5]), args.tokens), e.chat(EDIT, 2 * args.tokens)]
            for name, a, b in zip(("new text", "rewriting code"), plain, fast):
                print(f"{name}: {a['predicted_per_second']:.1f} tok/s, with ngram-mod {b['predicted_per_second']:.1f} "
                      f"(drafted {b.get('draft_n', 0)}, accepted {b.get('draft_n_accepted', 0)})", flush=True)
            e.chat(EDIT, 8, 1)
            saved = e.post("/slots/1?action=save", {"filename": "a.bin"})
        with Engine(args, 3, ["--spec-type", "ngram-mod"], folder) as e:
            back = e.post("/slots/2?action=restore", {"filename": "a.bin"})
            t = e.chat(EDIT, 8, 2)
            print(f"saved with 2 slots: {saved.get('n_saved')} tokens; with 3: {back.get('n_restored')} restored, "
                  f"{t.get('cache_n')} reused, {t.get('prompt_n')} read")


if __name__ == "__main__":
    main()
