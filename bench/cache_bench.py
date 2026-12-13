"""Measure how much of each prompt Ollama reuses across a multi-turn sallm chat.

Drives sallm's real prompt assembly (``compile_prompt_messages``) through a
scripted conversation where, like in pawn, the goal and the retrieved memory
change on every turn and a controller call runs before each answer. Sends the
prompts to Ollama's native API and reads, per request:

- ``prompt_eval_duration`` from the API (time spent on the prompt), and
- the reused tokens from the Ollama log (first ``cached n_tokens`` after the
  request's ``new prompt`` line). Needs read access to ``journalctl -u ollama``
  and works best while nothing else is using Ollama.

Which sallm is measured depends on PYTHONPATH:

    PYTHONPATH=/path/to/old/src python bench/cache_bench.py --label before
    python bench/cache_bench.py --label after      # installed sallm

Run it with the sallm-agent virtualenv's python.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from sallm.memory.types import VectorHit
from sallm.messages import assistant, user
from sallm.models import ModelProfile
from sallm.prompt import Prompt
from sallm.receipt import compile_prompt_messages

try:  # only in the cache-friendly sallm
    from sallm.receipt import TURN_QUESTION_KEY
except ImportError:
    TURN_QUESTION_KEY = None

OLLAMA = "http://localhost:11434"
SERVER = OLLAMA  # --url

SYSTEM_EXTRA = (
    "You are Bob, a home assistant for a small software consultancy. "
    "Answer in English, be concrete, and keep replies under 150 words."
)

TOOLS = "\n".join(
    f"- tool_{i:02d}: {verb} {obj}. Flags: --id ID, --limit N, --format text|json."
    for i, (verb, obj) in enumerate(
        (v, o)
        for v in ("search", "list", "summarise", "tag", "export", "compare")
        for o in ("sessions", "notes", "tasks", "emails", "calendar events", "invoices", "documents")
    )
)

QUESTIONS = [
    "What should I check first when a backup job fails at night?",
    "Suggest a naming scheme for our project repositories.",
    "How do I explain technical debt to a non-technical client?",
    "Draft three bullet points for a weekly status email.",
    "What are good questions for a first call with a new client?",
    "How should we version our internal Python packages?",
    "Give me a checklist before deploying on a Friday.",
    "How do we split work between two developers on a small API?",
    "What metrics should a small team track for support tickets?",
    "Write a short polite reminder for an unpaid invoice.",
    "How do I structure notes from a requirements workshop?",
    "What is a sensible on-call rotation for three people?",
    "Suggest a template for meeting minutes.",
    "How should we store API keys for local development?",
    "What goes into a good pull request description?",
    "How do we estimate a project with many unknowns?",
    "List risks of migrating a database during business hours.",
    "How should I prepare a demo for a client next week?",
    "What should a handover document for a finished project contain?",
    "Summarise what we discussed so far in five bullets.",
    "How do we onboard a junior developer in the first week?",
    "What should our incident post-mortem template contain?",
    "How do I say no to a feature request without losing the client?",
    "Which parts of our setup should we document first?",
    "How often should we test restoring from backups?",
    "Draft an agenda for a quarterly planning meeting.",
    "What is a fair way to price a small maintenance contract?",
    "How do we keep dependencies up to date without breaking things?",
    "Give me a checklist for closing a project with a client.",
    "Looking back at this conversation, what should I do tomorrow?",
]

MEMORIES = [
    "Client Rossi prefers calls on Tuesday mornings.",
    "The NAS backup runs at 02:00 and keeps 14 snapshots.",
    "Invoice 2026-041 for Verdi SRL is 30 days overdue.",
    "The staging server is staging.internal on port 8443.",
    "Team agreed to use semantic versioning for all packages.",
    "Last retro: too many context switches on Fridays.",
    "The support inbox gets about 40 tickets per week.",
    "Demo for Bianchi is planned for the 18th at 10:00.",
    "Database migration window is Sunday 06:00-08:00.",
    "API keys live in the team password manager, vault 'dev'.",
    "On-call phone is forwarded through the PBX group 'oncall'.",
    "Workshop notes are kept in SiYuan under /clients/<name>/.",
]

CONTROLLER_INSTRUCTION = (
    "You route a user message for an assistant. Reply with JSON only: "
    '{"goal":"...","action":"keep|push|pop|replace","skill":"...","retrieval_query":"..."}.\n'
    + "\n".join(f"- skill_{i}: handles {o}" for i, o in enumerate(MEMORIES))
)


SESSION: str | None = None  # --session: X-Session-Id for the main calls


def ollama_chat(model: str, messages: list[dict], *, num_predict: int, num_ctx: int,
                session: str | None = None) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Thinking would eat num_predict and leave empty answers, so the
        # history would not grow like a real chat.
        "think": False,
        "keep_alive": "30m",
        "options": {"num_predict": num_predict, "temperature": 0, "seed": 7, "num_ctx": num_ctx},
    }
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Session-Id"] = session
    req = urllib.request.Request(f"{SERVER}/api/chat", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)


def log_prompts(since: str) -> list[tuple[int, int]]:
    """(task.n_tokens, reused tokens) for each new prompt in the Ollama log."""
    out = subprocess.run(
        ["journalctl", "-u", "ollama", "--since", since, "--no-pager", "-o", "cat"],
        capture_output=True, text=True, check=False,
    ).stdout
    rows: list[list[int]] = []
    waiting = False
    for line in out.splitlines():
        m = re.search(r"new prompt, .*task\.n_tokens = (\d+)", line)
        if m:
            rows.append([int(m.group(1)), -1])
            waiting = True
            continue
        m = re.search(r"cached n_tokens = (\d+)", line)
        if m and waiting:
            rows[-1][1] = int(m.group(1))
            waiting = False
    return [(n, c) for n, c in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="gemma4:e4b-it-qat")
    ap.add_argument("--controller-model", default=None, help="default: --model")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--answer-tokens", type=int, default=300)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--url", default=OLLAMA, help="server to test (default: Ollama)")
    # pawn's large.yaml: prompt_budget 22528, recent history 11000.
    ap.add_argument("--prompt-budget", type=int, default=12000)
    ap.add_argument("--history-tokens", type=int, default=4000)
    ap.add_argument("--retrieval-tokens", type=int, default=1200)
    ap.add_argument("--session", default=None, help="send X-Session-Id on the main calls")
    args = ap.parse_args()
    global SERVER
    SERVER = args.url.rstrip("/")
    controller_model = args.controller_model or args.model

    profile = ModelProfile(
        model=args.model,
        prompt_budget=args.prompt_budget,
        recent_history_tokens=args.history_tokens,
        retrieval_tokens=args.retrieval_tokens,
    )
    since = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    time.sleep(1)

    history: list[dict] = []
    turns = []
    calls = []  # (kind, prompt_eval_count) in send order, to match log lines
    direct_reuse = []
    for i in range(args.turns):
        q = QUESTIONS[i % len(QUESTIONS)]
        msg = user(q)
        if TURN_QUESTION_KEY:
            msg[TURN_QUESTION_KEY] = True
        history.append(msg)

        ctrl = ollama_chat(
            controller_model,
            [{"role": "system", "content": CONTROLLER_INSTRUCTION}, {"role": "user", "content": q}],
            num_predict=60, num_ctx=args.num_ctx,
        )
        calls.append(("controller", ctrl["prompt_eval_count"]))

        goal = f"Help the user with: {q[:60]}"
        hits = [
            VectorHit(id=f"m{i}-{k}", text=MEMORIES[(i * 3 + k) % len(MEMORIES)], score=0.8 - k * 0.1)
            for k in range(3)
        ]
        messages, receipt = compile_prompt_messages(
            profile=profile,
            prompt=Prompt(tools_text=TOOLS, extra=SYSTEM_EXTRA, goal=goal),
            recent_messages=history,
            hits=hits,
        )
        t0 = time.time()
        res = ollama_chat(args.model, messages, num_predict=args.answer_tokens, num_ctx=args.num_ctx,
                          session=args.session)
        wall = time.time() - t0
        calls.append(("main", res["prompt_eval_count"]))
        direct_reuse.append(res.get("prompt_cache_count", -1))  # sallm-server only
        answer = res["message"]["content"]
        history[-1] = user(q)
        history.append(assistant(answer))
        turns.append({
            "turn": i + 1,
            "prompt_tokens": res["prompt_eval_count"],
            "prompt_ms": round(res["prompt_eval_duration"] / 1e6),
            "gen_tokens": res.get("eval_count", 0),
            "gen_ms": round(res.get("eval_duration", 0) / 1e6),
            "wall_s": round(wall, 2),
            "omitted_messages": receipt.omitted_messages,
        })
        print(f"turn {i+1:2d}: prompt {res['prompt_eval_count']:5d} tok, "
              f"{turns[-1]['prompt_ms']:5d} ms prompt, {wall:5.1f} s wall", flush=True)

    # sallm-server reports reuse in the reply; Ollama only in its log.
    # Match our calls to log lines by token count, in order.
    log = [] if all(r >= 0 for r in direct_reuse) else log_prompts(since)
    pos = 0
    main_reuse = []
    for kind, n in calls:
        while pos < len(log) and log[pos][0] != n:
            pos += 1
        reused = log[pos][1] if pos < len(log) else -1
        pos += 1
        if kind == "main":
            main_reuse.append(reused)
    if all(r >= 0 for r in direct_reuse):
        main_reuse = direct_reuse
    for t, reused in zip(turns, main_reuse):
        t["reused_tokens"] = reused
        t["reused_pct"] = round(100 * reused / t["prompt_tokens"], 1) if reused >= 0 else None

    total_prompt = sum(t["prompt_tokens"] for t in turns)
    total_reused = sum(max(0, t["reused_tokens"]) for t in turns)
    summary = {
        "label": args.label,
        "server": SERVER,
        "model": args.model,
        "controller_model": controller_model,
        "sallm": str(Path(sys.modules["sallm"].__file__).parent),
        "turns": args.turns,
        "total_prompt_tokens": total_prompt,
        "total_reused_tokens": total_reused,
        "reused_pct": round(100 * total_reused / total_prompt, 1) if total_prompt else 0,
        "total_prompt_ms": sum(t["prompt_ms"] for t in turns),
        "total_wall_s": round(sum(t["wall_s"] for t in turns), 1),
        "log_matched": sum(1 for r in main_reuse if r >= 0),
    }
    # The M3 exit test: every turn after the first reuses >= 90%, and the
    # prompt time does not grow with the conversation.
    later = [t for t in turns[1:] if t.get("reused_pct") is not None]
    if later:
        summary["min_reused_pct_after_turn_1"] = min(t["reused_pct"] for t in later)
        summary["turns_below_90pct"] = [t["turn"] for t in later if t["reused_pct"] < 90]
        early, late = turns[1:10], turns[-10:]
        summary["prompt_ms_turns_2_10"] = round(sum(t["prompt_ms"] for t in early) / len(early))
        summary["prompt_ms_last_10"] = round(sum(t["prompt_ms"] for t in late) / len(late))
        summary["prompt_tokens_last"] = turns[-1]["prompt_tokens"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.label}.json").write_text(json.dumps({"summary": summary, "turns": turns}, indent=2))
    print("\nturn  prompt  reused   %    prompt_ms")
    for t in turns:
        print(f"{t['turn']:4d} {t['prompt_tokens']:7d} {t['reused_tokens']:7d} {t['reused_pct']!s:>5} {t['prompt_ms']:8d}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
