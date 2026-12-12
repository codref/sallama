"""M2 exit check: unload a model mid-conversation, reload, measure reuse of the next turn.

Against the running server (port 11434, admin socket /run/sallm-server/admin.sock):
    uv run python bench/reload_check.py [model]     # default gemma4:26b
"""
import json, sys, time
import httpx

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma4:26b"
api = httpx.Client(base_url="http://127.0.0.1:11434", timeout=600)
admin = httpx.Client(transport=httpx.HTTPTransport(uds="/run/sallm-server/admin.sock"), base_url="http://x", timeout=600)

facts = " ".join(f"Note {i}: shipment {i} left warehouse {chr(65 + i % 7)} on day {i % 28 + 1} carrying "
                 f"{(i * 37) % 900 + 100} units of part P{(i * 13) % 97}." for i in range(400))
msgs = [{"role": "system", "content": "You are a logistics assistant. Answer in one short sentence."},
        {"role": "user", "content": facts + "\n\nWhich warehouse shipped note 5?"}]


def turn(q, label):
    if q:
        msgs.append({"role": "user", "content": q})
    t = time.monotonic()
    r = api.post("/v1/chat/completions", json={
        "model": MODEL, "messages": msgs, "max_tokens": 40, "temperature": 0,
        "reasoning": {"enabled": False}}, headers={"X-Sallm-Client": "m2-reload-check"})
    r.raise_for_status()
    body = r.json()
    msgs.append({"role": "assistant", "content": body["choices"][0]["message"]["content"]})
    tm, usage = body.get("timings", {}), body.get("usage", {})
    prompt, cached = usage.get("prompt_tokens", 0), tm.get("cache_n", 0)
    row = dict(turn=label, prompt=prompt, cached=cached, reuse=f"{100 * cached / prompt:.1f}%" if prompt else "-",
               prompt_ms=round(tm.get("prompt_ms", 0)), wall_s=round(time.monotonic() - t, 2))
    print(json.dumps(row), flush=True)
    return row


turn(None, "1 (cold)")
turn("And note 12?", "2")
turn("How many units did note 40 carry?", "3")
t = time.monotonic()
r = admin.post("/admin/unload", json={"model": MODEL}).json()
print("unload", r, f"{time.monotonic() - t:.2f}s", flush=True)
st = admin.get("/admin/state").json()
print("warm", json.dumps([{k: w[k] for k in ("name", "parked", "residency")} for w in st["warm"]]), flush=True)
after = turn("Which part did note 77 carry?", "4 (after unload+reload)")
st = admin.get("/admin/state").json()
print("loaded", [(m["name"], m.get("restored_tokens")) for m in st["loaded"]], flush=True)
turn("And note 78?", "5")
print("RESULT reuse after reload:", after["reuse"], "(exit target >= 80%)")
