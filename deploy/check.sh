#!/usr/bin/env bash
# After the cut-over: is sallama answering on 11434 and serving models?
set -u
URL=${1:-http://127.0.0.1:11434}
ok=0; bad=0
pass() { echo "  ok    $1"; ok=$((ok+1)); }
fail() { echo "  FAIL  $1"; bad=$((bad+1)); }

echo "sallama check against $URL"
root=$(curl -s --max-time 5 "$URL/") || root=""
[[ "$root" == *"sallama"* ]] && pass "port answers as sallama" || fail "port answers as: ${root:-nothing} (Ollama still running?)"

if systemctl is-active --quiet sallama; then pass "system service active"
elif systemctl --user is-active --quiet sallama; then pass "user service active"
else fail "sallama service not active (system or user)"; fi
systemctl is-active --quiet ollama && fail "ollama service still active" || pass "ollama service stopped"

sock=/run/sallama/admin.sock
[[ -d /run/sallama ]] || sock=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/sallama.sock
[[ -S "$sock" ]] && pass "admin socket $sock" || fail "no admin socket at $sock"

n=$(curl -s --max-time 5 "$URL/api/tags" | python3 -c "import json,sys; print(len(json.load(sys.stdin)['models']))" 2>/dev/null)
[[ "${n:-0}" -gt 0 ]] && pass "$n models listed" || fail "no models listed"

emb=$(curl -s --max-time 120 "$URL/api/embed" -d '{"model":"qwen3-embedding:0.6b","input":"hello world"}' \
  | python3 -c "import json,sys; e=json.load(sys.stdin)['embeddings'][0]; print(len(e), round(e[0],6))" 2>/dev/null)
[[ "$emb" == "1024 -0.015658" ]] && pass "embedding matches Ollama's" || fail "embedding: ${emb:-no reply}"

chat=$(curl -s --max-time 180 "$URL/api/chat" -d '{"model":"gemma4:e4b-it-qat","stream":false,"think":false,"messages":[{"role":"user","content":"Reply with exactly one word: pong"}]}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['message']['content'].strip().lower())" 2>/dev/null)
[[ "$chat" == pong* ]] && pass "chat answers" || fail "chat: ${chat:-no reply}"

v1=$(curl -s --max-time 60 "$URL/v1/chat/completions" -d '{"model":"gemma4:e4b-it-qat","messages":[{"role":"user","content":"Say ok"}],"reasoning":{"effort":"none","enabled":false}}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'].strip())" 2>/dev/null)
[[ -n "$v1" ]] && pass "OpenAI API answers" || fail "OpenAI API: no reply"

# Speech (M4): Kokoro says a sentence, parakeet hears it back.
tmp=$(mktemp -d)
code=$(curl -s --max-time 180 -o "$tmp/s.wav" -w "%{http_code}" "$URL/v1/audio/speech" -H 'content-type: application/json' \
  -d '{"model":"tts-1","input":"The quick brown fox jumps over the lazy dog.","voice":"af_heart","response_format":"wav"}')
[[ "$code" == 200 ]] && pass "speech (tts) answers" || fail "speech: HTTP $code (sallama pull tts/kokoro?)"
heard=$(curl -s --max-time 180 "$URL/v1/audio/transcriptions" -F file=@"$tmp/s.wav" -F model=whisper-1 -F response_format=text 2>/dev/null)
[[ "${heard,,}" == *"lazy dog"* ]] && pass "transcription hears it back" || fail "transcription: ${heard:-no reply} (sallama pull stt/parakeet-tdt-0.6b-v3?)"
dev=$(curl -s --max-time 180 -D - -o /dev/null "$URL/v1/audio/transcriptions" -F file=@"$tmp/s.wav" -F model=whisper-1 \
  -H 'X-Sallama-Device: cpu' | tr -d '\r' | sed -n 's/^x-sallama-device: //Ip')
[[ "$dev" == "cpu" ]] && pass "X-Sallama-Device: cpu runs on the CPU" || fail "forced CPU ran on: ${dev:-no reply}"
rm -rf "$tmp"

metrics=$(curl -s --max-time 10 "$URL/metrics")
m=$(grep -c '^sallama_' <<<"$metrics")
[[ "${m:-0}" -gt 0 ]] && pass "/metrics: $m samples" || fail "/metrics: nothing"

# M6: congestion is exported, and a model on the CPU holds no GPU memory
# (no CUDA context: CUDA_VISIBLE_DEVICES="" and --device none).
grep -q '^# TYPE sallama_congestion_total' <<<"$metrics" && pass "congestion metrics exported" \
  || fail "no sallama_congestion_total (M6 not deployed?)"
cpu_vram=$(python3 -c '
import re, sys
text = sys.stdin.read()
cpu = set(re.findall(r"^sallama_model_loaded\{model=\"([^\"]+)\",kind=\"[^\"]*\",device=\"cpu\"\}", text, re.M))
held = {m for m, b in re.findall(r"^sallama_model_vram_bytes\{model=\"([^\"]+)\",gpu=\"\d+\"\} (\d+)", text, re.M)
        if m in cpu and int(b) > 0}
print(len(cpu), " ".join(sorted(held)))' <<<"$metrics" 2>/dev/null)
read -r ncpu held <<<"${cpu_vram:-0}"
if [[ -n "${held:-}" ]]; then fail "on the CPU but holding GPU memory: $held"
elif [[ "${ncpu:-0}" -gt 0 ]]; then pass "$ncpu model(s) on the CPU hold no GPU memory"
else pass "no model on the CPU right now (nothing to check)"; fi

echo "$ok ok, $bad failed"
[[ $bad -eq 0 ]]
