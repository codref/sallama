#!/usr/bin/env bash
# After the cut-over: is sallm-server answering on 11434 and serving models?
set -u
URL=${1:-http://127.0.0.1:11434}
ok=0; bad=0
pass() { echo "  ok    $1"; ok=$((ok+1)); }
fail() { echo "  FAIL  $1"; bad=$((bad+1)); }

echo "sallm-server check against $URL"
root=$(curl -s --max-time 5 "$URL/") || root=""
[[ "$root" == *"sallm-server"* ]] && pass "port answers as sallm-server" || fail "port answers as: ${root:-nothing} (Ollama still running?)"

if systemctl is-active --quiet sallm-server; then pass "system service active"
elif systemctl --user is-active --quiet sallm-server; then pass "user service active"
else fail "sallm-server service not active (system or user)"; fi
systemctl is-active --quiet ollama && fail "ollama service still active" || pass "ollama service stopped"

sock=/run/sallm-server/admin.sock
[[ -d /run/sallm-server ]] || sock=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/sallm-server.sock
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

echo "$ok ok, $bad failed"
[[ $bad -eq 0 ]]
