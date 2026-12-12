# Cut-over: Ollama off, sallm-server on 127.0.0.1:11434

Clients (pawn, litellm, scripts) keep their URL. Only the first command
needs sudo. Every client in the last two weeks connected from 127.0.0.1, so
sallm-server listens there only, like Ollama did.

## Switch

Optional first: bring over the models you have in Ollama that were not
pulled again (no download, no extra disk):

```bash
sudo ~/projects/sallm-server/.venv/bin/sallm-server import-ollama
```

```bash
sudo systemctl disable --now ollama
```

```bash
mkdir -p ~/.config/systemd/user && cp ~/projects/sallm-server/deploy/sallm-server.service ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user enable --now sallm-server && loginctl enable-linger "$USER"
```

`enable-linger` starts your user services at boot without a login, as
Ollama's system service did.

## System service (instead of the user service)

Starts at boot without a login and is managed with `sudo systemctl`. It
still runs as `operatore`, so models, config, logs and parked caches are the
same. Stop the user service first (both want port 11434):

```bash
systemctl --user disable --now sallm-server
```

```bash
sudo cp ~/projects/sallm-server/deploy/sallm-server-system.service /etc/systemd/system/sallm-server.service && sudo systemctl daemon-reload && sudo systemctl enable --now sallm-server
```

Logs: `journalctl -u sallm-server -f`. Restart after code changes:
`sudo systemctl restart sallm-server`.

## Check

```bash
~/projects/sallm-server/deploy/check.sh
```

Then watch it: `sallm-server top` (needs `uv sync --extra ui` once).
Logs: `journalctl --user -u sallm-server -f`, or the Logs tab.

## Roll back

```bash
systemctl --user disable --now sallm-server   # or: sudo systemctl disable --now sallm-server
```

```bash
sudo systemctl enable --now ollama
```

sallm-server runs its own pinned copy of Ollama's llama-server
(`sallm-server engine list`), so Ollama can be upgraded or removed; keep it
installed only if you want this rollback.
