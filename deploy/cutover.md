# Cut-over: Ollama off, sallama on 127.0.0.1:11434

Clients (pawn, litellm, scripts) keep their URL. Only the first command
needs sudo. Every client in the last two weeks connected from 127.0.0.1, so
sallama listens there only, like Ollama did.

## Switch

Optional first: bring over the models you have in Ollama that were not
pulled again (no download, no extra disk):

```bash
sudo ~/projects/sallama/.venv/bin/sallama import-ollama
```

```bash
sudo systemctl disable --now ollama
```

```bash
mkdir -p ~/.config/systemd/user && cp ~/projects/sallama/deploy/sallama.service ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user enable --now sallama && loginctl enable-linger "$USER"
```

`enable-linger` starts your user services at boot without a login, as
Ollama's system service did.

## System service (instead of the user service)

Starts at boot without a login and is managed with `sudo systemctl`. It
still runs as `operatore`, so models, config, logs and parked caches are the
same. Stop the user service first (both want port 11434):

```bash
systemctl --user disable --now sallama
```

```bash
sudo cp ~/projects/sallama/deploy/sallama-system.service /etc/systemd/system/sallama.service && sudo systemctl daemon-reload && sudo systemctl enable --now sallama
```

Logs: `journalctl -u sallama -f`. Restart after code changes:
`sudo systemctl restart sallama`.

## Check

```bash
~/projects/sallama/deploy/check.sh
```

Then watch it: `sallama top` (needs `uv sync --extra ui` once).
Logs: `journalctl --user -u sallama -f`, or the Logs tab.

## Roll back

```bash
systemctl --user disable --now sallama   # or: sudo systemctl disable --now sallama
```

```bash
sudo systemctl enable --now ollama
```

sallama runs its own pinned copy of Ollama's llama-server
(`sallama engine list`), so Ollama can be upgraded or removed; keep it
installed only if you want this rollback.

## Renaming from sallm-server (2026-12-13)

The running system service still uses the old unit name, paths and the
`sallm-server` alias. To move to the new names:

```bash
cd ~/projects/sallm-server && uv sync --extra ui
sudo systemctl disable --now sallm-server && sudo rm /etc/systemd/system/sallm-server.service
sudo cp deploy/sallama-system.service /etc/systemd/system/sallama.service && sudo systemctl daemon-reload && sudo systemctl enable --now sallama
mv ~/.config/sallm-server ~/.config/sallama && mv ~/.local/share/sallm-server ~/.local/share/sallama   # do this before the start above
```

Then point Prometheus/Grafana at the new job and `sallama_*` metrics
(`docker compose -f deploy/monitoring/docker-compose.yml up -d`), and switch
clients from `X-Sallm-*` to `X-Sallama-*` headers (the old ones still work).
Renaming the project folder is optional; update `ExecStart` if you do.
