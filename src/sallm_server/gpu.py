"""GPU memory per process, from nvidia-smi."""

from __future__ import annotations

import shutil
import subprocess


def vram_by_pid() -> dict[int, int]:
    """Bytes of GPU memory used per process id, summed over GPUs."""
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return {}
    usage: dict[int, int] = {}
    for line in out.splitlines():
        try:
            pid, mib = (int(x.strip()) for x in line.split(","))
        except ValueError:
            continue
        usage[pid] = usage.get(pid, 0) + mib * 1024 * 1024
    return usage
