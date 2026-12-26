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


_LANE = {1: 0.25e9, 2: 0.5e9, 3: 0.985e9, 4: 1.97e9, 5: 3.94e9, 6: 7.56e9}  # bytes/s, by PCIe generation


def link_speed(gen: int | None, width: int | None) -> float | None:
    """Bytes/s between RAM and a card. ``gen`` is the highest it can use here
    (an idle card reports a lower current one), ``width`` the lanes it has."""
    return _LANE[gen] * width if gen in _LANE and width else None


def gpu_status() -> list[dict]:
    """Per GPU: index, name, memory used/total (bytes), utilisation %, °C, link
    speed to RAM (bytes/s, None if unknown) and the process ids on it.

    ``total`` is what programs can use: used + free. The driver keeps some of
    the card for itself (370 MiB on both here), in neither; counted as free,
    it let models be placed where they did not fit (2026-12-25)."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        gpus = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,"
             "utilization.gpu,temperature.gpu,pcie.link.gen.max,pcie.link.width.current",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    out, by_uuid = [], {}
    for line in gpus.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) not in (8, 10):
            continue
        idx, uuid, name, used, free, total, util, temp = parts[:8]

        def num(x):
            try:
                return int(float(x))
            except ValueError:
                return None

        usable = num(used) + num(free) if None not in (num(used), num(free)) else num(total) or 0
        gpu = {
            "index": int(idx), "name": name.replace("NVIDIA GeForce ", ""),
            "used": (num(used) or 0) * 1024 * 1024, "total": usable * 1024 * 1024,
            "util": num(util), "temp": num(temp), "pids": {},
            "link": link_speed(*(num(x) for x in parts[8:])) if len(parts) == 10 else None,
        }
        out.append(gpu)
        by_uuid[uuid] = gpu
    for line in apps.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[0] in by_uuid:
            try:
                by_uuid[parts[0]]["pids"][int(parts[1])] = int(parts[2]) * 1024 * 1024
            except ValueError:
                pass
    return out


def ram_status() -> dict:
    """Host memory in bytes, from /proc/meminfo."""
    info = {}
    try:
        for line in open("/proc/meminfo"):
            key, rest = line.split(":", 1)
            info[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError):
        return {}
    return {"total": info.get("MemTotal", 0), "available": info.get("MemAvailable", 0)}


def rss(pid: int | None) -> int:
    """Resident memory of a process, bytes (0 if unknown)."""
    if not pid:
        return 0
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0
