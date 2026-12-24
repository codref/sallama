"""Memory layouts (PLAN.md M7): how much of a mixture-of-experts model goes
to RAM, and how large a context grows. No I/O, so it can be tested alone.

A mixture-of-experts model computes only a few experts per token, so keeping
expert weights in RAM costs far less than it does for a dense model. Measured
2026-12-24, gemma4:26b on the 5060 Ti: 15 of 30 layers' experts in RAM 58
tok/s in 12 GB, all of them 45 tok/s in 5.1 GB. bonsai-2:27b (dense) with
half its layers in RAM fell from 46 to 12 tok/s, so dense models are left
alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

# Layers move in steps, so a layout comes back often enough to be measured.
OFFLOAD_STEP = 3
OFFLOAD_MODES = ("auto", "off")
# A layout this much (share of the layers) better than the running one is
# worth a reload.
UPGRADE_SHARE = 1 / 3
MIN_STEP_CTX = 32768


def parse_offload(value) -> str | int:
    """"auto", "off", or how many layers keep their experts in RAM."""
    if value is False:  # YAML reads a bare off as false
        return "off"
    text = str(value).strip().lower()
    if text in OFFLOAD_MODES:
        return text
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"offload must be auto, off or a number of layers, not {value!r}")
    return n


def expert_steps(layers: int) -> list[int]:
    """Numbers of layers to try, fewest first, ending with all of them."""
    steps = list(range(OFFLOAD_STEP, layers, OFFLOAD_STEP))
    return [*steps, layers] if layers else []


@dataclass(frozen=True)
class Offload:
    device: int
    layers: int
    need: dict[int, int]


def least_offload(
    layers: int, devices: Iterable[int], free: dict[int, int],
    need_of: Callable[[int, int], dict[int, int]], *, ram_of: Callable[[int], int], ram_budget: int | None,
    at_least: int = 0,
) -> Offload | None:
    """The layout on one GPU with the fewest layers' experts in RAM that fits
    in ``free``; between equals, the GPU with more room. ``ram_budget`` None:
    unknown, not limited. ``at_least``: fewer layers were tried and did not fit."""
    best: Offload | None = None
    for d in sorted(devices, key=lambda d: -free.get(d, 0)):
        for n in expert_steps(layers):
            if n < at_least:
                continue
            if best is not None and n >= best.layers:
                break
            if ram_budget is not None and ram_of(n) > ram_budget:
                break
            need = need_of(d, n)
            if all(b <= free.get(g, 0) for g, b in need.items()):
                best = Offload(d, n, need)
                break
    return best


def context_step(need: int, base: int, limit: int) -> int:
    """The context for a request of ``need`` tokens: ``base``, doubled until
    it holds it, at most ``limit`` (never below ``base``)."""
    ctx = max(1, base)
    limit = max(limit, base)
    while ctx < need and ctx < limit:
        ctx = min(limit, max(ctx * 2, MIN_STEP_CTX))
    return ctx
