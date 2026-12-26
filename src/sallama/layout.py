"""Memory layouts (PLAN.md M7): how much of a mixture-of-experts model goes
to RAM, and how large a context grows. No I/O, so it can be tested alone.

A mixture-of-experts model computes only a few experts per token, so keeping
expert weights in RAM costs far less than it does for a dense model. Measured
2026-12-24, gemma4:26b on the 5060 Ti: 15 of 30 layers' experts in RAM 58
tok/s in 12 GB, all of them 45 tok/s in 5.1 GB. bonsai-2:27b (dense) with
half its layers in RAM fell from 46 to 12 tok/s, so dense models are left
alone.

Two cards with a split that fits beat one card with experts in RAM: 131
tok/s and 0.1 s for a short prompt, against 59 and 1.1 s (2026-12-26).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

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


# What experts in RAM cost a request, measured 2026-12-26 with gemma4:26b: to
# read a prompt they are copied to the GPU once per batch, however short it is
# (18 layers: 1.1 s for 440 tokens on the 5060 Ti's x4 link; 21 layers: 0.4 s
# on the 5070 Ti's x16), and each token written is slower by about 0.35 ms a
# layer: per byte, over a reply of 150 tokens.
WRITE_S_PER_BYTE = 0.11e-9
LINK_DEFAULT = 16e9  # bytes/s, when the card does not say
LINK_MAX = 32e9  # beyond this, RAM is the limit
SPLIT_STEP = 5  # % of the layers


@dataclass(frozen=True)
class Layout:
    """Where a mixture-of-experts model goes: its GPUs, the first layers whose
    experts stay in RAM, and on two GPUs the share of each (%)."""

    devices: tuple[int, ...]
    layers: int = 0
    split: tuple[int, ...] = ()
    cost: float = 0.0  # seconds a request loses, roughly


def layer_devices(layers: int, split: tuple[int, ...]) -> list[int]:
    """Which GPU (0, 1… in ``split``'s order) holds each layer, as
    llama-server cuts them: the output counts as one more, on the last."""
    total, ends, acc = sum(split), [], 0.0
    for part in split:
        acc += part / total
        ends.append(acc)
    return [next((d for d, end in enumerate(ends) if i / (layers + 1) < end), len(split) - 1) for i in range(layers)]


def layouts(experts: tuple[int, ...], devices: list[int], links: dict[int, float | None], *,
            free: dict[int, int], prefer: float | None = None) -> list[Layout]:
    """Every layout to consider, the one that costs a request least first.
    ``prefer``: the first GPU's share (0-1) to stay close to on two GPUs;
    None: one GPU only. Between equals: one GPU, then the one with more room."""
    def cost(n: int, on: Callable[[int], int]) -> float:
        return sum(b * (1 / min(links.get(on(i)) or LINK_DEFAULT, LINK_MAX) + WRITE_S_PER_BYTE)
                   for i, b in enumerate(experts[:n]))

    steps = expert_steps(len(experts))
    found = [(cost(n, lambda _: d), 0, -free.get(d, 0), Layout((d,), n)) for d in devices for n in steps]
    if prefer is not None and len(devices) == 2 and experts:
        for share in range(SPLIT_STEP, 100, SPLIT_STEP):
            split = (share, 100 - share)
            where = [devices[d] for d in layer_devices(len(experts), split)]
            found += [(cost(n, where.__getitem__), 1, abs(share / 100 - prefer), Layout(tuple(devices), n, split))
                      for n in (0, *steps)]
    found.sort(key=lambda f: f[:3])
    return [replace(layout, cost=c) for c, _, _, layout in found]


def cheapest(options: Iterable[Layout], free: dict[int, int], need_of: Callable[[Layout], dict[int, int]], *,
             ram_of: Callable[[int], int], ram_budget: int | None, at_least: int = 0
             ) -> tuple[Layout, dict[int, int]] | None:
    """The first of ``options`` that fits in ``free``, and what it needs.
    ``ram_budget`` None: unknown, not limited. ``at_least``: fewer layers
    were tried and did not fit."""
    for layout in options:
        if layout.layers < at_least or (ram_budget is not None and layout.layers
                                        and ram_of(layout.layers) > ram_budget):
            continue
        need = need_of(layout)
        if all(b <= free.get(g, 0) for g, b in need.items()):
            return layout, need
    return None


def context_step(need: int, base: int, limit: int) -> int:
    """The context for a request of ``need`` tokens: ``base``, doubled until
    it holds it, at most ``limit`` (never below ``base``)."""
    ctx = max(1, base)
    limit = max(limit, base)
    while ctx < need and ctx < limit:
        ctx = min(limit, max(ctx * 2, MIN_STEP_CTX))
    return ctx
