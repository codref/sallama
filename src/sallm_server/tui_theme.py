"""PAWN cyberpunk look for ``sallm-server top``.

Values come from pawn-cyberpunk-kde (style/tokens.json, "Black" variant):
black glass, hairline cyan rules, a little hot pink, glow only on what is live.
Everything in the UI that has a colour takes it from here.
"""

from __future__ import annotations

from rich.text import Text
from textual.theme import Theme

# ── tokens ───────────────────────────────────────────────────────────────────
VOID = "#050403"
PAGE = "#070b10"
PANEL = "#0d141c"
RAISED = "#10202c"
RULE = "#1c2a36"  # empty bar cells, faint separators

TEXT = "#e7f4fb"
DIM = "#8fa3b8"
STEEL = "#8aa4b4"

NEON = "#5ce1ff"
HOT = "#ff4d9a"
ICE = "#3dfff0"
TOXIC = "#3dffb0"
VOLT = "#ffd23f"
EMBER = "#ff9e3d"
RED = "#ff3b5c"
VIOLET = "#b98cff"
FILL = "#0c6a80"  # selection background, white text on top

# ── semantic styles ──────────────────────────────────────────────────────────
OK = TOXIC
WARN = VOLT
BAD = RED
INFO = NEON
MUTED = DIM

PRIO_STYLE = {"speech": f"bold {HOT}", "interactive": f"bold {TOXIC}", "helper": NEON, "batch": DIM}
TEMP_STYLE = {"hot": f"bold {RED}", "warm": EMBER, "cold": STEEL}

THEME_NAME = "pawn-cyberpunk"

PAWN = Theme(
    name=THEME_NAME,
    dark=True,
    primary=NEON,
    secondary=HOT,
    accent=HOT,
    warning=VOLT,
    error=RED,
    success=TOXIC,
    foreground=TEXT,
    background=PAGE,
    surface=PANEL,
    panel=PANEL,
    boost="rgba(92,225,255,0.04)",
    variables={
        "text-muted": DIM,
        "border": f"{NEON} 55%",
        "border-blurred": f"{NEON} 28%",
        "block-cursor-background": FILL,
        "block-cursor-foreground": "#ffffff",
        "block-cursor-text-style": "bold",
        "block-cursor-blurred-background": f"{FILL} 55%",
        "block-cursor-blurred-foreground": TEXT,
        "block-hover-background": f"{NEON} 6%",
        "footer-background": PANEL,
        "footer-key-foreground": NEON,
        "footer-description-foreground": DIM,
        "footer-key-background": "transparent",
        "input-selection-background": f"{HOT} 45%",
        "input-cursor-background": NEON,
        "input-cursor-foreground": PAGE,
        "scrollbar": RULE,
        "scrollbar-hover": f"{NEON} 55%",
        "scrollbar-active": NEON,
        "scrollbar-background": PAGE,
        "scrollbar-corner-color": PAGE,
        "link-color": NEON,
    },
)


# ── helpers ──────────────────────────────────────────────────────────────────
def label(text: str, hint: str = "") -> Text:
    """Section label: a hot-pink ``//`` then the name in neon capitals."""
    out = Text.assemble(("// ", f"bold {HOT}"), (text.upper(), f"bold {NEON}"))
    if hint:
        out.append(f"   {hint}", style=DIM)
    return out


def tag(text: str, style: str = NEON) -> Text:
    """``[text]`` with dim brackets."""
    return Text.assemble(("[", DIM), (text, style), ("]", DIM))


def sep() -> Text:
    return Text(" · ", style=HOT)
