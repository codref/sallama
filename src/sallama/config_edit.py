"""Change per-model settings in the config file, keeping comments and order.

Values are checked before anything is written; the previous file is kept as
``config.yaml.bak``.
"""

from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

from .config import (
    DEMOTE_MODES, SCHEDULER_KEYS, SUBSTITUTE_REPORTS, parse_bool, parse_ctx, parse_keep_alive, parse_kinds,
    parse_ladder, parse_offload_mode, parse_substitutes,
)
from .layout import parse_offload
from .scheduler import Rule, check_priority

# What can be set per model, and when it takes effect.
SETTABLE = {
    "device": "next_load",
    "ctx_size": "next_load",
    "parallel": "next_load",
    "extra_args": "next_load",
    "keep_alive": "now",
    "draft": "next_load",
    "pin": "now",
    "priority": "now",
    "on_congestion": "now",
    "substitutes": "now",
    "cpu_fallback": "now",
    "offload": "next_load",
    "ctx_max": "now",
}

_DEVICE = re.compile(r"^(CUDA\d+)(,CUDA\d+)*$")


def validate(key: str, value):
    """The value to store for ``key``; None removes the override.

    Accepts strings as typed on a command line, or already-typed values.
    """
    if key not in SETTABLE:
        raise ValueError(f"unknown setting {key!r}; one of: {', '.join(SETTABLE)}")
    if value is None or value == "" or value == "default":
        return None
    if key == "device":
        if str(value).strip().lower() == "cpu":
            return "cpu"
        text = str(value).replace(" ", "").upper()
        if text in ("AUTO", "BOTH"):
            return "CUDA0,CUDA1"
        if text.isdigit():
            text = f"CUDA{text}"
        if not _DEVICE.match(text):
            raise ValueError("device must look like CUDA0, CUDA1, CUDA0,CUDA1 or cpu")
        return text
    if key in ("ctx_size", "parallel"):
        try:
            n = int(str(value).lower().removesuffix("k")) * (1024 if str(value).lower().endswith("k") else 1)
        except ValueError:
            raise ValueError(f"{key} must be a whole number") from None
        if n < 1 or (key == "ctx_size" and n < 512) or (key == "parallel" and n > 16):
            raise ValueError(f"{key} out of range: {n}")
        return n
    if key == "keep_alive":
        seconds = parse_keep_alive(value, 0)  # raises on garbage
        return value if isinstance(value, str) else int(seconds) if seconds == int(seconds) else seconds
    if key in ("draft", "pin", "cpu_fallback"):
        try:
            return parse_bool(value)
        except ValueError:
            raise ValueError(f"{key} must be on or off") from None
    if key == "priority":
        return check_priority(value)
    if key == "on_congestion":
        return ",".join(parse_ladder(value))
    if key == "substitutes":
        return ",".join(parse_substitutes(value)) or "off"
    if key == "offload":
        return parse_offload(value)
    if key == "ctx_max":
        return parse_ctx(value)
    if key == "extra_args":
        if isinstance(value, list):
            return [str(a) for a in value]
        return str(value).split()
    raise AssertionError(key)


def validate_scheduler(key: str, value):
    """The value to store for a scheduler knob; None removes it (default)."""
    kind = SCHEDULER_KEYS.get(key)
    if kind is None:
        raise ValueError(f"unknown scheduler setting {key!r}; one of: {', '.join(SCHEDULER_KEYS)}")
    if value is None or value == "" or value == "default":
        return None
    if kind == "duration":
        seconds = parse_keep_alive(value, 0)
        if seconds < 0:
            raise ValueError(f"{key} must not be negative")
        return value if isinstance(value, str) else seconds
    if kind == "bool":
        return parse_bool(value)
    if kind == "gb":
        try:
            gb = float(str(value).lower().removesuffix("gb").strip())
        except ValueError:
            raise ValueError(f"{key} must be a number of GB") from None
        if gb < 0:
            raise ValueError(f"{key} must not be negative")
        return int(gb) if gb == int(gb) else gb
    if kind == "int":
        try:
            n = int(str(value).strip())
        except ValueError:
            raise ValueError(f"{key} must be a whole number") from None
        if n < 0:
            raise ValueError(f"{key} must not be negative")
        return n
    if kind == "priority":
        return check_priority(value)
    if kind == "ladder":
        return ",".join(parse_ladder(value))
    if kind == "kinds":
        return ",".join(parse_kinds(value)) or "none"
    if kind == "demote":
        text = "off" if value is False else str(value).strip().lower()
        if text not in DEMOTE_MODES:
            raise ValueError(f"{key} must be one of: {', '.join(DEMOTE_MODES)}")
        return text
    if kind == "offload":
        return parse_offload_mode(value)
    if kind == "ctx":
        return parse_ctx(value)
    if kind == "report":
        text = str(value).strip().lower()
        if text not in SUBSTITUTE_REPORTS:
            raise ValueError(f"{key} must be one of: {', '.join(SUBSTITUTE_REPORTS)}")
        return text
    raise AssertionError(kind)


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def set_model_option(path: Path, model: str, key: str, value) -> object:
    """Set (or, with None, remove) one setting of one model. Returns the stored value."""
    stored = validate(key, value)
    y, doc = _load(path)
    models = doc.get("models")
    if models is None:
        if stored is None:
            return None
        doc["models"] = models = y.load("{}")
    entry = models.get(model)
    if stored is None:
        if entry is not None and key in entry:
            del entry[key]
            if not entry:
                del models[model]
    else:
        if entry is None:
            entry = y.load("{}")
            models[DoubleQuotedScalarString(model)] = entry
        entry[key] = stored
    _write(path, y, doc)
    return stored


def _load(path: Path):
    y = _yaml()
    doc = y.load(path.read_text()) if path.exists() else None
    if doc is None:
        doc = y.load("# sallama settings. Edited by `sallama set` and the UI;\n"
                     "# hand edits are fine too (then `sallama config reload`).\n{}\n")
    return y, doc


def set_scheduler_option(path: Path, key: str, value) -> object:
    """Set (None: remove) a scheduler knob; ``default_priority`` is top level."""
    stored = validate_scheduler(key, value)
    y, doc = _load(path)
    if key == "default_priority":
        if stored is None:
            doc.pop(key, None)
        else:
            doc[key] = stored
    else:
        section = doc.get("scheduler")
        if section is None:
            if stored is None:
                return None
            doc["scheduler"] = section = y.load("{}")
        if stored is None:
            section.pop(key, None)
            if not section:
                del doc["scheduler"]
        else:
            section[key] = stored
    _write(path, y, doc)
    return stored


def set_watch_option(path: Path, key: str, value) -> object:
    """The model watch (M9): ``enabled`` (on or off) or ``samples`` (how many requests to keep)."""
    if key == "enabled":
        stored: object = parse_bool(value)
    elif key == "samples":
        try:
            stored = int(value)
        except (TypeError, ValueError):
            raise ValueError("samples must be a whole number") from None
        if not 0 <= stored <= 500:
            raise ValueError("samples must be between 0 and 500")
    else:
        raise ValueError(f"unknown watch setting {key!r}; one of: enabled, samples")
    y, doc = _load(path)
    section = doc.get("watch")
    if not isinstance(section, dict):  # absent, or "watch: off"
        off = section is not None and not parse_bool(section)
        doc["watch"] = section = y.load("{}")
        if off:
            section["enabled"] = False
    section[key] = stored
    _write(path, y, doc)
    return stored


def add_priority_rule(path: Path, raw: dict) -> dict:
    """Append a rule (checked first); returns it as stored."""
    rule = Rule.parse(raw).as_dict()
    y, doc = _load(path)
    rules = doc.get("priority_rules")
    if rules is None:
        doc["priority_rules"] = rules = y.load("[]")
    entry = y.load("{}")
    for k, v in rule.items():
        entry[k] = v
    rules.append(entry)
    _write(path, y, doc)
    return rule


def remove_priority_rule(path: Path, index: int) -> dict:
    """Remove the rule at ``index`` (0-based); returns it."""
    y, doc = _load(path)
    rules = doc.get("priority_rules") or []
    if not 0 <= index < len(rules):
        raise ValueError(f"no rule {index + 1}; there are {len(rules)}")
    removed = dict(rules[index])
    del rules[index]
    if not rules:
        del doc["priority_rules"]
    _write(path, y, doc)
    return removed


def _write(path: Path, y: YAML, doc) -> None:
    buf = io.StringIO()
    y.dump(doc, buf)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue())
    os.replace(tmp, path)
