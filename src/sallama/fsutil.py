"""File copies that share blocks where the filesystem allows it."""

from __future__ import annotations

import fcntl
import os
import shutil
from pathlib import Path

FICLONE = 0x40049409  # linux/fs.h: share all blocks of src (btrfs, xfs)


def clone_or_copy(src: Path, dst: Path) -> bool:
    """Copy ``src`` to ``dst``; True if blocks were shared (no extra disk)."""
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        try:
            fcntl.ioctl(fout.fileno(), FICLONE, fin.fileno())
            shared = True
        except OSError:
            shutil.copyfileobj(fin, fout, 16 * 1024 * 1024)
            shared = False
    shutil.copystat(src, dst)
    os.chmod(dst, os.stat(src).st_mode & 0o777 | 0o600)
    return shared
