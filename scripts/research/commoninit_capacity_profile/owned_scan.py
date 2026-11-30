"""Bounded owned-tree observation; descendant ENOENT only permits limited rescan."""
import errno
import os
import stat
import time
from pathlib import Path

from .wire import check, need

MAX_ARTIFACT, MAX_LOG = 2 * 1024**3, 32 * 1024**2


def scan(root, deadline, *, clock=time.monotonic, max_scans=4):
    root = Path(os.path.abspath(root))
    need(type(max_scans) is int and 1 <= max_scans <= 4, "invalid bounded rescan count")
    for attempt in range(max_scans):
        total = logs = 0
        stack = [root]
        try:
            while stack:
                check(deadline, clock=clock)
                path = stack.pop()
                info = os.lstat(path)
                need(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400,
                     "owned tree link/reparse point rejected")
                need(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode), "nonregular owned artifact")
                if stat.S_ISDIR(info.st_mode):
                    with os.scandir(path) as entries:
                        for entry in entries:
                            check(deadline, clock=clock)
                            stack.append(path / entry.name)
                else:
                    total += info.st_size
                    logs += info.st_size if path.suffix.lower() == ".log" else 0
                    need(total <= MAX_ARTIFACT and logs <= MAX_LOG, "owned artifact/log limit exceeded")
        except FileNotFoundError as exc:
            missing = Path(os.path.abspath(exc.filename)) if exc.filename else None
            if exc.errno != errno.ENOENT or missing is None or missing == root or root not in missing.parents:
                raise
            continue
        check(deadline, clock=clock)
        return {"artifact_bytes": total, "log_bytes": logs, "scans": attempt + 1,
                "scope": "complete bounded observation, not atomic snapshot"}
    raise RuntimeError("owned scan incomplete within four attempts")
