"""Bounded stdlib protocol; published names appear only after file fsync."""
import hashlib
import json
import math
import os
import time
from pathlib import Path


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def check(deadline, *, clock=time.monotonic):
    now = clock()
    need(type(deadline) in (int, float) and math.isfinite(deadline) and deadline > 0
         and type(now) in (int, float) and math.isfinite(now) and 0 <= now < deadline,
         "absolute whole-entry deadline/clock invalid or exhausted")
    return now


def integer(value, name, maximum, minimum=0):
    need(type(value) is int and minimum <= value <= maximum, "invalid/UNKNOWN " + name)
    return value


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, limit=1024**2):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    need(len(raw) <= limit, "bounded metadata read exceeded")
    return json.loads(raw)


def raw_read(path, limit=1024**2):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    need(len(raw) <= limit, "bounded source/material read exceeded")
    return raw


def write(path, value, *, deadline=None, clock=time.monotonic, fsync=os.fsync):
    """Exclusive fullwrite/fsync, then no-overwrite hard-link publication on NTFS."""
    if deadline is not None:
        check(deadline, clock=clock)
    path = Path(path)
    raw = json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=True).encode() + b"\n"
    need(len(raw) <= 1024**2, "bounded metadata write exceeded")
    pending = path.with_name(path.name + ".pending")
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        remaining = memoryview(raw)
        while remaining:
            count = os.write(fd, remaining)
            need(count > 0, "metadata write made no progress")
            remaining = remaining[count:]
        fsync(fd)
    finally:
        os.close(fd)
    if deadline is not None:
        check(deadline, clock=clock)
    os.link(pending, path)
    pending.unlink()
    if deadline is not None:
        check(deadline, clock=clock)


def wait_record(path, deadline, *, clock=time.monotonic, sleep=time.sleep, alive=lambda: True):
    while True:
        check(deadline, clock=clock)
        if Path(path).exists():
            value = read(path)
            check(deadline, clock=clock)
            return value
        need(alive(), "owned child/parent closed before protocol record")
        sleep(min(.02, max(0, deadline - clock())))
