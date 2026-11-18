"""Exclusive small identity/ACK records before any heavy import. No real launcher."""
import json
import os
import time
from pathlib import Path

from .native import Held
from .policy import need


def exclusive_json(path, value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode() + b"\n"
    need(len(data) <= 16384, "protocol output exceeds 16KiB")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(fd, remaining)
            need(written > 0, "short protocol write")
            remaining = remaining[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def read_record(path):
    with Path(path).open("rb") as stream:
        data = stream.read(16385)
    need(len(data) <= 16384, "protocol input exceeds 16KiB")
    return json.loads(data)


def publish_and_wait(job, job_id, nonce, deadline):
    own = Held(-1)
    try:
        identity = own.identity()
    finally:
        own.close()
    need(identity["pid"] == os.getpid() and identity["parent_pid"] == os.getppid(),
         "own direct-parent mismatch")
    identity.update(job_id=job_id, nonce=nonce)
    exclusive_json(Path(job) / "identity.json", identity)
    while time.monotonic() < deadline:
        ack_path = Path(job) / "ack.json"
        if ack_path.exists():
            ack = read_record(ack_path)
            need(ack == identity, "parent ACK differs from complete child identity")
            need(time.monotonic() < deadline, "late ACK")
            return identity
        time.sleep(.02)
    raise TimeoutError("identity ACK deadline; no heavy import permitted")
