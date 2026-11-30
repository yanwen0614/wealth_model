"""Transfer only an owned actual handle to its known outer supervisor."""
import ctypes as c
import os
from pathlib import Path

from .entry_contract import BASE_EXE, same_binding
from .limits import JOB_FLAGS, WS_FLAGS, WS_MIN
from .native import Held
from .policy import CANDIDATE as C
from .wire import integer, need


def transfer_to_outer(actual, outer_identity):
    k = actual.k
    own = actual.identity()
    need(own["parent_pid"] == os.getpid() and own["pid"] != os.getpid(), "transfer requires own direct actual")
    need(outer_identity["pid"] == os.getppid(), "transfer destination must be this new launcher's parent")
    k.OpenProcess.argtypes, k.OpenProcess.restype = [c.c_uint32, c.c_int, c.c_uint32], c.c_void_p
    opened = k.OpenProcess(0x100440, False, outer_identity["pid"])
    actual.require(bool(opened), "open known own outer for read/handle duplication only")
    parent = None
    try:
        parent = Held(int(opened))
        need(parent.identity() == outer_identity, "outer PID/creation/image/direct-parent differs")
        target = c.c_void_p()
        actual.require(k.DuplicateHandle(k.GetCurrentProcess(), actual.handle, parent.handle,
            c.byref(target), 0, False, 2), "duplicate owned actual handle into known outer")
        value = target.value
        if value is None:
            raise RuntimeError("duplicate target handle UNKNOWN")
        return int(value)
    finally:
        if parent is not None:
            parent.close()
        actual.require(k.CloseHandle(c.c_void_p(opened)), "close own opened outer reference")


def adopt_offer(offer, expected_binding, launcher_identity, *, held_factory=Held):
    same_binding(offer, expected_binding)
    layers = offer["constraints_before_release"]
    need(layers["ready"] is True, "actual constraints not ready before outer adoption")
    cfg = layers["configuration"]
    for name, value in (("flags", JOB_FLAGS), ("active_limit", 1), ("process_limit", C.private_commit_limit_bytes)):
        integer(cfg["job_before_assign"][name], "offered job " + name, value, value)
    need(cfg["ws"] == {"minimum": WS_MIN, "maximum": C.ws_target_bytes, "flags": WS_FLAGS}, "offered T differs")
    integer(layers["private_peak_bytes"], "offered private peak", C.private_commit_limit_bytes, 1)
    integer(layers["job_process_commit_peak_bytes"], "offered process-domain commit peak", C.private_commit_limit_bytes)
    integer(layers["job_commit_peak_bytes"], "offered job-domain commit peak", C.private_commit_limit_bytes)
    raw = integer(offer["outer_handle"], "transferred own handle", 2**64 - 1, 1)
    identity = offer["actual_identity"]
    need(identity["parent_pid"] == launcher_identity["pid"]
         and identity["creation_filetime"] >= launcher_identity["creation_filetime"]
         and Path(identity["image"]).resolve() == BASE_EXE.resolve(), "actual offer identity differs")
    native = held_factory(raw)
    try:
        need(native.identity() == {key: identity[key] for key in
             ("pid", "parent_pid", "creation_filetime", "image")}, "transferred handle identity differs")
        native.require(native.k.CloseHandle(c.c_void_p(raw)), "close original transferred own handle after adoption")
        return native
    except BaseException:
        native.close()  # Only the new duplicate; never terminate an unverified target.
        raise
