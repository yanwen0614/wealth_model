"""Read-only Win32 share lock and identity on the very same file descriptor."""
from __future__ import annotations

import ctypes
import io
import os
from pathlib import Path


class LockedRead:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self._file: io.FileIO | None = None

    @property
    def file(self) -> io.FileIO:
        if self._file is None:
            raise ValueError("closed lock")
        return self._file

    def __enter__(self):
        if os.name != "nt":
            raise OSError("BLOCKED_INPUT: Windows share-lock platform required")
        import msvcrt
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        create = api.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                           wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        handle = create(str(self.path), 0x80000000, 1, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            api.CloseHandle.argtypes = [wintypes.HANDLE]
            api.CloseHandle(handle)
            raise
        try:
            self._file = io.FileIO(fd, "rb", closefd=True)
            self.before = self.identity()
        except BaseException:
            if self._file is not None:
                self._file.close()
                self._file = None
            else:
                os.close(fd)
            raise
        return self

    def identity(self):
        stat = os.fstat(self.file.fileno())
        return {"path": str(self.path), "dev": stat.st_dev, "file_id": stat.st_ino,
                "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def verify(self):
        if self.identity() != self.before:
            raise ValueError("BLOCKED_INPUT: held file identity changed")

    def __exit__(self, kind, value, trace):
        try:
            self.verify()
        finally:
            if self._file is not None:
                self._file.close()
                self._file = None
