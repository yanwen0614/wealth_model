"""Independent real-selection budgets and held-worker monitoring."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def check_deadline(deadline):
    if time.time() >= deadline:
        raise ValueError("RESOURCE_DEADLINE")


class Budget:
    def __init__(self, limit, deadline):
        self.limit, self.deadline, self.used = int(limit), float(deadline), 0
        self.events = {}

    def check(self):
        check_deadline(self.deadline)

    def reserve(self, size):
        self.check()
        if size < 0 or self.used + size > self.limit:
            raise ValueError("RESOURCE_READ_BUDGET")

    def charge(self, size, kind="read"):
        self.reserve(size)
        self.used += size
        self.events[kind] = self.events.get(kind, 0) + size

    def returned(self, size, kind="raw"):
        """Record completed IO before reporting a late return or intervening overflow."""
        if size < 0:
            raise ValueError("RESOURCE_READ_BUDGET")
        self.used += size
        self.events[kind] = self.events.get(kind, 0) + size
        if self.used > self.limit:
            raise ValueError("RESOURCE_READ_BUDGET")
        self.check()


class Artifacts:
    def __init__(self, root, limit=32 * 1024**2, deadline=None):
        self.root, self.limit, self.used = root, limit, 0
        self.deadline = deadline

    def write(self, name, value, *, final=False):
        def check():
            if not final and self.deadline is not None:
                check_deadline(self.deadline)

        check()
        if "/" in name or "\\" in name:
            raise ValueError("RESOURCE_OUTPUT_PATH")
        payload = (json.dumps(value, indent=2, allow_nan=False, default=str) + "\n").encode()
        check()
        allowance = self.limit if final else self.limit - 1024**2
        self.used = sum(p.stat().st_size for p in self.root.iterdir() if p.is_file())
        if self.used + len(payload) > allowance:
            raise ValueError("RESOURCE_OUTPUT_BUDGET")
        with (self.root / name).open("xb") as stream:
            stream.write(payload)
        self.used += len(payload)
        check()


def startup(deadline, *, available=None, clock=time.time, pause=time.sleep):
    if available is None:
        import psutil

        available = lambda: psutil.virtual_memory().available
    observations = []
    for number in range(3):
        if clock() >= deadline:
            raise ValueError("RESOURCE_DEADLINE")
        value = int(available())
        observations.append(value)
        if clock() >= deadline:
            raise ValueError("RESOURCE_DEADLINE")
        if value < 3 * 1024**3:
            raise ValueError(f"RESOURCE_STARTUP_AVAILABLE:{observations}")
        if number < 2:
            pause(5)
    if clock() >= deadline:
        raise ValueError("RESOURCE_DEADLINE")
    return observations


def direct_python(args):
    """Use the venv's actual interpreter, bypassing its Win32 spawning launcher."""
    executable = Path(getattr(sys, "_base_executable", sys.executable))
    packages = Path(sys.prefix) / "Lib" / "site-packages"
    if not executable.is_file() or not packages.is_dir() or args[0] not in ("-m", "-c"):
        raise ValueError("BLOCKED_INPUT: existing interpreter/site-packages unavailable")
    bootstrap = (
        "import runpy,site,sys; packages=sys.argv.pop(1); root=sys.argv.pop(1); "
        "sys.prefix=sys.exec_prefix=sys.argv.pop(1); site.ENABLE_USER_SITE=False; "
        "site.addsitedir(packages); sys.path.insert(0,root); "
        "kind=sys.argv.pop(1); payload=sys.argv.pop(1); sys.argv[0]=payload if kind=='-m' else '-c'; "
        "runpy.run_module(payload,run_name='__main__',alter_sys=True) if kind=='-m' "
        "else exec(compile(payload,'<string>','exec'))"
    )
    return [str(executable), "-I", "-S", "-B", "-c", bootstrap, str(packages),
            str(Path(__file__).resolve().parents[3]), sys.prefix, *args]


def environment_identity():
    import numpy
    import psutil
    import pyarrow

    process = psutil.Process()
    parent = process.parent()

    def native_location(name):
        location = sys.modules[name].__file__
        if location is None:
            raise ValueError("BLOCKED_INPUT: native package location unavailable")
        return str(Path(location).resolve())

    return {"prefix": sys.prefix, "base_prefix": sys.base_prefix, "executable": sys.executable,
            "base_executable": getattr(sys, "_base_executable", sys.executable), "version": sys.version,
            "numpy": str(Path(numpy.__file__).resolve()), "pyarrow": str(Path(pyarrow.__file__).resolve()),
            "numpy_native": native_location("numpy._core._multiarray_umath"),
            "pyarrow_native": native_location("pyarrow.lib"),
            "psutil": str(Path(psutil.__file__).resolve()), "pid": process.pid, "parent_pid": process.ppid(),
            "native_create_time": process.create_time(), "argv": process.cmdline(), "rss": process.memory_info().rss,
            "parent": None if parent is None else {"pid": parent.pid, "create_time": parent.create_time(),
                       "exe": parent.exe(), "argv": parent.cmdline(), "rss": parent.memory_info().rss},
            "forbidden_imports": [name for name in ("data", "torch") if name in sys.modules]}


def verify_environment(owner, actual):
    for name in ("prefix", "base_prefix", "version", "numpy", "pyarrow", "numpy_native", "pyarrow_native", "psutil"):
        if actual[name] != owner[name]:
            raise ValueError("BLOCKED_INPUT: worker environment mismatch:" + name)
    if Path(actual["executable"]).resolve() != Path(owner["base_executable"]).resolve() or actual["forbidden_imports"]:
        raise ValueError("BLOCKED_INPUT: worker interpreter/import boundary")


def held_worker(argv, out, deadline):
    """One child, one-second sampling; termination always followed by actual wait."""
    import psutil

    samples, failure, descendants, descendant_exits, child_identity = [], None, [], [], None
    with (out / "worker.log").open("xb") as log:
        check_deadline(deadline)
        child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            process = psutil.Process(child.pid)
            child_identity = {"pid": process.pid, "parent_pid": process.ppid(),
                              "native_create_time": process.create_time(), "argv": process.cmdline(), "exe": process.exe()}
            holder = psutil.Process()
            launcher = holder.parent()
            if launcher is not None and Path(launcher.exe()).resolve() != (Path(sys.prefix) / "Scripts/python.exe").resolve():
                launcher = None
            while child.poll() is None:
                descendants = process.children(recursive=True)
                rss = process.memory_info().rss + sum(p.memory_info().rss for p in descendants)
                holder_rss = holder.memory_info().rss
                launcher_rss = launcher.memory_info().rss if launcher is not None else 0
                samples.append({"time": time.time(), "rss": rss, "pid": child.pid,
                                "owner_rss": holder_rss, "owner_launcher_rss": launcher_rss,
                                "startup_chain_rss": rss + holder_rss + launcher_rss})
                if descendants or rss > 768 * 1024**2 or time.time() >= deadline:
                    failure = "RESOURCE_CHILDREN" if descendants else "RESOURCE_RSS_OR_DEADLINE"
                    child.kill()
                    break
                if sum(p.stat().st_size for p in out.iterdir() if p.is_file()) > 31 * 1024**2:
                    failure = "RESOURCE_OUTPUT_BUDGET"
                    child.kill()
                    break
                time.sleep(1)
        except Exception as exc:  # noqa: BLE001 - retain monitoring failure, never count as success
            failure = f"RESOURCE_MONITOR:{type(exc).__name__}:{exc}"
            if child.poll() is None:
                child.kill()
        finally:
            for descendant in descendants:
                try:
                    descendant.kill()
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied as exc:
                    failure = f"RESOURCE_DESCENDANT_STOP:{exc}"
            if descendants:
                gone, alive = psutil.wait_procs(descendants, timeout=5)
                descendant_exits = [{"pid": p.pid, "exit": getattr(p, "returncode", None)} for p in gone]
                if alive:
                    failure = "RESOURCE_DESCENDANT_STILL_ALIVE"
            if child.poll() is None:
                child.kill()
            code = child.wait()
            if time.time() >= deadline:
                failure = failure or "RESOURCE_DEADLINE"
    return {"exit_code": code, "failure": failure, "samples": samples, "descendant_exits": descendant_exits,
            "held_pid": child.pid, "requested_argv": argv, "actual_process": child_identity}
