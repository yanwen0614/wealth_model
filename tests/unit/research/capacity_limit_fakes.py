"""Pure fake adapters; never constructs a WindowsJob or calls WinDLL."""
from scripts.research.commoninit_capacity_profile.limits import CANDIDATE, JOB_FLAGS, WS_FLAGS, WS_MIN

MISSING = object()

class Job:
    def __init__(self, native, *, fail=None, external=False, overrides=None):
        self.native, self.fail, self.external = native, fail, external
        self.job, self.assigned, self.closed = None, False, False
        self.calls = []
        self.overrides = overrides or {}
        self.job_reads = 0

    def event(self, name):
        self.calls.append(name)
        if name == self.fail:
            raise OSError("injected " + name)

    def in_job(self, job):
        self.event("in_job")
        return self.external if job is None else self.assigned

    def create(self):
        self.event("create")
        self.job = "own-new-job"

    def set_job(self):
        self.event("set_job")

    def query_job(self):
        self.event("query_job")
        stage = "final" if self.native.exited else "assigned" if self.assigned else "initial"
        value = {"flags": JOB_FLAGS, "active_limit": 1,
            "process_limit": CANDIDATE.private_commit_limit_bytes,
            "process_peak": self.overrides.get("process_peak", 40) if self.assigned else 0,
            "job_commit_peak": self.overrides.get("job_commit_peak", 60) if self.assigned else 0,
            **self.overrides.get("job", {})}
        value.update(self.overrides.get("job_" + stage, {}))
        for domain in ("process_peak", "job_commit_peak"):
            sequence = self.overrides.get(domain + "_sequence")
            if sequence is not None:
                value[domain] = sequence[self.job_reads]
            if value.get(domain) is MISSING:
                del value[domain]
        self.job_reads += 1
        return value

    def assign(self):
        self.event("assign")
        self.assigned = True

    def accounting(self):
        self.event("accounting")
        return {"total": self.overrides.get("total", 1), "active": 0 if self.native.exited else 1,
                "terminated": self.overrides.get("terminated", 0)}

    def set_ws(self):
        self.event("set_ws")

    def query_ws(self):
        self.event("query_ws")
        return {"flags": WS_FLAGS, "minimum": WS_MIN, "maximum": CANDIDATE.ws_target_bytes,
                **self.overrides.get("ws", {})}

    def private_memory(self):
        self.event("private_memory")
        peak = self.overrides.get("final_private", 50) if self.native.exited else 50
        return {"private_bytes": 1, "private_peak_bytes": peak}

    def close(self):
        self.event("close_job")
        assert self.native.exited, "job cannot close before held actual exit"
        self.closed = True
