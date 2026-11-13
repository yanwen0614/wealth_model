"""Process-scoped CPU guards for frozen NumPy account replay, not a native-code sandbox."""
from __future__ import annotations

import builtins
import os
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from typing import Any
from unittest.mock import patch

CONTRACT = {"execution_backend": "cpu", "prediction_source": "frozen_npz", "model_inference": False}
_ACTIVE: ContextVar[Any] = ContextVar("halfyear_cpu_guard", default=None)
_ABSENT = object()


class CpuContractError(ValueError):
    code = "cpu_contract_violation"


def active_guard():
    guard = _ACTIVE.get()
    if guard is None:
        raise CpuContractError("cpu_contract_violation: CPU guard is not active")
    guard.assert_clean()
    return guard


class CpuReplayGuard:
    def __init__(self):
        self.violations: list[dict[str, str]] = []
        self.probes = 0
        self.established = False
        self.restored = False
        self.gpu_diagnostic = None
        self.torch_loaded_at_entry = False
        self.config_loaded_at_entry = False
        self.torch_version = None
        self._stack = ExitStack()
        self._expected: dict[tuple[int, str], tuple[Any, str, Any]] = {}
        self._originals: dict[tuple[int, str], tuple[Any, str, Any, Any]] = {}
        self._replacement_originals: dict[int, tuple[Any, Any]] = {}

    def reject(self, operation):
        self.violations.append({"operation": operation})
        raise CpuContractError(f"cpu_contract_violation: {operation}")

    def _block(self, operation):
        def blocked(*args, **kwargs):
            self.reject(operation)
        return blocked

    def _patch(self, owner, name, value, *, create=False):
        key = (id(owner), name)
        if key not in self._expected:
            raw = vars(owner).get(name, _ABSENT)
            original = self._true_original(raw)
            effective = self._true_original(getattr(owner, name, _ABSENT))
            self._stack.enter_context(patch.object(owner, name, value, create=create))
            self._expected[key] = (owner, name, vars(owner)[name])
            self._originals[key] = (owner, name, raw, original)
            self._replacement_originals[id(value)] = (value, effective)

    def _true_original(self, value):
        entry = self._replacement_originals.get(id(value))
        return entry[1] if entry is not None and entry[0] is value else value

    def _restore(self):
        self._stack.close()
        # A from-import can copy our replacement before its alias is protected.
        for owner, name, raw, original in self._originals.values():
            if raw is not original:
                if original is _ABSENT:
                    delattr(owner, name)
                else:
                    setattr(owner, name, original)
        for owner, name, _, original in self._originals.values():
            if (vars(owner).get(name, _ABSENT) is not original or
                    (original is _ABSENT and name in vars(owner))):
                self.reject(f"guard_restore_failed:{name}")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != self._old_env or _ACTIVE.get() is not self._old_active:
            self.reject("guard_restore_failed:environment_or_context")
        self.restored = True

    def assert_clean(self):
        if self.violations:
            raise CpuContractError("cpu_contract_violation: sticky violations recorded")
        for owner, name, expected in self._expected.values():
            if vars(owner).get(name) is not expected:
                self.reject(f"guard_patch_changed:{name}")
        if self.established and (os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" or self.torch.cuda.is_initialized()):
            self.reject("CPU isolation state changed")

    def _protect_application_loaders(self):
        for module_name, names in (
            ("training.checkpoint", ("load_model_state",)),
            ("scripts.eval_bins_mapping", ("evaluate", "load_model_state")),
        ):
            module = sys.modules.get(module_name)
            if module is not None:
                for name in names:
                    if callable(getattr(module, name, None)):
                        self._patch(module, name, self._block(f"{module_name}.{name}"))

    def _protect_class(self, cls):
        if "forward" in cls.__dict__:
            self._patch(cls, "forward", self._block(f"{cls.__module__}.{cls.__qualname__}.forward"))
        for child in cls.__subclasses__():
            self._protect_class(child)

    def report(self):
        return {**CONTRACT, "established": self.established, "restored": self.restored,
                "cuda_visible_devices_during_guard": "-1", "is_available_probe_calls": self.probes,
                "torch_loaded_at_entry": self.torch_loaded_at_entry,
                "config_loaded_at_entry": self.config_loaded_at_entry,
                "pytorch_version": self.torch_version,
                "violations": list(self.violations), "gpu_diagnostic": self.gpu_diagnostic,
                "scope": "supported Python PyTorch entrypoints; no native/cached-reference sandbox"}

    def __enter__(self):
        if _ACTIVE.get() is not None:
            self.reject("nested CPU guard")
        old_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        self._old_env, self._old_active = old_env, _ACTIVE.get()
        def restore_env():
            if old_env is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_env
        self._stack.callback(restore_env)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            self.torch_loaded_at_entry = "torch" in sys.modules
            self.config_loaded_at_entry = "config.defaults" in sys.modules
            import torch
            self.torch = torch
            self.torch_version = str(torch.__version__)
            if torch.cuda.is_initialized():
                self.reject("CUDA already initialized")
            for owner, name in ((torch.cuda, "init"), (torch.cuda, "_lazy_init")):
                if not callable(getattr(owner, name, None)):
                    self.reject(f"unsupported guard API:{name}")
                self._patch(owner, name, self._block(f"torch.cuda.{name}"))
            if hasattr(torch._C, "_cuda_init"):
                self._patch(torch._C, "_cuda_init", self._block("torch._C._cuda_init"))
            def unavailable():
                self.probes += 1
                return False
            self._patch(torch.cuda, "is_available", unavailable)
            self._patch(torch.cuda, "device_count", lambda: 0)
            original_default_device = torch.set_default_device
            def cpu_default_device(device):
                if str(device).lower().startswith("cuda"):
                    self.reject("set_default_device(cuda)")
                return original_default_device(device)
            self._patch(torch, "set_default_device", cpu_default_device)
            original_default_type = torch.set_default_tensor_type
            def cpu_default_type(value):
                if "torch.cuda" in str(value):
                    self.reject("set_default_tensor_type(cuda)")
                return original_default_type(value)
            self._patch(torch, "set_default_tensor_type", cpu_default_type)
            for owner in (torch.Tensor, torch.nn.Module):
                self._patch(owner, "cuda", self._block(f"{owner.__name__}.cuda"))
                original_to = owner.to
                def cpu_to(*args, _original=original_to, **kwargs):
                    for value in (*args[1:], kwargs.get("device")):
                        device = getattr(value, "device", value)
                        if (isinstance(device, str) and device.lower().startswith("cuda")) or getattr(device, "type", None) == "cuda":
                            self.reject("to(cuda)")
                    return _original(*args, **kwargs)
                self._patch(owner, "to", cpu_to)
            module = torch.nn.Module
            if "__init_subclass__" in vars(module):
                self.reject("unsupported Module subclass initialization")
            self._protect_class(module)
            def protect_new_class(cls, **kwargs):
                super(module, cls).__init_subclass__(**kwargs)
                self._protect_class(cls)
            self._patch(module, "__init_subclass__", classmethod(protect_new_class), create=True)
            for name in ("__init__", "__call__", "_call_impl", "load_state_dict"):
                self._patch(module, name, self._block(f"torch.nn.Module.{name}"))
            self._patch(torch, "load", self._block("torch.load"))
            self._patch(torch.jit, "load", self._block("torch.jit.load"))
            self._protect_application_loaders()
            original_import = builtins.__import__
            def guarded_import(*args, **kwargs):
                result = original_import(*args, **kwargs)
                self._protect_application_loaders()
                return result
            self._patch(builtins, "__import__", guarded_import)
            token = _ACTIVE.set(self)
            self._stack.callback(_ACTIVE.reset, token)
            self.established = True
            self.assert_clean()
            return self
        except BaseException:
            self._restore()
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.assert_clean()
        finally:
            self._restore()
        return False
