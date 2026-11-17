"""CPU-only atomic publication tests with owned Windows deny-delete handles."""
import ctypes
import json
import os
import tempfile
import time
import unittest
from ctypes import wintypes
from pathlib import Path
from unittest.mock import patch

from training import bound_initialization as publication


class DenyDelete:
    def __init__(self,path):
        self.kernel = ctypes.WinDLL("kernel32",use_last_error=True)
        self.kernel.CreateFileW.argtypes = [wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                                          wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        self.kernel.CreateFileW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel.CreateFileW(str(path),0x80000000,3,None,3,0x80,None)
        if self.handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle is not None:
            if not self.kernel.CloseHandle(self.handle):
                raise ctypes.WinError(ctypes.get_last_error())
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


@unittest.skipUnless(os.name == "nt","Windows sharing-denial contract")
class BoundPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/"tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root/"unused_synthetic_source"
        source.write_text("not consumed: no source build",encoding="utf-8")
        spec = publication.BoundRunSpec(str(source),str(self.root/"unused_output"),
            "2020-01-01","2020-06-30","2020-07-01","2020-12-31",
            publication.InitializationBudget(1024,1024**3,32*1024**2))
        self.ledger = publication.PhaseLedger(spec,str(self.root))
        self.destination = self.root/"bound_initialization.json"
        self.pending = self.root/"bound_initialization.pending"

    def test_release_owned_destination_handle_allows_atomic_publication(self):
        old = self.destination.read_bytes()
        holder = DenyDelete(self.destination)
        self.addCleanup(holder.close)
        observed = []
        def release(_delay):
            self.assertEqual(self.destination.read_bytes(),old)
            observed.append(json.loads(self.pending.read_text())["marker"])
            holder.close()
        self.ledger.report["marker"] = "new"
        with patch.object(publication.time,"sleep",side_effect=release):
            self.ledger.save()
        self.assertEqual(observed,["new"])
        self.assertEqual(json.loads(self.destination.read_text())["marker"],"new")
        self.assertFalse(self.pending.exists())

    def test_sustained_owned_lock_fails_bounded_with_old_json_and_partial_pending(self):
        holder = None
        old = self.destination.read_bytes()
        try:
            started = time.monotonic()
            with self.assertRaises(OSError) as raised:
                with self.ledger.phase("controlled_failure"):
                    old = self.destination.read_bytes()
                    holder = DenyDelete(self.destination)
                    raise RuntimeError("model-independent upstream failure")
            self.assertEqual(raised.exception.winerror,5)
            self.assertLess(time.monotonic()-started,1.0)
            self.assertEqual(self.destination.read_bytes(),old)
            pending = json.loads(self.pending.read_text())
            self.assertEqual(pending["status"],"partial")
            self.assertFalse(pending["completed"])
            self.assertEqual(pending["phases"][-1]["status"],"partial")
        finally:
            if holder is not None:
                holder.close()

    def test_release_owned_pending_handle_allows_atomic_publication(self):
        self.pending.write_text("{}",encoding="utf-8")
        holder = DenyDelete(self.pending)
        self.addCleanup(holder.close)
        self.ledger.report["marker"] = "pending release"
        with patch.object(publication.time,"sleep",side_effect=lambda _:holder.close()) as backoff:
            self.ledger.save()
        backoff.assert_called_once()
        self.assertEqual(json.loads(self.destination.read_text())["marker"],"pending release")
        self.assertFalse(self.pending.exists())

    def test_injected_transients_retry_identical_paths_then_succeed(self):
        clock = [10.0]
        def sleep(delay):
            clock[0] += delay
        first,second = ctypes.WinError(5),ctypes.WinError(32)
        with patch.object(Path,"replace",side_effect=[first,second,self.destination]) as replace, \
                patch.object(publication.time,"monotonic",side_effect=lambda:clock[0]), \
                patch.object(publication.time,"sleep",side_effect=sleep) as backoff:
            publication._replace_report_with_retry(self.pending,self.destination,deadline=11.0)
        self.assertEqual(replace.call_count,3)
        self.assertEqual(backoff.call_count,2)
        self.assertTrue(all(call.args == (self.destination,) for call in replace.call_args_list))

    def test_injected_sustained_transients_raise_first_error_at_retry_cap(self):
        for code in (5,32):
            with self.subTest(winerror=code):
                clock = [0.0]
                delays = []
                error = ctypes.WinError(code)
                def sleep(delay,_delays=delays,_clock=clock):
                    _delays.append(delay)
                    _clock[0] += delay
                errors = [error]+[ctypes.WinError(code) for _ in range(30)]
                with patch.object(Path,"replace",side_effect=errors) as replace, \
                        patch.object(publication.time,"monotonic",side_effect=lambda _clock=clock:_clock[0]), \
                        patch.object(publication.time,"sleep",side_effect=sleep):
                    with self.assertRaises(OSError) as raised:
                        publication._replace_report_with_retry(self.pending,self.destination,deadline=1.0)
                self.assertIs(raised.exception,error)
                self.assertAlmostEqual(sum(delays),.25)
                self.assertTrue(all(0 < delay <= .01 for delay in delays))
                self.assertLessEqual(replace.call_count,26)

    def test_nonsharing_errors_are_immediate(self):
        for code in (2,3,33,87):
            with self.subTest(winerror=code):
                error = ctypes.WinError(code)
                with patch.object(Path,"replace",side_effect=error) as replace, \
                        patch.object(publication.time,"sleep") as backoff:
                    with self.assertRaises(OSError) as raised:
                        publication._replace_report_with_retry(self.pending,self.destination,deadline=time.monotonic()+1)
                self.assertIs(raised.exception,error)
                replace.assert_called_once()
                backoff.assert_not_called()

    def test_existing_wallclock_deadline_prevents_retry_sleep(self):
        error = ctypes.WinError(5)
        with patch.object(Path,"replace",side_effect=error) as replace, \
                patch.object(publication.time,"monotonic",return_value=1.0), \
                patch.object(publication.time,"sleep") as backoff:
            with self.assertRaises(OSError) as raised:
                publication._replace_report_with_retry(self.pending,self.destination,deadline=.5)
        self.assertIs(raised.exception,error)
        replace.assert_called_once()
        backoff.assert_not_called()

    def test_serialization_failure_never_replaces_valid_report(self):
        old = self.destination.read_bytes()
        self.ledger.report["bad"] = float("nan")
        with patch.object(Path,"replace") as replace,patch.object(publication.time,"sleep") as backoff:
            with self.assertRaises(ValueError):
                self.ledger.save()
        self.assertEqual(self.destination.read_bytes(),old)
        replace.assert_not_called()
        backoff.assert_not_called()

    def test_short_remaining_deadline_caps_total_retry_delay(self):
        clock,delays = [0.0],[]
        error = ctypes.WinError(32)
        def sleep(delay):
            delays.append(delay)
            clock[0] += delay
        with patch.object(Path,"replace",side_effect=error), \
                patch.object(publication.time,"monotonic",side_effect=lambda:clock[0]), \
                patch.object(publication.time,"sleep",side_effect=sleep):
            with self.assertRaises(OSError) as raised:
                publication._replace_report_with_retry(self.pending,self.destination,deadline=.025)
        self.assertIs(raised.exception,error)
        self.assertAlmostEqual(sum(delays),.025)

    def test_save_passes_existing_run_deadline_without_extending_it(self):
        original = publication._replace_report_with_retry
        with patch.object(publication,"_replace_report_with_retry",wraps=original) as replace:
            self.ledger.save()
        self.assertEqual(replace.call_args.kwargs["deadline"],
                         self.ledger.started+self.ledger.spec.budget.max_seconds)

    def test_permission_without_windows_code_does_not_retry(self):
        error = PermissionError("not a supported Windows rename code")
        with patch.object(Path,"replace",side_effect=error) as replace, \
                patch.object(publication.time,"sleep") as backoff:
            with self.assertRaises(PermissionError) as raised:
                publication._replace_report_with_retry(self.pending,self.destination,deadline=time.monotonic()+1)
        self.assertIs(raised.exception,error)
        replace.assert_called_once()
        backoff.assert_not_called()

    def test_keyboardinterrupt_propagates_without_retry(self):
        interrupt = KeyboardInterrupt()
        with patch.object(Path,"replace",side_effect=interrupt) as replace, \
                patch.object(publication.time,"sleep") as backoff:
            with self.assertRaises(KeyboardInterrupt) as raised:
                publication._replace_report_with_retry(self.pending,self.destination,deadline=time.monotonic()+1)
        self.assertIs(raised.exception,interrupt)
        replace.assert_called_once()
        backoff.assert_not_called()
