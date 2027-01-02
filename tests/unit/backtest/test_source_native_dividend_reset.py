"""Synthetic v2 shared-contract fixtures; no original payload or business account IO."""
import hashlib
import json
import unittest
from dataclasses import asdict, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from types import MappingProxyType

from backtest_core.contracts import ExecutionPhase, Side
from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import ShareEntitlement
from backtest_core.contracts.cash import CashBook, cash_key
from backtest_core.contracts.execution_feedback import ActiveOrderSnapshot, ExecutionUpdate
from backtest_core.contracts.order import OrderIntent
from backtest_core.ext.ashare_ca.ca_core import cached_dividend_view as view_api
from backtest_core.ext.ashare_ca.ca_core import tax_delegation as delegation
from backtest_core.ext.ashare_ca.ca_core.context import CorporateActionContext
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionEvent
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import CorporateActionSnapshot, descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_binding import BindingScope
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import TaxExecutionState
from backtest_core.ext.ashare_ca.tax_ledger.contracts import OpeningPosition, TaxLot

from backtest.cnn_adapter import tax_ca_runner as runner
from tests.unit.backtest.test_tax_ca_delegation import DAYS, SH
from tests.unit.backtest.test_tax_ca_runner import Reader, Strategy, phase_clock, run


def _bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _scope(start=date(2020, 10, 9), end=date(2021, 3, 31)):
    return BindingScope("acct", "TEST_ONLY_F3", start, end, "TEST_ONLY source declaration")


def _case(cached=139, native=43, *, scope=None, records=None, overrides=None):
    scope = scope or _scope()
    reset = delegation.FreshAccountReset(scope.account_id, scope.period_id, scope.window_start-timedelta(days=1),
        scope.window_start, Decimal("1000000"), "TEST_ONLY fresh reset")
    columns = [f"extra_{i}" for i in range(26)]
    for i, name in {0:"id", 1:"证券代码", 2:"方案进度", 3:"每股送转", 4:"每股派息税前", 6:"股权登记日", 7:"除权除息日",
                   8:"派息日", 14:"公告日期", 19:"红股上市日", 20:"每股转增比例", 22:"每股送股比例", 25:"记录类型"}.items():
        columns[i] = name
    announcement = scope.window_start-timedelta(days=20)
    known = datetime.combine(announcement+timedelta(days=1), time(), SH)
    raw_rows, normalized = [], []
    for i in range(cached+native):
        local = i if i < cached else i-cached
        before = local < (64 if i < cached else 24)
        inside = local < (138 if i < cached else 34)
        record = (scope.window_start-timedelta(days=2) if before else scope.window_start+timedelta(days=3)
                  if inside else scope.window_end+timedelta(days=5)) if records is None else records[i]
        ex = None if record is None else record+timedelta(days=1)
        while ex is not None and ex.weekday() >= 5:
            ex += timedelta(days=1)
        row = {"id":i+1, "证券代码":"AAA", "方案进度":3, "每股送转":0.0, "每股派息税前":.02,
               "股权登记日":None if record is None else int(record.strftime("%Y%m%d")),
               "除权除息日":None if ex is None else int(ex.strftime("%Y%m%d")), "派息日":None if ex is None else int(ex.strftime("%Y%m%d")),
               "公告日期":int(announcement.strftime("%Y%m%d")), "记录类型":"event"}
        row.update((overrides or {}).get(i,{}))
        values = [row.get(name) for name in columns]
        raw_rows.append({"v":values, "role":"TEST_ONLY_reference", "flags":[],
                         "binary64_hex":{str(j):v.hex() for j,v in enumerate(values) if type(v) is float}})
        if i < cached:
            event = CorporateActionEvent(f"dividend:{i+1}", "AAA", "cash_dividend", "dividend", str(i+1), "a"*64,
                "TEST_ONLY_original_cached", ex_date=ex or scope.window_start, record_date=record, pay_date=ex,
                gross_cash_per_share=.02, share_ratio=None, announced_date=announcement)
            normalized.append({k:v.isoformat() if isinstance(v,(date,datetime)) else v for k,v in asdict(event).items()})
    header, raw, cached_bytes = _bytes({"source_columns":columns}), _bytes({"cursor_eof":True,"records":raw_rows}), _bytes(normalized)
    header_sha, raw_sha, cached_sha = (hashlib.sha256(blob).hexdigest() for blob in (header,raw,cached_bytes))
    payloads = {header_sha:header, raw_sha:raw, cached_sha:cached_bytes}
    raw_refs = [view_api.CachedRawEvidence(raw_sha, f"/records/{i}/v", str(i+1), "AAA", "/source_columns",
        columns_file_sha256=header_sha, source_namespace="TEST_ONLY_raw26", role_pointer=f"/records/{i}/role",
        flags_pointer=f"/records/{i}/flags", binary64_hex_pointer=f"/records/{i}/binary64_hex", closed_eof_pointer="/cursor_eof")
        for i in range(cached+native)]
    cached_refs = [view_api.CachedDividendReference(cached_sha, f"/{i}", *(normalized[i][k] for k in view_api.IDENTITY),
        role="history", raw26_ref=raw_refs[i]) for i in range(cached)]
    native_refs = [view_api.SourceNativeDividendReference("TEST_ONLY:dividend-authority", r) for r in raw_refs[cached:]]
    def evidence(event_id):
        return view_api.CachedCashEvidence(event_id, True, "TEST_ONLY implementation", known, "TEST_ONLY announcement")
    cv = view_api.build_cached_dividend_view(payloads, cached_refs, scope=scope,
        source_evidence=tuple(evidence(r.event_id) for r in cached_refs))
    nv = view_api.build_source_native_dividend_view(payloads, native_refs, scope=scope,
        source_evidence=tuple(evidence(f"source-native-dividend-v1:{r.raw26_ref.source_row_id}:AAA") for r in native_refs))
    snapshot = CorporateActionSnapshot((*cv.snapshot.descriptors,*nv.snapshot.descriptors),
        MappingProxyType({**cv.snapshot.file_sha256,**nv.snapshot.file_sha256}),
        hashlib.sha256(cv.view_bytes+nv.view_bytes).hexdigest(), MappingProxyType({"TEST_ONLY":True}))
    return {"snapshot":snapshot,"facts":(*cv.facts,*nv.facts),"scope":scope,"reset":reset,"cached":cv,"native":nv,
            "payloads":payloads,"native_refs":native_refs}


def _plan(case, reset=True):
    return delegation.build_tax_delegation_plan(case["snapshot"],scope=case["scope"],source_facts=case["facts"],
                                               opening_reset=case["reset"] if reset else None)


def _policy(case, *, complete=True, state=None):
    plan = _plan(case)
    coverage = delegation.SourceCoverage(case["scope"],"TEST_ONLY coverage",complete,True)
    state = state or TaxExecutionState.open(case["reset"].opening_as_of,
        (OpeningPosition("acct","AAA","TEST_ONLY opening",(),True,True,"TEST_ONLY"),))
    policy = StatutoryTaxCashPolicy(state,account_id="acct",declarations=plan.binding.declarations,
        phase_clock=phase_clock,settlement_day=lambda t:t.execution_time.date(),settlement_source="TEST_ONLY execution",
        next_execution_day=lambda d:d+timedelta(days=1),guard_records=plan.guard_records,source_coverage_id=coverage.source_id,
        ca_source_complete=coverage.ca_events_complete,quantity_source_complete=True)
    return policy,coverage


def _empty(cash=1000000):
    return AccountState(cash=cash,available_cash=cash,positions={},locked={},cost={},last_marks={})


def _update(state, day, *, sequence=2, post=None, active=None):
    post = state if post is None else post
    return ExecutionUpdate("TEST_ONLY:"+str(sequence),sequence,ExecutionPhase.SNAPSHOT,day,None,None,None,None,None,
                           state,post,post.cash-state.cash,active_orders=active or {})


class NativeDividendResetTests(unittest.TestCase):
    def test_complete182_honest_native_identity_and_cached_control(self):
        case = _case()
        self.assertEqual((len(case["cached"].facts),len(case["native"].facts)),(139,43))
        self.assertEqual(len(case["snapshot"].descriptors),182)
        for item in case["native"].snapshot.descriptors:
            self.assertTrue(item.event_id.startswith("source-native-dividend-v1:"))
            self.assertNotIn("origin",item.raw_row)
            self.assertEqual(item.event.source_version,"source_native_dividend_view_v1")
            self.assertEqual(item.event.source_snapshot_hash,item.file_sha256)
            self.assertEqual(item.raw_row["source_snapshot_hash_kind"],"consumer_view_sha256")
            self.assertEqual(descriptor_from_row(dict(item.raw_row),table="dividend",file_sha256=item.file_sha256).event,item.event)
        self.assertEqual({d.event_id for d in case["cached"].snapshot.descriptors},{f"dividend:{i}" for i in range(1,140)})
        with self.assertRaises(ValueError):
            view_api.build_source_native_dividend_view(case["payloads"],
                (case["native_refs"][0],replace(case["native_refs"][0],source_authority_uri="TEST_ONLY:conflict")),scope=case["scope"])

    def test_raw26_nulls_pins_vectors_hex_and_duplicate_conflicts(self):
        case = _case(0,1,scope=_scope(DAYS[0],DAYS[-1]),records=[DAYS[1]])
        item = case["native"].snapshot.descriptors[0]
        self.assertIsNone(item.raw_row["每股送股比例"])
        self.assertIsNone(item.raw_row["每股转增比例"])
        self.assertEqual(item.raw_row["raw_evidence"][0]["role"],"TEST_ONLY_reference")
        self.assertIn("4",item.raw_row["raw_evidence"][0]["binary64_hex"])
        ref = case["native_refs"][0]
        for fields in ({"source_row_id":"999"},{"instrument_id":"BBB"},{"pointer":"/records/9/v"},
                       {"columns_pointer":"/columns"},{"file_sha256":"f"*64}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                view_api.build_source_native_dividend_view(case["payloads"],(replace(ref,raw26_ref=replace(ref.raw26_ref,**fields)),),scope=case["scope"])
        for bad_hex in (True,False):
            document = json.loads(case["payloads"][ref.raw26_ref.file_sha256])
            document["records"][0]["v"][4] = .03
            document["records"][0]["binary64_hex"]["4"] = "0x0.0p+0" if bad_hex else (.03).hex()
            blob = _bytes(document)
            sha = hashlib.sha256(blob).hexdigest()
            changed = replace(ref,raw26_ref=replace(ref.raw26_ref,file_sha256=sha))
            selected = (changed,) if bad_hex else (ref,changed)
            with self.assertRaises(ValueError):
                view_api.build_source_native_dividend_view({**case["payloads"],sha:blob},selected,scope=case["scope"])
        duplicate = view_api.build_source_native_dividend_view(case["payloads"],(ref,ref),scope=case["scope"])
        self.assertEqual(duplicate.view_bytes,case["native"].view_bytes)
        missing = _case(0,1,scope=_scope(DAYS[0],DAYS[-1]),records=[DAYS[1]],overrides={0:{"每股派息税前":None,"每股送转":None}})
        self.assertIsNone(missing["native"].facts[0].original_gross)
        self.assertFalse(_plan(missing).binding.declarations)

    def test_reset_pre88_keeps_all_sources_and_never_manufactures_zero(self):
        case = _case()
        plan = _plan(case)
        self.assertEqual(len(plan.prior_record_event_ids),88)
        self.assertEqual(len(plan.snapshot.descriptors),182)
        self.assertEqual(len(plan.facts),182)
        prior = set(plan.prior_record_event_ids)
        self.assertFalse(any(op.event_id in prior for op in plan.operations))
        self.assertFalse(any(g.event_id in prior for g in plan.guard_records))
        self.assertFalse(any(e.event_id in prior for e in plan.binding.events))
        self.assertEqual(plan.opening_reset,case["reset"])
        without = _plan(case,False)
        self.assertEqual(without.prior_record_event_ids,())
        self.assertTrue(any(g.event_id in prior for g in without.guard_records))
        for change in ({"account_id":"wrong"},{"period_id":"wrong"},{"reset_anchor":case["scope"].window_start+timedelta(days=1)}):
            with self.assertRaises(ValueError):
                delegation.build_tax_delegation_plan(case["snapshot"],scope=case["scope"],source_facts=case["facts"],opening_reset=replace(case["reset"],**change))
        policy,_ = _policy(case)
        delegate = delegation.CashTaxDelegation(plan,observer_cutoff=lambda u:datetime.combine(u.trading_date,time(9),SH),clock_source="TEST_ONLY")
        delegate.attach_policy(policy)
        context = CorporateActionContext(plan.snapshot,period_id=case["scope"].period_id,reset_anchor=case["scope"].window_start,
            empty_reset=True,window_end=case["scope"].window_end,cash_tax_delegate=delegate)
        update = _update(_empty(),case["scope"].window_start)
        context.on_update(update)
        self.assertFalse(update.post_state.record_positions)
        item = next(i for i in plan.snapshot.descriptors if i.event_id in prior)
        identifier = f"{case['scope'].period_id}:{item.event_id}:record:{item.record_date}"
        with self.assertRaises(ValueError):
            context.on_update(_update(replace(_empty(),record_positions={identifier:0},processed_action_operations=(identifier,)),case["scope"].window_start))

    def test_post10_true_record_dates_pending_without_future_execution(self):
        case = _case()
        plan = _plan(case)
        post = [g for g in plan.guard_records if g.record is not None and g.record.effective_date > case["scope"].window_end]
        self.assertEqual(len(post),10)
        self.assertTrue(all(g.exposure_status(_empty(),case["scope"].window_end,record_due=True)=="PENDING_RECORD" for g in post))
        self.assertFalse(any(op.event_id in {g.event_id for g in post} for op in plan.operations))
        unknown = _case(0,1,scope=_scope(DAYS[0],DAYS[-1]),records=[None])
        guard = _plan(unknown).guard_records[0]
        self.assertIsNone(guard.record)
        self.assertEqual(guard.exposure_status(_empty(),DAYS[0],record_due=False),"UNKNOWN")

    def test_in_window_pending_processed_zero_positive_and_unknown(self):
        case = _case(0,1,scope=_scope(DAYS[0],DAYS[-1]),records=[DAYS[1]],overrides={0:{"每股送转":.1}})
        guard = _plan(case).guard_records[0]
        self.assertEqual(guard.exposure_status(_empty(),DAYS[0],record_due=False),"PENDING_RECORD")
        self.assertEqual(guard.exposure_status(_empty(),DAYS[1],record_due=False),"PENDING_RECORD")
        self.assertEqual(guard.exposure_status(_empty(),DAYS[1],record_due=True),"UNKNOWN")
        identifier = guard.record.operation_id
        zero = replace(_empty(),record_positions={identifier:0},processed_action_operations=(identifier,))
        self.assertEqual(guard.exposure_status(zero,DAYS[1],record_due=True),"PROVEN_ZERO")
        positive = replace(_empty(),record_positions={identifier:100},processed_action_operations=(identifier,))
        self.assertEqual(guard.exposure_status(positive,DAYS[1],record_due=True),"UNKNOWN")
        conflict = replace(zero,unlisted_entitlements={"right":ShareEntitlement(guard.event_id,"AAA",10,DAYS[-1])})
        self.assertEqual(guard.exposure_status(conflict,DAYS[1],record_due=True),"UNKNOWN")
        policy,coverage = _policy(case)
        with self.assertRaises(ValueError):
            run(case["snapshot"],case["scope"],case["facts"],coverage,policy,Strategy({DAYS[0]:(OrderIntent("AAA",Side.BUY,shares=100),)}),
                opening_reset=case["reset"],capital=1000000)

    def test_actual_opening_gate_prestate_early_cash_order_and_no_credit(self):
        case = _case(0,1,scope=_scope(DAYS[0],DAYS[-1]),records=[DAYS[-1]+timedelta(days=2)])
        policy,coverage = _policy(case,complete=False)
        reader = Reader()
        result = run(case["snapshot"],case["scope"],case["facts"],coverage,policy,Strategy({}),observers=(reader,),
                     opening_reset=case["reset"],capital=1000000,predecision_callback=lambda snapshot:None)
        self.assertEqual(result.provenance["fresh_account_reset_verified"],"true")
        self.assertGreater(int(result.provenance["opening_snapshot_sequence"]),1)
        self.assertEqual(reader.updates[0].phase,ExecutionPhase.CASH_OPERATION)
        self.assertEqual([u.sequence_no for u in reader.updates],list(range(1,len(reader.updates)+1)))
        opening = next(u for u in reader.updates if u.phase==ExecutionPhase.SNAPSHOT)
        self.assertEqual(opening.pre_state.available_cash,1000000)
        self.assertEqual(opening.post_state.available_cash,0)
        self.assertFalse(opening.pre_state.cash_book.ledger)
        self.assertEqual(len(policy.tax_state.cash_records),1)
        self.assertEqual(len(result.final_account_state.cash_book.ledger),1)
        fresh,_ = _policy(case)
        empty = _empty()
        bad_states = (replace(empty,cash=999999,available_cash=999999),
            replace(empty,positions={"AAA":100},locked={"AAA":100},cost={"AAA":10},last_marks={"AAA":10}),
            replace(empty,record_positions={"historical":0},processed_action_operations=("historical",)),
            replace(empty,cash_book=CashBook(liabilities={cash_key("TEST_ONLY","debt"):1})))
        for bad in bad_states:
            gate = runner._OpeningVerification(case["reset"],fresh,DAYS[0])
            with self.assertRaises(ValueError):
                gate.on_update(_update(bad,DAYS[0],post=empty))
            with self.assertRaises(ValueError):
                gate.on_update(_update(empty,DAYS[0],sequence=3))
        gate = runner._OpeningVerification(case["reset"],fresh,DAYS[0])
        with self.assertRaises(ValueError):
            gate.on_update(_update(empty,DAYS[0],active={"order":ActiveOrderSnapshot("order",None,"AAA",Side.BUY,100)}))
        with self.assertRaises(ValueError):
            gate.require_verified()
        with self.assertRaises(ValueError):
            runner._OpeningStrategy(Strategy({}),gate).orders_for(trading_date=DAYS[0],signal_time=None,account=None,market=None)
        inherited = TaxExecutionState.open(case["reset"].opening_as_of,(OpeningPosition("acct","AAA","inherited",
            (TaxLot("acct","AAA","old",date(2020,1,1),100,100,"TEST_ONLY"),),True,True,"TEST_ONLY"),))
        inherited_policy,_ = _policy(case,state=inherited)
        with self.assertRaises(ValueError):
            runner._OpeningVerification(case["reset"],inherited_policy,DAYS[0])
        for reserve, shortfall in ((None,None),(1,2)):
            derived = replace(fresh.tax_state,required_reserve_cents=reserve,shortfall_cents=shortfall,
                              cash_issues=("TEST_ONLY source uncertainty",))
            derived_policy,_ = _policy(case,state=derived)
            entry = runner._OpeningVerification(case["reset"],derived_policy,DAYS[0])
            self.assertFalse(entry.verified)
            self.assertIs(derived_policy.tax_state,derived)
            self.assertEqual((derived.required_reserve_cents,derived.shortfall_cents,derived.cash_issues),
                             (reserve,shortfall,("TEST_ONLY source uncertainty",)))
            with self.assertRaises(ValueError):
                entry.require_verified()
        history = replace(fresh.tax_state,cash_records=policy.tax_state.cash_records)
        debt_policy,_ = _policy(case,state=history)
        with self.assertRaises(ValueError):
            runner._OpeningVerification(case["reset"],debt_policy,DAYS[0])

    def test_terminal_record_rights_retained_without_appended_execution_day(self):
        days = (date(2021,3,29),date(2021,3,30),date(2021,3,31))
        case = _case(0,1,scope=_scope(days[0],days[-1]),records=[days[-1]])
        policy,coverage = _policy(case)
        plan = _plan(case)
        self.assertEqual(len(plan.binding.declarations),1)
        self.assertTrue(any(op.effective_date==date(2021,4,1) for op in plan.operations))
        reader = Reader()
        result = run(case["snapshot"],case["scope"],case["facts"],coverage,policy,
            Strategy({days[0]:(OrderIntent("AAA",Side.BUY,shares=100),)}),days=days,observers=(reader,),
            opening_reset=case["reset"],capital=1000000)
        record = next(op for op in plan.operations if op.effective_date==days[-1])
        self.assertEqual(result.final_account_state.record_positions[record.operation_id],100)
        self.assertEqual(sum(a.registered_shares for a in policy.tax_state.ledger.allocations),100)
        self.assertEqual(policy.tax_state.ledger.allocations[0].pay_date,date(2021,4,1))
        self.assertFalse(policy.tax_state.ledger.receipts)
        self.assertTrue(all(u.trading_date<=days[-1] for u in reader.updates))
