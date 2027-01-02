"""Value, public-object and owned referenced-collection cases."""
import math
import unittest
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS
from typing import Any, cast

from backtest.cnn_adapter.portfolio_collector import OccupancyAudit, prepare_decision_inputs, summarize_execution


def public_fixture(directory, names=('public-fixture',), *, main_days=5):
    import pandas as pd
    from backtest_core.contracts.config import CostConfig
    from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider

    from backtest.cnn_adapter.historical_costs import build_cost_resolver
    from backtest.cnn_adapter.portfolio_collector import CollectorSpec
    from backtest.cnn_adapter.portfolio_market_binding import bind_episode_market
    from backtest.cnn_adapter.quantity_rules import MappingQuantityRuleResolver, QuantityRule
    from data.portfolio_episode_inputs import EpisodeSpec, ProjectionIdentity, freeze_episode_rows
    from data.schema import APPROVED_RAW_FEATURES, FEATURE_GROUPS

    days = tuple(day.date() for day in pd.bdate_range('2021-01-01', periods=59+main_days))
    codes = ('A.SZ', '688001.SH')
    rows, states = [], {}
    for code in codes:
        for day in days:
            values: dict[str, Any] = dict.fromkeys(APPROVED_RAW_FEATURES, .1)
            values.update(dict.fromkeys(FEATURE_GROUPS['P'], 10.))
            values.update(code=code, kline_time=pd.Timestamp(day), is_trading=True,
                volume=12_000_000., amount=120_000_000_000., TOT_SHARE=1_000_000.)
            rows.append(values)
            states[code, day] = {'market_state':'trading','st_known':True,'reference_known':True,
                'limit_known':True,'limit_up':False,'limit_down':False}
    frame = pd.DataFrame(rows)
    frame['_source_row'] = range(len(frame))
    frame['_source_row'] = frame['_source_row'].astype('int64')
    frame['_transform_context'] = frame.kline_time < pd.Timestamp(days[59])
    path = directory/'raw.parquet'
    frame[['code','kline_time','open','high','low','close','volume','amount','is_trading']].to_parquet(path, index=False)
    provider = CnnRawMarketDataProvider(path, signal_start=days[59], signal_end=days[-1],
        execution_end=days[-1], verified_states=states)
    quantity = MappingQuantityRuleResolver({code: (days[0], days[-1], QuantityRule(
        200, 1, 100_000, 'synthetic-collector-grid', days[0], days[-1])) for code in codes})
    costs = build_cost_resolver(commission=CostConfig())
    plans = []
    for slot, name in enumerate(names):
        store = freeze_episode_rows(frame, ProjectionIdentity('synthetic/collector/'+name, 'b'*64,
            len(frame), 'complete_trading_cross_section'), EpisodeSpec(name, days[59].isoformat(), days[-1].isoformat()))
        market = bind_episode_market(provider, states, None, days[58:],
            {day.isoformat():3000.+index for index, day in enumerate(days[58:])},
            main_start=days[59], main_end=days[-1], decision_dates=days[59:], quantity_resolver=quantity,
            cost_resolver=costs, input_identity={'codes':list(codes),'episode':name,'domain':'owned-synthetic'})
        spec = CollectorSpec(name, tuple(day.isoformat() for day in market.decision_dates),
            days[-1].isoformat(), 10_000., slot, 42, 0)
        plans.append((spec, store, market))
    return tuple(plans)

DAY = date(2021, 10, 4)
END = DAY + timedelta(days=1)
BEFORE = DAY - timedelta(days=1)


class _Store:
    """Public-method double, not an EpisodeRowStore ownership/issuer substitute."""
    codes = ('A', 'H')
    spec = NS(start_date=DAY.isoformat(), end_date=END.isoformat())

    def __init__(self):
        self.refs = tuple(NS(code=code) for code in self.codes)

    def day_refs(self, cutoff, codes):
        if cutoff != DAY.isoformat() or codes != list(self.codes):
            raise ValueError('unexpected lookup')
        return NS(refs=self.refs, candidates=('A',), issues=())

    def gather(self, *_args, **_kwargs):
        raise AssertionError('Market preparation must never gather a feature window')


def fixture():
    store = _Store()
    quotes = {'A': NS(instrument_id='A', trading_date=DAY, close=11.), 'H': None}
    market = NS(run_id='r', main_start=DAY, main_end=END, calendar=(DAY, END), decision_dates=(DAY,),
        quotes_for=lambda snapshot, codes: {code: quotes[code] for code in codes})
    held = NS(shares=201, cost=9., price=10., market_value=2010.)
    value = NS(instrument_id='H', shares=201, price=10., market_value=2010., source='last_mark', source_date=BEFORE)
    entitlement = NS(instrument_id='U', shares=1, valuation=NS(instrument_id='U',
        market_value=100., source_date=BEFORE))
    order = NS(instrument_id='B', side=NS(value='buy'), shares=200, cash_amount=None,
        execution_date=END, local_ticket='pending-B')
    nav = 5000.+2010.+20.-3.+100.
    stamp = datetime.combine(DAY, datetime.min.time(), tzinfo=timezone(timedelta(hours=8))).replace(hour=15)
    snapshot = NS(run_id='r', trading_date=DAY, decision_ordinal=1, info_cutoff=stamp, signal_time=stamp,
        account=NS(cash=5000., available_cash=4900., positions={'H': held}, locked={'H': 64}, nav=nav),
        components=NS(authoritative_nav=nav, valuation_status='known', blocked_cash=100.,
            core_available_cash=4900., cash_total=5000., net_receivables=20., cashbook_liabilities=3.),
        listed_valuations={'H': value}, unlisted_entitlements={'u': entitlement}, active_pending_orders=(order,))
    return store, market, snapshot, quotes


class CollectorValueTest(unittest.TestCase):
    def test_existing_refs_stale_held_mark_carry_and_no_window_gather(self):
        store, market, snapshot, _quotes = fixture()
        prepared = prepare_decision_inputs(cast(Any, store), cast(Any, market), cast(Any, snapshot), commitments=50.)
        self.assertIs(prepared.store, store)
        self.assertIs(prepared.refs[0], store.refs[0])
        self.assertIs(prepared.refs[1], store.refs[1])
        self.assertEqual(prepared.candidates, ('A',))
        self.assertEqual(prepared.carry, ('B', 'U'))
        self.assertEqual(prepared.occupied, ('B', 'H', 'U'))
        held = prepared.rows[1]
        self.assertEqual((held.shares, held.sellable, held.locked), (201, 137, 64))
        self.assertFalse(held.eligible)
        self.assertEqual((held.mark_source, held.mark_date), ('last_mark', BEFORE))
        self.assertEqual(prepared.pending_orders[0][0], 'B')
        self.assertFalse(hasattr(prepared, 'windows'))

    def test_missing_candidate_quote_future_held_value_and_bad_cutoff_rejected(self):
        for case in ('candidate', 'future', 'cutoff', 'nav'):
            store, market, snapshot, quotes = fixture()
            if case == 'candidate':
                quotes['A'] = None
            elif case == 'future':
                snapshot.listed_valuations['H'].source_date = END
            elif case == 'cutoff':
                snapshot.info_cutoff += timedelta(minutes=1)
            else:
                snapshot.components.authoritative_nav = None
            with self.assertRaises(ValueError):
                prepare_decision_inputs(cast(Any, store), cast(Any, market), cast(Any, snapshot))

    def test_missing_held_history_and_occupied_union_over_ten_rejected(self):
        store, market, snapshot, _quotes = fixture()
        store.refs = store.refs[:1]
        with self.assertRaisesRegex(ValueError, 'feature reference'):
            prepare_decision_inputs(cast(Any, store), cast(Any, market), cast(Any, snapshot))
        store, market, snapshot, _quotes = fixture()
        snapshot.unlisted_entitlements = {str(i): NS(instrument_id=f'U{i}', shares=1) for i in range(9)}
        with self.assertRaisesRegex(ValueError, 'exceeds ten'):
            prepare_decision_inputs(cast(Any, store), cast(Any, market), cast(Any, snapshot))

    def test_execution_audit_and_unique_full_main_end_mark(self):
        _store, market, snapshot, _quotes = fixture()
        state = NS(positions={'H': 201}, locked={'H': 64}, available_cash=4900.,
            unlisted_entitlements=snapshot.unlisted_entitlements)
        active = {'b': NS(instrument_id='B', side=NS(value='buy'))}
        audit = OccupancyAudit(market.calendar)
        for sequence, day in enumerate(market.calendar, start=1):
            audit.on_update(cast(Any, NS(sequence_no=sequence, trading_date=day, post_state=state,
                active_orders=active, phase=NS(value='snapshot'))))
        closes = [NS(date=day, nav=snapshot.account.nav, cash=5000., positions=snapshot.account.positions,
            unlisted_entitlements=snapshot.unlisted_entitlements) for day in market.calendar]
        result = NS(run_id='r', model_id='portfolio-market-binding', account_snapshots=closes)
        summary = summarize_execution(cast(Any, market), cast(Any, result), audit)
        self.assertEqual(summary.final_day, END)
        self.assertEqual(summary.final_nav, snapshot.account.nav)
        self.assertEqual(summary.final_codes, ('B', 'H', 'U'))
        self.assertEqual(summary.occupied_peak, 3)
        result.account_snapshots = [*closes, closes[-1]]
        with self.assertRaisesRegex(ValueError, 'Unique main-end'):
            summarize_execution(cast(Any, market), cast(Any, result), audit)

    def test_execution_audit_rejects_missing_prefix_and_eleventh_pending_name(self):
        _store, market, snapshot, _quotes = fixture()
        state = NS(positions={'H': 201}, locked={'H': 64}, available_cash=4900.,
            unlisted_entitlements=snapshot.unlisted_entitlements)
        audit = OccupancyAudit(market.calendar)
        update = NS(sequence_no=2, trading_date=DAY, post_state=state, active_orders={}, phase=NS(value='snapshot'))
        with self.assertRaisesRegex(ValueError, 'prefix'):
            audit.on_update(cast(Any, update))
        update.sequence_no = 1
        update.active_orders = {str(i): NS(instrument_id=f'B{i}', side=NS(value='buy')) for i in range(9)}
        with self.assertRaisesRegex(ValueError, 'occupied union'):
            audit.on_update(cast(Any, update))


class CollectorPublicObjectsTest(unittest.TestCase):
    def fixture_dir(self):
        import tempfile
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]/'tmp/portfolio_collector_fixtures'
        root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_real_predecision_bound_market_dayrefs_without_sampler(self):
        from backtest_core.contracts.predecision import PredecisionSnapshot

        from backtest.cnn_adapter.portfolio_market_binding import BoundEpisodeMarket, run_bound_market_account
        from data.portfolio_episode_inputs import DayRef
        spec, store, market = public_fixture(self.fixture_dir())[0]
        self.assertIsInstance(market, BoundEpisodeMarket)
        audit, prepared = OccupancyAudit(market.calendar), []
        def before(snapshot):
            self.assertIsInstance(snapshot, PredecisionSnapshot)
            value = prepare_decision_inputs(store, market, snapshot)
            self.assertEqual(value.ordinal, len(prepared)+1)
            self.assertTrue(all(type(ref) is DayRef for ref in value.refs))
            self.assertTrue(all(ref.generation == store.generation for ref in value.refs))
            self.assertFalse(hasattr(value, 'windows'))
            prepared.append(value)
        class NoOrders:
            def orders_for(self, **_kwargs):
                return ()
        result = run_bound_market_account(market, strategy=NoOrders(), predecision_callback=before,
            observer=audit, initial_cash=spec.initial_nav)
        self.assertEqual(len(prepared), 4)
        summary = summarize_execution(market, result, audit)
        self.assertEqual(summary.final_day.isoformat(), spec.terminal_date)
        self.assertEqual(summary.final_nav, spec.initial_nav)

    def test_real_referenced_batch_four_registered_episodes_no_update(self):
        from unittest.mock import patch
        from weakref import ref

        import torch

        import backtest.cnn_adapter.portfolio_collector as collector
        from backtest.cnn_adapter.portfolio_collector import collect_bound_episode, register_bound_episodes
        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer
        from models.portfolio_policy import EncoderPolicy, PortfolioActor
        from training.portfolio_streaming import StreamingUpdater
        from training.portfolio_updater import ValueCritic

        torch.manual_seed(42)
        policy = EncoderPolicy(CNNTransformer(ModelConfig(featurenum=80, seq_len=60,
            cnn_out_channels=4, cnn_kernel_sizes=[1], d_model=4, nhead=1,
            num_encoder_layers=1, dropout_rate=.1)), PortfolioActor(4, 7, 2), arm='A')
        critic = ValueCritic(4, 2)
        policy.eval()
        critic.eval()
        owner = StreamingUpdater(policy, critic, init_identity='owned-collector-synthetic-fresh42',
            seed=42, chunk_windows=1, max_decisions=4, read_only=True)
        self.assertTrue(owner.read_only)
        self.assertTrue(torch.is_grad_enabled())
        batch = owner.begin_batch('collector-public-four', role='training')
        plans = public_fixture(self.fixture_dir(), tuple(f'ep{i}' for i in range(4)))
        register_bound_episodes(batch, plans)
        actor_steps, critic_steps = [], []
        owner.actor_optimizer.step = lambda *args, **kwargs: actor_steps.append((args, kwargs))
        owner.critic_optimizer.step = lambda *args, **kwargs: critic_steps.append((args, kwargs))
        before = tuple(parameter.detach().clone() for parameter in policy.parameters())
        critic_before = tuple(parameter.detach().clone() for parameter in critic.parameters())
        full = []
        for spec, store, market in plans:
            collected = collect_bound_episode(policy, store, market, sampling_batch=batch, collector_spec=spec)
            full.append(collected)
            self.assertIsNotNone(collected.episode)
            self.assertEqual(len(collected.decisions), 4)
            self.assertEqual([decision.core_ordinal for decision in collected.decisions], [1, 2, 3, 4])
            self.assertEqual([decision.registered_ordinal for decision in collected.decisions], [0, 1, 2, 3])
            self.assertEqual(collected.execution.final_day.isoformat(), spec.terminal_date)
            self.assertEqual(collected.execution.run_id, market.run_id)
            self.assertEqual(collected.execution.final_day.isoformat(), spec.terminal_date)
            self.assertEqual(collected.episode.final_nav, collected.execution.final_nav)
            self.assertEqual(len(collected.episode.records), len(spec.dates))
            self.assertAlmostEqual(collected.episode.initial_reward + sum(collected.episode.rewards),
                math.log(collected.execution.final_nav/spec.initial_nav), places=9)
            self.assertTrue(all(not hasattr(decision, 'windows') for decision in collected.decisions))
        with self.assertRaisesRegex(ValueError, 'Read-only'):
            owner.update(batch)
        with self.assertRaisesRegex(ValueError, 'Incomplete episode or wrong authoritative terminal close'):
            batch.finish_referenced('ep0', batch.episodes['ep0'].final_nav, '2099-12-31')
        self.assertEqual(batch.phase, 'ready')
        self.assertEqual(set(batch.registrations), {f'ep{i}' for i in range(4)})
        self.assertEqual(set(batch.episodes), {f'ep{i}' for i in range(4)})
        self.assertEqual(owner._updates, 0)
        self.assertEqual((actor_steps, critic_steps), ([], []))
        self.assertTrue(all(torch.equal(saved, parameter) for saved, parameter in zip(before, policy.parameters(), strict=True)))
        self.assertTrue(all(torch.equal(saved, parameter) for saved, parameter in zip(critic_before, critic.parameters(), strict=True)))

        lean_owner = StreamingUpdater(policy, critic, init_identity=owner.init_identity,
            seed=42, chunk_windows=1, max_decisions=4, read_only=True)
        lean_batch = lean_owner.begin_batch('collector-public-four', role='training')
        register_bound_episodes(lean_batch, plans)
        row_refs = []

        def track_rows(*args, **kwargs):
            self.assertTrue(all(row() is None for row in row_refs[-2:]))
            values = prepare_decision_inputs(*args, **kwargs)
            row_refs.extend(ref(row) for row in values.rows)
            return values

        with patch.object(collector, 'prepare_decision_inputs', new=track_rows):
            lean = [collect_bound_episode(policy, store, market, sampling_batch=lean_batch,
                collector_spec=spec, retain_decision_inputs=False) for spec, store, market in plans]

        self.assertEqual(len(row_refs), 32)
        self.assertTrue(all(row() is None for row in row_refs))
        self.assertEqual(sum(len(dec.inputs.rows) for result in full for dec in result.decisions), len(row_refs))
        self.assertEqual(lean_batch.phase, 'ready')
        for spec, old, new in zip((plan[0] for plan in plans), full, lean, strict=True):
            self.assertIs(new.episode, lean_batch.episodes[spec.name])
            self.assertEqual(old.episode.identity, new.episode.identity)
            self.assertEqual((old.execution, old.unresolved_orders, old.terminal_state),
                             (new.execution, new.unresolved_orders, new.terminal_state))
            for before_dec, after_dec in zip(old.decisions, new.decisions, strict=True):
                self.assertEqual((before_dec.core_ordinal, before_dec.registered_ordinal, before_dec.inputs.occupied),
                                 (after_dec.core_ordinal, after_dec.registered_ordinal, after_dec.occupied))
        for (old_record, old_target), (new_record, new_target) in zip(
                batch.referenced_steps(), lean_batch.referenced_steps(), strict=True):
            self.assertIs(old_record.source.store, new_record.source.store)
            self.assertEqual((old_record.source.identity, old_record.window_digest, old_record.identity, old_target),
                             (new_record.source.identity, new_record.window_digest, new_record.identity, new_target))
