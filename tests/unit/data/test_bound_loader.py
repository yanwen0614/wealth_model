"""Mini actual-source generations feed canonical bound batches and Trainer."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from data.bound_loader import LoaderSpec, MetadataSamples, make_bound_loader, make_bound_supervision
from data.dataset import ParquetDataConfig
from data.schema import APPROVED_RAW_FEATURES
from data.training_binding import BindingSpecV2, ReceiptV2, SplitBounds
from data.training_preflight import (
    BuildLimits,
    bind_prepared_dataset,
    build_private_training_generation,
    plan_source_build,
)


class BoundLoaderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/"tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        days = pd.bdate_range("2019-10-10", "2020-12-31")
        frames = []
        for c, rate in enumerate((.001, -.0005, .002)):
            selected = days if c < 2 else days[((days >= "2020-05-14") & (days <= "2020-06-30"))
                                             | (days >= "2020-11-16")]
            t = np.arange(len(selected))
            raw: dict[str, Any] = {name: .2+c*.2+.02*np.sin(t/5) for name in APPROVED_RAW_FEATURES}
            raw.update(code=[f"C{c}"]*len(t), kline_time=selected, is_trading=[True]*len(t))
            raw["open"] = 10*np.exp(rate*t + .001*np.sin(t/7))
            raw["close"] = raw["open"]
            frames.append(pd.DataFrame(raw))
        self.source = self.root/"mini.parquet"
        pq.write_table(pa.Table.from_pandas(pd.concat(frames,ignore_index=True),preserve_index=False),
                       self.source,row_group_size=73)

    def dataset(self, role, *, shuffle=False, drop_last=False, seed=42):
        start, end = (("2020-01-01", "2020-06-30") if role == "training"
                      else ("2020-07-01", "2020-12-31"))
        cfg = ParquetDataConfig(parquet_path=str(self.source), start_date=start, end_date=end,
              normalize="relative",role=role,label_mode="excess",cs_rank=True,mkt_factors=True,
              batch_size=64,num_workers=0,exclude_codes=False)
        loader = LoaderSpec(sampler="random" if shuffle else "sequential",shuffle=shuffle,
                            seed=seed,batch_size=64,drop_last=drop_last)
        plan = plan_source_build(self.source,cfg,BuildLimits(),
              supervised_train_bounds=("2020-01-01","2020-06-30"),
              split_bounds=SplitBounds(start,end,end),loader_spec=loader)
        prepared = build_private_training_generation(plan,generation_ref=self.root/role)
        self.assertEqual(prepared.production.status,"PASS")
        self.assertIsInstance(prepared.spec,BindingSpecV2)
        dataset, receipt = bind_prepared_dataset(prepared,prepared.spec,prepared.generation_digest,expected_role=role)
        assert isinstance(receipt,ReceiptV2)
        self.assertEqual(receipt.role,role)
        return dataset, loader

    def test_actual_loader_plan_and_payload_come_from_same_bundle(self):
        from training.bound_supervision import BoundBatch
        dataset, spec = self.dataset("training",shuffle=True)
        loader = make_bound_loader(dataset,spec)
        assert isinstance(loader.dataset,MetadataSamples)
        with self.assertRaises(ValueError):
            replace(loader.dataset,identity=replace(loader.identity,generation_id="wrong"))
        plan = loader.epoch_plan("training",0)
        assert isinstance(loader.dataset,MetadataSamples)
        self.assertIs(loader.dataset.bound_dataset,dataset)
        self.assertIsInstance(loader,torch.utils.data.DataLoader)
        batches = list(loader)
        self.assertTrue(all(type(b) is BoundBatch for b in batches))
        ids = tuple(s for b in batches for s in b.sample_ids)
        self.assertEqual(ids,plan.sample_ids)
        self.assertEqual(tuple(d for b in batches for d in b.label_dates),plan.label_dates)
        self.assertIsNotNone(loader.rng_end("training",0))
        for batch in batches:
            for j, sample_id in enumerate(batch.sample_ids):
                expected = dataset[int(sample_id)]
                for actual, value in zip(batch.payload, expected, strict=True):
                    np.testing.assert_array_equal(actual[j], value)

    def test_two_epoch_sampler_is_reproducible_and_changes_actual_order(self):
        dataset, spec = self.dataset("training",shuffle=True)
        runs = []
        for _ in range(2):
            loader = make_bound_loader(dataset,spec)
            observed = []
            for epoch in range(2):
                plan = loader.epoch_plan("training",epoch)
                self.assertIsNone(loader.rng_end("training",epoch))
                ids = tuple(s for batch in loader for s in batch.sample_ids)
                self.assertEqual(ids,plan.sample_ids)
                observed.append((ids,plan.loader_rng_start,loader.rng_end("training",epoch)))
            runs.append(observed)
        self.assertEqual(runs[0],runs[1])
        self.assertNotEqual(runs[0][0][0],runs[0][1][0])
        self.assertNotEqual(runs[0][0][1],runs[0][0][2])

    def test_drop_last_is_frozen_and_matches_actual_batch_sampler(self):
        dataset, spec = self.dataset("training",shuffle=True,drop_last=True)
        loader = make_bound_loader(dataset,spec)
        plan = loader.epoch_plan("training",0)
        batches = list(loader)
        self.assertTrue(all(len(b.sample_ids)==spec.batch_size for b in batches))
        self.assertEqual(len(plan.sample_ids),len(dataset)//spec.batch_size*spec.batch_size)
        self.assertEqual(tuple(i for b in batches for i in b.sample_ids),plan.sample_ids)
        self.assertIsNotNone(loader.rng_end("training",0))

    def test_role_spec_generation_and_loader_conflicts_reject(self):
        from data.bound_loader import binding_identity
        from data.training_preflight import BoundDataset
        dataset, spec = self.dataset("training",shuffle=True)
        prepared = dataset.prepared
        for role in (None,"validation"):
            with self.assertRaises(ValueError):
                bind_prepared_dataset(prepared,prepared.spec,prepared.generation_digest,expected_role=role)
        with self.assertRaises(ValueError):
            BoundDataset(dataset.bound,prepared,dataset.batch_size)
        for expected, generation in ((replace(prepared.spec,run_id="other"),prepared.generation_digest),
                                     (prepared.spec,"0"*64)):
            with self.assertRaises(ValueError):
                bind_prepared_dataset(prepared,expected,generation,expected_role="training")
        identity = binding_identity(dataset)
        for field in ("role","spec_id","bundle_id","generation_id","preprocessing_id"):
            bad = replace(identity,**{field:"validation" if field=="role" else "wrong"})
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_bound_loader(dataset,spec,expected_identity=bad)
        for bad in (replace(spec,seed=43),replace(spec,batch_size=32),replace(spec,drop_last=True)):
            with self.assertRaises(ValueError):
                make_bound_loader(dataset,bad)
        for target, name, value in (("sampler","spec",replace(spec,sampler="sequential",shuffle=False)),
                                    ("batch_sampler","drop_last",True)):
            changed = make_bound_loader(dataset,spec)
            setattr(getattr(changed,target),name,value)
            with self.assertRaises(ValueError):
                changed.epoch_plan("training",0)
        loader = make_bound_loader(dataset,spec)
        with self.assertRaises(ValueError):
            loader.epoch_plan("validation",0)
        assert loader.generator is not None
        loader.generator.manual_seed(43)
        with self.assertRaisesRegex(ValueError,"RNG changed"):
            loader.epoch_plan("training",0)

    def test_v2_protocol_dates_and_immutable_loader_flags_fail_before_source_decode(self):
        cfg = ParquetDataConfig(parquet_path=str(self.source),start_date="2020-06-01",end_date="2020-12-31",
              role="validation",normalize="relative",label_mode="excess",cs_rank=True,mkt_factors=True,
              batch_size=64,num_workers=0,exclude_codes=False)
        with self.assertRaisesRegex(ValueError,"validation must follow"):
            plan_source_build(self.source,cfg,BuildLimits(),supervised_train_bounds=("2020-01-01","2020-06-30"),
                              split_bounds=SplitBounds("2020-06-01","2020-12-31","2020-12-31"))
        invalid: tuple[dict[str,Any], ...] = ({"num_workers":1},{"pin_memory":True},{"sampler":"random","shuffle":False})
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises((TypeError,ValueError)):
                LoaderSpec(**changes)

    def test_source_metadata_and_labels_are_independent_copies(self):
        dataset, _ = self.dataset("validation")
        ids = ("0",str(len(dataset)-1))
        dates = dataset.label_dates(ids)
        self.assertEqual(dates,tuple(dataset.bound.sample(int(i)).label_date for i in ids))
        self.assertNotEqual(dates[0],dataset.bound.sample(0).end_date)
        for sample_id in ids:
            trace = dataset.bound.sample(int(sample_id))
            self.assertGreaterEqual(trace.label_date,"2020-07-01")
            self.assertLessEqual(trace.end_date,"2020-12-31")
        context = dataset.bound.bundle.index.get("context")
        assert context is not None
        self.assertTrue(context[:59].all())
        returns = dataset.label_returns(ids)
        expected = np.asarray([dataset[int(i)][2].item() for i in ids],dtype=np.float32)
        np.testing.assert_array_equal(returns,expected)
        returns.fill(9)
        np.testing.assert_array_equal(dataset.label_returns(ids),expected)
        metadata = dataset.preprocessing_metadata
        metadata["normalize"] = "fake"
        self.assertEqual(dataset.preprocessing_metadata["normalize"],"relative")
        for bad in (("00",),("+1",),("-1",),("1.0",)):
            with self.assertRaises(ValueError):
                dataset.label_dates(bad)

    def test_actual_trainer_rejects_wrong_dates_missing_batch_and_unknown_rng(self):
        from criterion.emd_loss import EMDLoss
        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer
        from training.factory import build_optimizer_scheduler
        from training.trainer import Trainer

        train, train_spec = self.dataset("training",shuffle=True)
        val, val_spec = self.dataset("validation")
        for problem in ("wrong_dates","missing_batch","unknown_rng","unknown_start"):
            a,b = make_bound_loader(train,train_spec),make_bound_loader(val,val_spec)
            supervision = make_bound_supervision(a,b)
            log = self.root/problem
            log.mkdir()
            cfg = {"run_log_dir":str(log),"DEVICE":"cpu","EPOCHS":1,"num_classes":52,
                   "BINS":train.preprocessing_metadata["bins"],"EARLY_STOP_METRIC":"rank_ic","EARLY_STOP_MODE":"max",
                   "SEED":42,"LEARNING_RATE":1.2e-3,"WEIGHT_DECAY":1e-5,"scheduler":"CosineWarmup",
                   "CNNTransformerConfig":{"featurenum":80,"seq_len":60}}
            torch.manual_seed(42)
            model = CNNTransformer(ModelConfig(featurenum=80,seq_len=60,num_classes=52,d_model=8,nhead=2,
                  cnn_out_channels=8,cnn_kernel_sizes=[1],num_encoder_layers=1,dropout_rate=0.,gate_head=False))
            optimizer,scheduler = build_optimizer_scheduler(model,cfg)
            if problem == "unknown_rng":
                supervision = replace(supervision,rng_end_provider=lambda role,epoch: None)
            if problem == "unknown_start":
                provider = supervision.plan_provider
                supervision = replace(supervision,plan_provider=lambda role,epoch,_p=provider:
                                      replace(_p(role,epoch),loader_rng_start=None))
            trainer = Trainer(model,cfg,a,b,EMDLoss(num_classes=52),optimizer,scheduler,bound_supervision=supervision)
            if problem not in ("unknown_rng","unknown_start"):
                def faulty(_problem=problem,_loader=b):
                    first = True
                    for batch in _loader:
                        if first:
                            first = False
                            if _problem == "missing_batch":
                                continue
                            batch = replace(batch,label_dates=("2020-07-02",)*len(batch.sample_ids))
                        yield batch
                trainer.val_loader = cast(Any,faulty())
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                trainer.train()
            self.assertFalse(trainer.bound_completed)
            self.assertNotEqual(trainer.bound_receipts[-1]["status"],"completed")
            self.assertFalse((log/"best_model.pth").exists())

    def test_real_cnn_trainer_step_rankic_receipts_and_checkpoint(self):
        from criterion.emd_loss import EMDLoss
        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer
        from training.factory import build_optimizer_scheduler
        from training.trainer import Trainer

        train, train_spec = self.dataset("training",shuffle=True)
        val, val_spec = self.dataset("validation")
        a, b = make_bound_loader(train,train_spec), make_bound_loader(val,val_spec)
        supervised = make_bound_supervision(a,b)
        self.assertEqual(a.identity.preprocessing_id,b.identity.preprocessing_id)
        torch.manual_seed(42)
        model = CNNTransformer(ModelConfig(featurenum=80,seq_len=60,num_classes=52,d_model=8,nhead=2,
              cnn_out_channels=8,cnn_kernel_sizes=[1],num_encoder_layers=1,dropout_rate=0.,gate_head=False))
        before = {name: p.detach().clone() for name,p in model.fc_cls.named_parameters()}
        auxiliary = {name: p.detach().clone() for name,p in model.fc_reg.named_parameters()}
        cfg = {"run_log_dir":str(self.root),"DEVICE":"cpu","EPOCHS":1,"num_classes":52,
               "BINS":train.preprocessing_metadata["bins"],"EARLY_STOP_METRIC":"rank_ic","EARLY_STOP_MODE":"max",
               "SEED":42,"LEARNING_RATE":1.2e-3,"WEIGHT_DECAY":1e-5,"scheduler":"CosineWarmup","WARMUP_EPOCHS":3,
               "CNNTransformerConfig":{"featurenum":80,"seq_len":60}}
        optimizer, scheduler = build_optimizer_scheduler(model,cfg)
        with patch("torch.cuda.is_available",side_effect=AssertionError("GPU probe forbidden")):
            trainer = Trainer(model,cfg,a,b,EMDLoss(num_classes=52),optimizer,scheduler,bound_supervision=supervised)
        trainer.train()
        self.assertTrue(trainer.bound_completed)
        self.assertGreater(trainer.global_step,0)
        self.assertTrue(any(not torch.equal(p,before[n]) for n,p in model.fc_cls.named_parameters()))
        self.assertTrue(all(torch.equal(p,auxiliary[n]) and p.grad is None for n,p in model.fc_reg.named_parameters()))
        self.assertEqual([r["status"] for r in trainer.bound_receipts],["completed","completed"])
        saved = torch.load(self.root/"best_model.pth",weights_only=True)
        self.assertEqual(saved["config"]["bound_supervision"]["global_step"],trainer.global_step)
        self.assertGreater(trainer.bound_rank_ics[0]["valid_dates"],0)
        for loader, dataset, receipt in zip((a,b),(train,val),trainer.bound_receipts,strict=True):
            ids, dates = loader.yielded_sample_ids, loader.yielded_label_dates
            self.assertEqual(dates,dataset.label_dates(ids))
            actual_order = hashlib.sha256(json.dumps(ids,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
            self.assertEqual(receipt["order_sha256"],actual_order)
            self.assertEqual(receipt["count"],len(ids))
            self.assertIsNotNone(receipt["loader_rng_start"])
            self.assertIsNotNone(receipt["loader_rng_end"])
            self.assertEqual(dataset.bound.bundle.index.codes,("C0","C1","C2"))
            self.assertFalse((dataset.bound.bundle.index.get("window_code_ids") == 2).any())
        evidence = Path(__file__).resolve().parents[3]/"tmp"/"bound_loader_mini_evidence"/self.root.name
        evidence.mkdir(parents=True)
        for role in ("training","validation"):
            shutil.copytree(self.root/role,evidence/role)
        shutil.copyfile(self.source,evidence/"fixture.parquet")
        shutil.copyfile(self.root/"best_model.pth",evidence/"best_model.pth")
        report = {"seed":42,"model":{"F":80,"T":60,"d_model":8,"kernel":[1],"layers":1},
                  "global_step":trainer.global_step,"epoch":saved["epoch"],
                  "receipts":trainer.bound_receipts,"rank_ic":trainer.bound_rank_ics,
                  "training_ids":a.yielded_sample_ids,"training_dates":a.yielded_label_dates,
                  "validation_ids":b.yielded_sample_ids,"validation_dates":b.yielded_label_dates,
                  "checkpoint_sha256":hashlib.sha256((evidence/"best_model.pth").read_bytes()).hexdigest(),
                  "checkpoint_bytes":(evidence/"best_model.pth").stat().st_size,
                  "credit":"random CPU mini smoke; not production safe init/economic success"}
        (evidence/"evidence.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("BOUND_MINI_EVIDENCE",str(evidence))


if __name__ == "__main__":
    unittest.main()
