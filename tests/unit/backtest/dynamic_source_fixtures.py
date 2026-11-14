"""小文件source-first接线夹具；context边界替身不声明真实准备/owner认证。"""
from pathlib import Path

import numpy as np

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_artifacts import write


def reference(path):
    return {'path': str(Path(path).resolve()), 'sha256': study.sha(path)}


class SourceFirstFixture:
    def __init__(self, root):
        self.root = root
        self.inventory = {}
        self.artifacts = {}
        self.generations = []
        self.training()
        path = root / 'inventory.json'
        write(path, {'files': self.inventory})
        manifest = root / 'input_manifest.json'
        write(manifest, {'files': [{'path': 'inventory.json', 'sha256': study.sha(path)}]})
        self.origin = {'inventory': reference(path), 'manifest': reference(manifest)}
        benchmark = root / 'benchmark.parquet'
        benchmark.write_bytes(b'finite benchmark boundary fixture, not market input')
        index_ref = root / 'benchmark_reference.json'
        write(index_ref, {'fixture': 'NO_REAL_BENCHMARK'})
        self.benchmark = {'snapshot': reference(benchmark), 'reference': reference(index_ref)}
        self.generator = root / 'generator_boundary.json'
        write(self.generator, {'fixture': 'NOT_AN_APPROVED_CONTEXT_GENERATOR'})
        self.generator_source = root / 'finite_context_boundary.py'
        self.generator_source.write_text('# finite metadata producer boundary\n', encoding='utf-8')

    def training(self):
        for fold in study.FOLDS:
            window = study.windows(fold)
            days = [window['test_start'], window['test_end']]
            folder = self.root / 'old_inputs' / fold
            folder.mkdir(parents=True)
            checkpoint = folder / 'best_model.pth'
            checkpoint.write_bytes(b'finite inherited reference, never a model load')
            predictions = folder / 'preds.npz'
            np.savez(predictions, dates=np.asarray(days, dtype='datetime64[D]'), codes=np.asarray(['000001.SZ'] * 2), exp_ret=np.ones(2))
            identity = {'fold': window, 'fold_set': 'v2', 'train_protocol': 'half_year', 'seed': 42,
                'featurenum': 80, 'seq_len': 60, 'normalize': 'relative', 'predicted_horizon': 10,
                'label_mode': 'excess', 'git_head': 'e' * 40,
                'parquet': {'row_count': 12404539, 'path': 'fixture_20260930.parquet', 'size': 1}}
            for kind in ('train', 'val', 'test'):
                identity[kind + '_window'] = {'start': window[kind + '_start'], 'end': window[kind + '_end']}
            identity['test_window']['read'] = False
            write(folder / 'identity.json', identity)
            refs = {'predictions': reference(predictions), 'checkpoint': reference(checkpoint),
                    'run_identity': reference(folder / 'identity.json')}
            config = {'SEED': 42, 'NORMALIZE': 'relative', 'HORIZON': 10, 'SEQ_LEN': 60, 'LABEL_MODE': 'excess',
                      'preprocessing': {'featurenum': 80, 'feature_cols_out': ['fixture'] * 80}}
            config.update({kind.upper() + '_' + edge.upper(): window[kind + '_' + edge]
                           for kind in ('train', 'val') for edge in ('start', 'end')})
            write(folder / 'config.json', config)
            meta = {'train_identity': {**identity, 'source_run_identity_sha256': refs['run_identity']['sha256'],
                    'source_train_git_head': identity['git_head']}, 'completed': True, 'coverage': 'full_calendar',
                'sampling': 'none', 'purpose': 'trading_inference', 'require_labels': False,
                'preds_sha256': refs['predictions']['sha256'], 'checkpoint_sha256': refs['checkpoint']['sha256'],
                'train_identity_sha256': refs['run_identity']['sha256'], 'parquet_size': 1,
                'declared_window': {'start': days[0], 'end': days[1]}, 'per_day_counts': dict.fromkeys(days, 1),
                'first_signal_date': days[0], 'last_signal_date': days[1], 'label_mode': 'excess', 'horizon': 10, 'y_ret_type': 'open_open'}
            write(folder / 'meta.json', meta)
            refs.update({'config': reference(folder / 'config.json'), 'metadata': reference(folder / 'meta.json')})
            self.artifacts[fold] = refs
            aliases = {'predictions': 'preds', 'metadata': 'meta', 'checkpoint': 'checkpoint', 'config': 'config', 'run_identity': 'identity'}
            for role, suffix in aliases.items():
                ref = refs[role]
                saved = study.file_stat(ref['path'])
                self.inventory[fold + '/' + suffix] = {'canonical_path': ref['path'], 'sha256': ref['sha256'],
                    'exists': True, 'stable': True, 'before': saved, 'after': saved}

    def prepare_boundary(self, recipe_ref, stage_ref, out):
        """替换DB/context worker边界；其余materialize/复制/训练链/闭包/发布均用真实代码。"""
        recipe = study.read(study.checked(recipe_ref))
        stage = study.read(study.checked(stage_ref))
        self.stage_ref = stage_ref
        self.stage = stage
        out.mkdir()
        folds = {}
        for fold in study.FOLDS:
            folder = out / fold
            folder.mkdir()
            spec = {'fold': fold, 'windows': study.windows(fold), 'main_dates': [study.windows(fold)['test_start'],
                study.windows(fold)['test_end']], 'artifacts': stage['artifacts'][fold], 'benchmark': stage['benchmark'],
                'context_generator': reference(self.generator), 'raw_codes': ['000001.SZ']}
            for key in ('states', 'actions', 'actions_history', 'benchmark_curve'):
                write(folder / (key + '.json'), {'fixture': key})
                spec[key] = reference(folder / (key + '.json'))
            owner = folder / 'owner_fixture.json'
            write(owner, {'fixture': 'NOT_REAL_PREPARATION_OWNER'})
            seal = {'parent_source_stage': stage_ref, 'owner': reference(owner),
                    'generator_files': {'finite_context_boundary.py': reference(self.generator_source)}}
            write(folder / 'context_seal.json', seal)
            spec['context_seal'] = reference(folder / 'context_seal.json')
            prepared = folder / 'prepared.json'
            write(prepared, spec)
            folds[fold] = reference(prepared)
        closure = {'schema': 'dynamic_certification_closure_v1', 'training_inventory': recipe['training_inventory'], 'folds': folds}
        self.closure = closure
        return closure

    @staticmethod
    def context_boundary(spec):
        paths = {key: study.checked(spec[key]) for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve')}
        return paths, study.read(paths['context_seal'])
