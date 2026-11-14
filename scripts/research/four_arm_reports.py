"""Raw-evidence capture and immutable report loading for a fixed study."""
from collections import Counter
from pathlib import Path

from scripts.research import four_arm_study as study
from scripts.research.four_arm_proof import required_files


def read_rows(root, relative):
    import json
    with (root / relative).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def capture_outcome(outcome, payload, folder):
    from scripts.research.four_arm_evidence import json_value
    from scripts.research.halfyear_gate1_run import write_json
    snapshots = [json_value(s) for s in outcome.result.account_snapshots]
    with (folder / 'all_snapshots.jsonl').open('x', encoding='utf-8') as handle:
        import json
        for row in snapshots:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    payload.update({'buffer_evaluation': json_value(outcome.buffer_evaluation),
                    'account_semantics': json_value(outcome.account_semantics),
                    'end_state': json_value(outcome.end_state)})
    write_json(folder / 'capture_identity.json', {'snapshots': len(snapshots), 'source': 'outcome.account_snapshots'})


def read_bound_reports(plan, references, *, visited=frozenset(), archive=None):
    """Read only pinned full generations. Absent nodes remain absent in the summary."""
    study.validate_plan(plan)
    study.require(set(references) <= {f'{f}:{a}' for f in study.FOLDS for a in study.ARMS}, 'unknown report ref')
    reports, bindings = {}, {}
    for node, reference in references.items():
        fold, arm = node.split(':')
        root = (archive.reference_root(reference, fold, arm) if archive is not None
                else Path(reference['root']).resolve(strict=True))
        marker = (node, str(root))
        study.require(marker not in visited, 'cyclic report reference')
        allowed = {plan['nodes'][node]['generation']}
        if arm == 'A':
            allowed.add(plan['nodes'][fold + ':B']['generation'])
        study.require(root.name in allowed, 'report generation replacement')
        manifest = root / 'manifest.json'
        study.require(study.sha(manifest) == reference['manifest_sha256'], 'report manifest drift')
        original_entries = study.read_json(manifest)['files']
        entries = {k.replace('\\', '/'): v for k, v in original_entries.items()}
        study.require(len(entries) == len(original_entries), 'report path alias collision')
        for relative, checksum in entries.items():
            path = (root / relative).resolve(strict=True)
            study.require(path.is_relative_to(root) and study.sha(path) == checksum, 'report file drift')
        required = {'input_identity.json', 'code_identity.json', 'verdict.json', 'execution_inputs.json',
                    'execution_context.json',
                    f'{arm}_report.json', f'{arm}_union.json', f'{arm}/ledger.jsonl',
                    f'{arm}/nav.jsonl', f'{arm}/trades_raw.jsonl', f'{arm}/orders.jsonl', f'{arm}/run.json'}
        is_gate1 = fold != 'F1' and root.name == plan['nodes'][fold + ':G-A']['generation']
        if archive is not None:
            archive.require_role(root, 'gate1' if is_gate1 else 'four_arm')
        required |= required_files(arm, gate1=is_gate1)
        if fold == 'F1':
            required.discard('study_plan.json')
            required.discard('benchmark_reference.json')
            required.discard('benchmark_source/000300.SH.parquet')
            if plan['descriptor']['f1_coverage'] is None:
                required.add('F1_EXACT_SOURCE_COVERAGE_PIN')
        # A reused from G-A is linked by a separately pinned immutable reference, never copied.
        if arm == 'A' and 'A_reference.json' in entries:
            linked = study.read_json(root / 'A_reference.json')
            child_reports, child_bindings = read_bound_reports(
                plan, {node: linked}, visited=visited | {marker}, archive=archive)
            reports.update(child_reports)
            bindings.update(child_bindings)
            continue
        if not required <= set(entries):
            study.require('verdict.json' in entries, 'failure reference lacks verdict')
            reports[node] = {'generation_complete': False, 'failure': study.read_json(root / 'verdict.json'),
                             'missing_evidence_files': sorted(required - set(entries))}
            bindings[node] = {'root': str(root), 'manifest_sha256': reference['manifest_sha256'],
                               'same_execution_files': False,
                               'comparison_scope': 'incomplete evidence only'}
            continue
        identity = study.read_json(root / 'input_identity.json')
        code = study.read_json(root / 'code_identity.json')
        study.require(identity['metadata']['fold'] == fold, 'report fold mismatch')
        from scripts.research.four_arm_reference import bind_sources
        bind_sources(plan, fold, study.read_json(root / 'execution_inputs.json'))
        contexts = study.read_json(root / 'execution_context.json')
        study.require(contexts.get(arm) and contexts[arm] == contexts.get('A'), 'report arm context differs')
        from scripts.research.four_arm_proof import (
            verify_contract,
            verify_f1_coverage,
            verify_gate1,
            verify_raw,
            verify_report_totals,
        )
        if fold == 'F1':
            relations = verify_f1_coverage(plan, root, reference['manifest_sha256'], code)
        elif is_gate1:
            _, _, source_saved = verify_gate1(plan, fold, reference, code, archive=archive)
            relations = source_saved['verified_source_relations']
        else:
            relations = verify_contract(plan, fold, arm, root, code, identity)
            dependency = study.read_json(root / 'gate1_reference.json')
            study.require(dependency['fold'] == fold and dependency['plan_sha256'] == plan['plan_sha256'],
                          'wrong per-fold G-A dependency')
            _, _, saved_gate = verify_gate1(plan, fold, dependency, code, archive=archive)
            study.require(contexts[arm] == saved_gate['execution_context.json']['A'], 'G-A consumed context differs')
        expected = plan['descriptor']['inputs'][fold]['artifacts']
        actual = {str(Path(k).resolve()).casefold(): v for k, v in identity['hashes'].items()}
        for kind in ('preds', 'metadata', 'checkpoint', 'identity'):
            artifact = expected[kind]
            study.require(actual.get(str(Path(artifact['path']).resolve()).casefold()) == artifact['sha256'],
                          'report input replacement')
        report = study.read_json(root / f'{arm}_report.json')
        study.require(report['arm'] == arm, 'report arm mismatch')
        run = study.read_json(root / f'{arm}/run.json')
        study.require(report['data_fingerprint'] == run['data_fingerprint'], 'report data identity differs')
        study.require(run['strategy_factory'] is None if arm == 'A' else
                      run['policy'] == plan['policies'][arm], 'report policy mismatch')
        orders = read_rows(root, f'{arm}/orders.jsonl')
        nav, ledger, trades = (read_rows(root, f'{arm}/{name}.jsonl') for name in ('nav', 'ledger', 'trades_raw'))
        report['coverage_complete'] = (report.get('coverage_complete') is True and
            [r['date'] for r in nav] == sorted(identity['metadata']['per_day_counts']) and
            sorted({r['trading_date'] for r in ledger}) == contexts[arm]['calendar'] and bool(trades))
        report['orders'] = {**report.get('orders', {}), 'total': len(orders),
                            'statuses': dict(Counter(o['status'] for o in orders))}
        report['union'] = study.read_json(root / f'{arm}_union.json')
        runtime = study.read_json(root / 'runtime_identity.json').get(arm, {})
        report.update(verify_raw(root, arm, identity, contexts[arm], runtime=runtime, archive=archive))
        verified_metrics = verify_report_totals(root, arm, report, identity, contexts[arm], plan=plan)
        report['declared_metrics'] = {k: report[k] for k in verified_metrics}
        report.update(verified_metrics)
        report['proof_verified'] = True
        verdict = study.read_json(root / 'verdict.json')
        report['generation_verdict'] = verdict
        report['generation_complete'] = verdict.get('completion') == 'COMPLETE' and verdict.get('verdict') == 'PASS'
        actual_code = code.get('reused_gate', code)
        core = plan['descriptor']['core']
        study.require(actual_code['core_installed_sources'] == core['sources'] and
                      actual_code['core_wheels'] == core['wheels'] and
                      actual_code['dependency_versions'] == core['dependencies'], 'report dependency identity mismatch')
        files = {**actual_code['files'], **code.get('driver_files', {})}
        bindings[node] = {'root': str(root), 'manifest_sha256': reference['manifest_sha256'],
            'source_relations': relations,
            'execution_head': actual_code['execution_git_head'],
            'same_execution_files': files == plan['descriptor']['execution_files'],
            'different_files': sorted(k for k in set(files) | set(plan['descriptor']['execution_files'])
                if files.get(k) != plan['descriptor']['execution_files'].get(k)),
            'comparison_scope': 'observed policy performance; no claim of identical execution snapshots'}
        reports[node] = report
    return reports, bindings
