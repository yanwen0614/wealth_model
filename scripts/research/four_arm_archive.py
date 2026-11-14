"""Read sealed producer generations and write a separately identified consumer summary."""
import argparse
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.research import four_arm_study as study
from scripts.research.four_arm_archive_paths import VERSION, ArchiveResolver
from scripts.research.four_arm_reports import read_bound_reports


def consumer_identity():
    """Fingerprint static absolute local Python sources, not an external dependency lock."""
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.run(['git', *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    sources, exclusions = {}, {}
    for key, module in tuple(sys.modules.items()):
        names = (key, inspect.getattr_static(module, '__name__', ''))
        project = any(isinstance(name, str) and (name in ('scripts', 'backtest') or
                      name.startswith(('scripts.', 'backtest.'))) for name in names)
        filename = inspect.getattr_static(module, '__file__', None)
        is_path = isinstance(filename, (str, Path))
        study.require(not project or is_path, 'archive consumer project module lacks static source: ' + key)
        if not is_path:
            exclusions[key] = {'reason': 'no_static_python_source'}
            continue
        candidate = Path(filename)
        study.require(not project or candidate.is_absolute(), 'archive consumer project source must be absolute: ' + key)
        if not candidate.is_absolute():
            exclusions[key] = {'reason': 'relative_file', 'declared_file': str(filename)}
            continue
        path = candidate.resolve()
        if project:
            study.require(path.is_relative_to(root), 'archive consumer project module loaded from another tree: ' + key)
        study.require(not project or path.suffix.lower() == '.py', 'archive consumer project module lacks Python source: ' + key)
        if path.suffix.lower() == '.py' and path.is_relative_to(root):
            study.require(path.is_file(), 'archive consumer local source missing: ' + key)
            sources[path.relative_to(root).as_posix()] = study.sha(path)
    return {'consumer_head': git('rev-parse', 'HEAD'), 'consumer_dirty': bool(git('status', '--porcelain')),
            'loaded_source_sha256': sources, 'resolver_version': VERSION,
            'external_source_exclusions': exclusions, 'dependency_reproducibility_claimed': False,
            'loaded_source_scope': 'static_absolute_python_sources_under_consumer_root'}


def summarize_archive(source):
    study.require(set(source) == {'plan', 'plan_file_sha256', 'plan_sha256', 'references', 'archives'},
                  'archive summary input fields')
    study.require(study.sha(source['plan']) == source['plan_file_sha256'], 'archive study plan file pin differs')
    plan = study.validate_plan(study.read_json(source['plan']))
    study.require(plan['plan_sha256'] == source['plan_sha256'], 'archive semantic plan pin differs')
    resolver = ArchiveResolver(source['archives'])
    before = consumer_identity()
    reports, bindings = read_bound_reports(plan, source['references'], archive=resolver)
    after = consumer_identity()
    study.require(before['consumer_head'] == after['consumer_head'] and
                  before['consumer_dirty'] == after['consumer_dirty'] and
                  all(after['loaded_source_sha256'].get(p) == h for p, h in before['loaded_source_sha256'].items()),
                  'archive consumer source changed during proof')
    # Recheck the sealed inputs after all proof consumers finish; no rewritten manifests.
    for generation in resolver.generations:
        generation.verify_generation()
    study.require(study.sha(source['plan']) == source['plan_file_sha256'], 'archive study plan changed during proof')
    return {**study.summarize(plan, reports), 'bindings': bindings, 'consumer': after,
            'archive_input_sha256': study.digest(source), 'producer_archives': resolver.bindings(),
            'plan_file_sha256': source['plan_file_sha256'],
            'proof_scope': 'full existing producer proof; explicit sealed archive source roles'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='pinned plan, report references and sealed archive specifications')
    parser.add_argument('--generation', required=True)
    args = parser.parse_args(argv)
    study.require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.generation)), 'archive summary generation')
    root = Path(__file__).resolve().parents[2]
    base = root / 'tmp' / 'four_arm_archive'
    for path in (root / 'tmp', base, base / args.generation):
        study.require(path.resolve() == path.absolute(), 'escaped archive summary output')
    base.mkdir(parents=True, exist_ok=True)
    out = base / args.generation
    out.mkdir(exist_ok=False)
    try:
        input_sha = study.sha(args.input)
        result = summarize_archive(study.read_json(args.input))
        study.require(study.sha(args.input) == input_sha, 'archive summary input changed during proof')
        result['input_file_sha256'] = input_sha
    except Exception as exc:
        with (out / 'error.json').open('x', encoding='utf-8') as handle:
            json.dump({'status': 'ERROR', 'error_type': type(exc).__name__, 'error': str(exc)}, handle)
        raise
    with (out / 'summary.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
