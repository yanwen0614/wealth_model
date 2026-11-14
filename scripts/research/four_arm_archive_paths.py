"""Explicit sealed-archive roles; never used by live execution bindings."""
import csv
import re
from pathlib import Path, PurePosixPath

from scripts.research import four_arm_study as study

VERSION = 'four_arm_sealed_archive_v1'
SPEC_FIELDS = {'archive_root', 'generation_relative', 'original_root', 'fold', 'role',
               'execution_head', 'manifest_sha256', 'catalog_sha256', 'source_map_sha256'}


def source_key(value):
    """Normalize Windows separator syntax and drive letter only, never path case."""
    study.require(isinstance(value, str) and bool(value), 'archive source must be absolute text')
    windows = bool(re.match(r'^[A-Za-z]:[/\\]', value))
    text = value.replace('\\', '/') if windows else value
    study.require(windows or text.startswith('/'), 'archive source must be absolute')
    study.require('\\' not in text and '\x00' not in text and
                  all(p not in ('.', '..', '') for p in text.split('/')[1:]), 'archive source syntax')
    return text[0].upper() + text[1:] if windows else text


def relative_key(value):
    study.require(isinstance(value, str) and bool(value) and '\\' not in value and ':' not in value,
                  'archive relative payload syntax')
    path = PurePosixPath(value)
    study.require(not path.is_absolute() and all(p not in ('', '.', '..') for p in value.split('/')),
                  'archive relative payload escaped')
    return value


def checksum(value):
    study.require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'archive checksum syntax')
    return value


class SealedGeneration:
    def __init__(self, spec):
        study.require(set(spec) == SPEC_FIELDS, 'archive generation specification fields')
        self.spec = dict(spec)
        study.require(spec['fold'] in study.FOLDS and spec['role'] in ('gate1', 'four_arm'), 'archive fold/role')
        study.require(re.fullmatch('[0-9a-f]{40}', spec['execution_head']), 'archive execution head')
        self.original = source_key(spec['original_root'])
        self.relative = relative_key(spec['generation_relative'])
        study.require(Path(spec['archive_root']).is_absolute(), 'archive root must be absolute')
        self.archive = Path(spec['archive_root']).resolve(strict=True)
        self.root = self.contained(self.relative)
        study.require(self.root.name == self.original.rsplit('/', 1)[1], 'archive generation name differs')
        catalog = self.archive / 'SHA256SUMS.csv'
        study.require(study.sha(catalog) == checksum(spec['catalog_sha256']), 'archive catalog pin differs')
        with catalog.open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            study.require(reader.fieldnames == ['relative_path', 'bytes', 'sha256'], 'archive catalog fields')
            self.catalog = {}
            for row in reader:
                name = relative_key(row['relative_path'])
                study.require(name not in self.catalog, 'duplicate archive catalog payload')
                size = row['bytes']
                study.require(isinstance(size, str) and size.isdecimal(), 'archive catalog size')
                self.catalog[name] = (int(size), checksum(row['sha256']))
        map_name = 'provenance/source_map.json'
        map_path = self.payload(map_name)
        study.require(study.sha(map_path) == checksum(spec['source_map_sha256']), 'archive source map pin differs')
        self.mapping, targets = {}, set()
        for entry in study.read_json(map_path)['entries']:
            key, target = source_key(entry['source']), relative_key(entry['relative_path'])
            study.require(key not in self.mapping and target not in targets, 'duplicate/ambiguous archive mapping')
            study.require(type(entry['bytes']) is int and entry['bytes'] >= 0 and
                          self.catalog.get(target) == (entry['bytes'], checksum(entry['sha256'])),
                          'archive map/catalog binding differs')
            self.mapping[key] = target
            targets.add(target)
        self.verify_generation()

    def contained(self, relative):
        declared = self.archive / relative_key(relative)
        path = declared.resolve(strict=True)
        study.require(path.is_relative_to(self.archive) and path == declared.absolute(),
                      'archive payload escaped root or aliased another payload')
        return path

    def payload(self, relative):
        path = self.contained(relative)
        study.require(path.is_file() and relative in self.catalog, 'archive payload missing from catalog')
        size, digest = self.catalog[relative]
        study.require(path.stat().st_size == size and study.sha(path) == digest, 'archive payload size/SHA differs')
        return path

    def mapped_payload(self, source, expected_relative):
        target = self.mapping.get(source_key(source))
        study.require(target == expected_relative, 'archive source unmapped or wrong generation/arm/payload')
        return self.payload(target)

    def verify_generation(self):
        study.require(study.sha(self.archive / 'SHA256SUMS.csv') == self.spec['catalog_sha256'] and
                      study.sha(self.payload('provenance/source_map.json')) == self.spec['source_map_sha256'],
                      'archive catalog/map changed during proof')
        manifest = self.mapped_payload(self.original + '/manifest.json', self.relative + '/manifest.json')
        study.require(study.sha(manifest) == checksum(self.spec['manifest_sha256']), 'archive producer manifest pin differs')
        original = study.read_json(manifest)['files']
        files = {p.replace('\\', '/'): h for p, h in original.items()}
        study.require(len(files) == len(original), 'archive manifest path alias collision')
        for relative, digest in files.items():
            relative_key(relative)
            path = self.mapped_payload(self.original + '/' + relative, self.relative + '/' + relative)
            study.require(path.is_relative_to(self.root) and study.sha(path) == checksum(digest),
                          'archive producer payload differs')
        study.require('code_identity.json' in files, 'archive producer code identity missing')
        code = study.read_json(self.root / 'code_identity.json')
        code = code.get('reused_gate', code)
        study.require(code['execution_git_head'] == self.spec['execution_head'], 'archive producer execution head differs')


class ArchiveResolver:
    def __init__(self, specifications):
        study.require(isinstance(specifications, list) and specifications, 'explicit archive generations required')
        self.generations = [SealedGeneration(s) for s in specifications]
        study.require(len({g.original for g in self.generations}) == len(self.generations) and
                      len({g.root for g in self.generations}) == len(self.generations),
                      'duplicate/ambiguous archive generation')
        self.used = set()

    def generation(self, root):
        key = source_key(str(root))
        matches = [g for g in self.generations if key in (g.original, source_key(str(g.root)))]
        study.require(len(matches) == 1, 'archive generation not explicitly pinned')
        return matches[0]

    def reference_root(self, reference, fold, arm, *, gate1=False):
        generation = self.generation(reference['root'])
        spec = generation.spec
        study.require(spec['fold'] == fold and reference['manifest_sha256'] == spec['manifest_sha256'],
                      'archive reference fold/manifest differs')
        study.require(arm in (('A', 'A_deg') if spec['role'] == 'gate1' else study.ARMS) and
                      (not gate1 or spec['role'] == 'gate1'), 'archive reference arm/role differs')
        generation.verify_generation()
        self.used.add(generation.original)
        return generation.root

    def saved_ledger(self, root, arm, source):
        generation = self.generation(root)
        allowed = ('A', 'A_deg') if generation.spec['role'] == 'gate1' else study.ARMS
        study.require(arm in allowed and source_key(source) == generation.original + f'/{arm}/ledger.jsonl',
                      'archive union source role differs')
        return generation.mapped_payload(source, generation.relative + f'/{arm}/ledger.jsonl')

    def require_role(self, root, role):
        study.require(self.generation(root).spec['role'] == role, 'archive generation role differs from study node')

    def bindings(self):
        return [dict(g.spec) for g in self.generations if g.original in self.used]
