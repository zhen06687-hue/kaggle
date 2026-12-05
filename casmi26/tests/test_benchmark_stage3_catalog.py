"""Small real benchmark subprocess and strict development/scope boundaries."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

from src.retrieval.candidate_db import SourceSpec, load_sources, sha256_file


_spec = importlib.util.spec_from_file_location(
    'benchmark_stage3_catalog', Path(__file__).resolve().parents[1] / 'scripts/benchmark_stage3_catalog.py')
benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark)


def source(tmp_path, name, smiles):
    path = tmp_path / (name + '.smi')
    path.write_text('\n'.join(smiles) + '\n')
    private = name == 'train'
    return SourceSpec(name=name, path=str(path), sha256=sha256_file(path),
                      provenance_url='https://example.org/authored-fixtures',
                      license_id='competition-private' if private else 'CC0-1.0',
                      license_url='https://example.org/fixture-license', license_reviewed=True,
                      training_allowed=True, redistribution_allowed=True, review_date='2026-12-04',
                      redistribution_scope='private_competition' if private else 'public',
                      snapshot_metadata={'license_evidence': [{'sha256': 'a' * 64}]})


def test_sampling_is_bounded_deterministic_and_keeps_parent_license_scope(tmp_path):
    original = source(tmp_path, 'train', ['C' * (index + 1) for index in range(30)])
    folders = [tmp_path / 'first', tmp_path / 'second']
    samples = []
    for folder in folders:
        folder.mkdir()
        derived, report = benchmark.sample_source(original, folder, sample_records=4, scan_records=10,
                                                   seed=42, deadline=time.perf_counter() + 5)
        samples.append(Path(derived.path).read_bytes())
        derived.validate()
        assert report['scanned_records'] == 10 and report['sampled_records'] == 4
        assert derived.redistribution_scope == 'private_competition'
        assert derived.license_id == 'competition-private'
        assert derived.snapshot_metadata['license_evidence'] == original.snapshot_metadata['license_evidence']
        parent = derived.snapshot_metadata['benchmark_parent']
        assert parent['development_only'] is True and parent['sha256'] == original.sha256
        assert parent['scanned_records'] == 10 and derived.sha256 != original.sha256
    assert samples[0] == samples[1]
    assert 'benchmark_parent' not in original.snapshot_metadata


def test_real_tiny_benchmark_is_always_development_and_private(tmp_path):
    originals = [source(tmp_path, 'coconut', ['CC(=O)Oc1ccccc1C(=O)O', 'OCC1OC(O)C(O)C(O)C1O']),
                 source(tmp_path, 'train', ['Cn1c(=O)c2c(ncn2C)n(C)c1=O'])]
    manifest = tmp_path / 'sources.json'
    manifest.write_text(json.dumps({'sources': [asdict(value) for value in originals]}))
    output = tmp_path / 'benchmark'
    report = benchmark.benchmark(manifest, output, sample_per_source=2, scan_per_source=3,
                                  workers=1, budget_seconds=30)
    assert report['status'] == 'completed', report
    assert report['development_only'] is True and report['production_ready'] is False
    assert report['redistribution_scope'] == 'private_competition'
    assert report['public_release_allowed'] is False
    assert report['sample_db_unique_molecules'] == 3
    assert report['development_record_limit'] == 3
    actual = json.loads((output / 'sample_db' / 'manifest.json').read_text())
    assert actual['development_record_limit'] == 3
    assert len(load_sources(output / 'benchmark_sources.json')) == 2
    assert report['total_seconds'] >= report['build_seconds'] > 0
    assert (output / 'benchmark_report.json').is_file()


def test_child_timeout_is_reported_and_child_is_terminated(tmp_path):
    result, timed_out, elapsed = benchmark.run_timed_build(
        [sys.executable, '-c', 'import time; time.sleep(30)'], tmp_path / 'sleep.log', timeout_seconds=.1)
    assert timed_out and result != 0 and elapsed < 5
    with pytest.raises(benchmark.BenchmarkBudgetExceeded):
        benchmark.run_timed_build([sys.executable], tmp_path / 'never.log', timeout_seconds=0)


def test_sampling_deadline_never_publishes_a_sample(tmp_path):
    original = source(tmp_path, 'coconut', ['CCO'])
    with pytest.raises(benchmark.BenchmarkBudgetExceeded):
        benchmark.sample_source(original, tmp_path, sample_records=1, scan_records=1,
                                seed=42, deadline=time.perf_counter() - 1)
    assert not list(tmp_path.glob('*.tsv'))


def test_invalid_limits_fail_before_creating_benchmark(tmp_path):
    with pytest.raises(ValueError):
        benchmark.benchmark(tmp_path / 'missing.json', tmp_path / 'output', sample_per_source=5,
                             scan_per_source=2)
    assert not (tmp_path / 'output').exists()
