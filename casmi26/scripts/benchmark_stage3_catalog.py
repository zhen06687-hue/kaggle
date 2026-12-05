#!/usr/bin/env python3
"""Bounded per-source catalogue benchmark, always marked as development data.

Samples a deterministic reservoir from a bounded prefix of each reviewed source.
This is a timing diagnostic, not an estimate of whole-source chemical diversity,
full-catalogue coverage, training quality, or production readiness.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.candidate_db import iter_source_smiles, load_sources, sha256_file


class BenchmarkBudgetExceeded(TimeoutError):
    pass


def sample_source(source, output: Path, *, sample_records: int, scan_records: int,
                  seed: int, deadline: float) -> tuple[object, dict]:
    """Memory is O(sample_records); no unbounded exact-string set is retained."""
    if time.perf_counter() >= deadline:
        raise BenchmarkBudgetExceeded('Sampling time budget exhausted')
    source.validate()
    rng = random.Random(seed + int.from_bytes(hashlib.sha256(source.name.encode()).digest()[:8], 'little'))
    sample, scanned = [], 0
    started = time.perf_counter()
    for index, smiles in enumerate(islice(iter_source_smiles(source), scan_records)):
        if time.perf_counter() >= deadline:
            raise BenchmarkBudgetExceeded('Sampling time budget exhausted')
        scanned += 1
        if len(sample) < sample_records:
            sample.append(smiles)
        elif (position := rng.randrange(index + 1)) < sample_records:
            sample[position] = smiles
    if not sample:
        raise ValueError('No sampleable SMILES in source: ' + source.name)
    target = output / (source.name + '.benchmark.smi')
    # Preserve the complete SMILES value. A one-column TSV with CSV escaping is
    # used instead of whitespace splitting so labels/trailing text cannot alter
    # the benchmark's official-identity input boundary.
    target = target.with_suffix('.tsv')
    import csv
    with target.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['smiles'])
        writer.writerows((value,) for value in sample)
    metadata = deepcopy(source.snapshot_metadata)
    metadata['benchmark_parent'] = {
        'path': source.path, 'sha256': source.sha256, 'format': source.format,
        'smiles_column': source.smiles_column, 'sampling': 'seeded reservoir over bounded prefix',
        'scan_record_limit': scan_records, 'scanned_records': scanned,
        'sample_record_limit': sample_records, 'sampled_records': len(sample), 'seed': seed,
        'development_only': True,
    }
    sampled_source = replace(source, path=str(target.resolve()), sha256=sha256_file(target),
                             format='tsv', smiles_column='smiles', snapshot_metadata=metadata)
    return sampled_source, {
        'source': source.name, 'scanned_records': scanned, 'sampled_records': len(sample),
        'sampling_seconds': round(time.perf_counter() - started, 6),
        'parent_sha256': source.sha256, 'sample_sha256': sampled_source.sha256,
        'redistribution_scope': source.redistribution_scope,
    }


def run_timed_build(command: list[str], log_path: Path, *, timeout_seconds: float) -> tuple[int, bool, float]:
    """Terminate the build's entire process group on timeout, including workers."""
    if timeout_seconds <= 0:
        raise BenchmarkBudgetExceeded('No build time remains')
    environment = dict(os.environ)
    environment.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    started = time.perf_counter()
    with log_path.open('w') as log:
        process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout_seconds), False, time.perf_counter() - started
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
            return process.returncode, True, time.perf_counter() - started


def benchmark(sources_path: Path, output: Path, *, sample_per_source: int = 128,
              scan_per_source: int = 10000, workers: int = 1, batch_size: int = 32,
              budget_seconds: float = 180, seed: int = 42) -> dict:
    if (sample_per_source < 1 or scan_per_source < sample_per_source or workers < 1
            or batch_size < 1 or budget_seconds < 1):
        raise ValueError('Need positive limits, scan >= sample, and budget >= 1 second')
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + budget_seconds
    report = {
        'development_only': True, 'production_ready': False,
        'sampling': 'seeded reservoir over bounded prefix; not a whole-source random sample',
        'sample_per_source_limit': sample_per_source, 'scan_per_source_limit': scan_per_source,
        'budget_seconds': budget_seconds, 'workers': workers, 'batch_size': batch_size,
        'seed': seed, 'sources': [], 'source_manifest_sha256': sha256_file(sources_path),
        'status': 'sampling',
    }
    try:
        sources = load_sources(sources_path)
        if len({source.name for source in sources}) != len(sources):
            raise ValueError('Benchmark requires unique source names')
        sampled = []
        for source in sources:
            derived, source_report = sample_source(source, output, sample_records=sample_per_source,
                                                    scan_records=scan_per_source, seed=seed, deadline=deadline)
            sampled.append(derived)
            report['sources'].append(source_report)
        manifest = output / 'benchmark_sources.json'
        scope = ('private_competition' if any(source.redistribution_scope == 'private_competition'
                                             for source in sampled) else 'public')
        manifest.write_text(json.dumps({
            'development_only': True, 'redistribution_scope': scope, 'public_release_allowed': scope == 'public',
            'sources': [asdict(source) for source in sampled]}, indent=2) + '\n')
        report.update(redistribution_scope=scope, public_release_allowed=scope == 'public')
        maximum = sum(source_report['sampled_records'] for source_report in report['sources'])
        report['development_record_limit'] = maximum
        command = [sys.executable, '-m', 'src.retrieval.candidate_db', '--sources', str(manifest.resolve()),
                   '--output', str((output / 'sample_db').resolve()), '--max-records', str(maximum),
                   '--workers', str(workers), '--batch-size', str(batch_size)]
        code, timed_out, elapsed = run_timed_build(command, output / 'build.log',
                                                  timeout_seconds=deadline - time.perf_counter())
        report.update(build_exit_code=code, build_seconds=round(elapsed, 6),
                      status='time_budget_exhausted' if timed_out else ('completed' if code == 0 else 'build_failed'))
        if report['status'] == 'completed':
            built = json.loads((output / 'sample_db' / 'manifest.json').read_text())
            report['sample_db_unique_molecules'] = built['rows']
            report['sample_db_counts'] = built['counts']
            report['sampled_input_records_per_second'] = round(built['counts']['input_records'] / elapsed, 6)
            report['sample_db_manifest_sha256'] = sha256_file(output / 'sample_db' / 'manifest.json')
    except BenchmarkBudgetExceeded:
        report['status'] = 'time_budget_exhausted'
    except Exception as error:
        # Keep diagnostics free of connection strings or arbitrary exception data.
        report.update(status='preparation_failed', error_class=type(error).__name__)
    report['total_seconds'] = round(time.perf_counter() - started, 6)
    (output / 'benchmark_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New benchmark directory; never production DB')
    parser.add_argument('--sample-per-source', type=int, default=128)
    parser.add_argument('--scan-per-source', type=int, default=10000)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--budget-seconds', type=float, default=180)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    result = benchmark(args.sources, args.output, sample_per_source=args.sample_per_source,
                       scan_per_source=args.scan_per_source, workers=args.workers, batch_size=args.batch_size,
                       budget_seconds=args.budget_seconds, seed=args.seed)
    print(json.dumps(result))
    return 0 if result['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
