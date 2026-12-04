#!/usr/bin/env python3
"""Prepare reviewed, hash-verified candidate inputs from acquired snapshots.

Runs on the data computer, performs no network requests or model training, and
preserves private competition scope when adding clean official structures.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.candidate_db import SourceSpec, sha256_file


AUDITED = {
    'coconut': dict(license_id='CC0-1.0', format='csv', smiles_column='canonical_smiles',
                    url='https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv_lite-12-2026.zip'),
    'lotus': dict(license_id='CC-BY-4.0', format='tsv', smiles_column='structureCleaned_smiles2D',
                  url='https://zenodo.org/api/records/7534062/files/validated_referenced_structure_organism_pairs.tsv.gz/content'),
    'npatlas': dict(license_id='CC-BY-4.0', format='tsv', smiles_column='compound_smiles',
                    url='https://zenodo.org/api/records/8144459/files/np_atlas_2024_03.tsv/content'),
    'chebi': dict(license_id='CC-BY-4.0', format='sdf', smiles_column='normalized_smiles',
                  url='https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_lite.sdf.gz'),
    'massspecgym': dict(license_id='MIT', format='tsv', smiles_column='smiles',
                        url='https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/018a9542378725cf5620423f930608730c36dd8c/data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_4M.tsv'),
}


def verify_file(record):
    path = Path(record['path'])
    if (not path.is_file() or path.stat().st_size != record['size_bytes']
            or sha256_file(path) != record['sha256']):
        raise ValueError('Acquired artifact hash/size mismatch: ' + path.name)
    return path


def _provider_checksum(path, plan):
    for algorithm in ('sha256', 'md5'):
        if expected := plan.get(algorithm):
            digest = hashlib.new(algorithm)
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError('Pinned provider checksum mismatch: ' + plan['name'])


def expand_coconut(archive: Path, output: Path) -> Path:
    """Select one CSV without interpreting any archive member as a path."""
    with zipfile.ZipFile(archive) as handle:
        members = [item for item in handle.infolist() if not item.is_dir() and item.filename.lower().endswith('.csv')]
        if len(members) != 1:
            raise ValueError('COCONUT archive must contain exactly one CSV')
        member = members[0]
        if not 0 < member.file_size <= 2_000_000_000:
            raise ValueError('COCONUT expanded CSV exceeds expected size budget')
        target = output / 'coconut-reviewed.csv'
        temporary = output / 'coconut-reviewed.csv.partial'
        try:
            with handle.open(member) as source, temporary.open('wb') as destination:
                copied = 0
                while block := source.read(4 * 1024 * 1024):
                    copied += len(block)
                    if copied > member.file_size:
                        raise ValueError('COCONUT expanded CSV length mismatch')
                    destination.write(block)
            if copied != member.file_size:
                raise ValueError('COCONUT expanded CSV length mismatch')
            temporary.replace(target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return target


def prepare_clean_train(clean_meta: Path, stage1_manifest: Path, output: Path) -> tuple[Path, dict]:
    manifest = json.loads(stage1_manifest.read_text())
    matches = [row for row in manifest['files'] if Path(row['path']).name == 'clean_train_meta.parquet']
    if manifest.get('dataset_kind') != 'official_download' or len(matches) != 1:
        raise ValueError('Official Stage 1 manifest must uniquely declare clean_train_meta.parquet')
    expected = matches[0]
    if (clean_meta.stat().st_size != expected['size_bytes'] or sha256_file(clean_meta) != expected['sha256']):
        raise ValueError('Clean training metadata differs from verified Stage 1 manifest')
    source = pq.ParquetFile(clean_meta)
    required = {'normalized_smiles', 'is_clean'}
    if not required <= set(source.schema_arrow.names) or not pa.types.is_boolean(source.schema_arrow.field('is_clean').type):
        raise ValueError('Clean metadata needs SMILES and Boolean is_clean columns')
    target, temporary = output / 'clean_train_structures.parquet', output / 'clean_train_structures.parquet.partial'
    staging = output / 'clean_train_seen.sqlite'
    connection = sqlite3.connect(staging)
    clean_rows = 0
    try:
        connection.execute('PRAGMA cache_size=-32768')
        connection.execute('CREATE TABLE seen(smiles TEXT PRIMARY KEY) WITHOUT ROWID')
        for batch in source.iter_batches(columns=['normalized_smiles', 'is_clean'], batch_size=8192):
            clean = batch.filter(pc.fill_null(batch.column('is_clean'), False))
            clean_rows += clean.num_rows
            connection.executemany('INSERT OR IGNORE INTO seen VALUES(?)', (
                (value,) for value in clean.column('normalized_smiles').to_pylist()
                if isinstance(value, str) and value.strip()))
            connection.commit()
        count = connection.execute('SELECT COUNT(*) FROM seen').fetchone()[0]
        if not count:
            raise ValueError('No clean training structures found')
        schema = pa.schema([('normalized_smiles', pa.string())])
        with pq.ParquetWriter(temporary, schema, compression='zstd') as writer:
            cursor = connection.execute('SELECT smiles FROM seen ORDER BY smiles')
            while rows := cursor.fetchmany(8192):
                writer.write_table(pa.table({'normalized_smiles': [row[0] for row in rows]}, schema=schema))
        temporary.replace(target)
    finally:
        connection.close()
        staging.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
    return target, {'clean_meta_sha256': expected['sha256'], 'clean_meta_bytes': expected['size_bytes'],
                    'stage1_manifest_sha256': sha256_file(stage1_manifest),
                    'clean_spectrum_rows': clean_rows, 'distinct_clean_input_smiles': count}


def prepare_catalog(acquisition_path: Path, plan_path: Path, output: Path, *,
                    clean_meta: Path | None = None, stage1_manifest: Path | None = None,
                    selected: list[str] | None = None, review_date: str | None = None) -> dict:
    from dataclasses import asdict
    acquisition = json.loads(acquisition_path.read_text())
    plan = {item['name']: item for item in json.loads(plan_path.read_text())['sources']}
    records = {item['source']: item for item in acquisition['sources']}
    names = list(AUDITED) if selected is None else selected
    if not names or len(names) != len(set(names)) or any(name not in AUDITED for name in names):
        raise ValueError('Select unique audited source names only')
    if (clean_meta is None) != (stage1_manifest is None):
        raise ValueError('Clean metadata and its Stage 1 manifest must be supplied together')
    output.mkdir(parents=True, exist_ok=True)
    date = review_date or datetime.now(timezone.utc).date().isoformat()
    sources = []
    for name in names:
        audited, configured, record = AUDITED[name], plan[name], records[name]
        if (configured['url'] != audited['url'] or record['provenance_url'] != audited['url']
                or configured['license_id'] != audited['license_id'] or record['license_id'] != audited['license_id']
                or record.get('status') != 'complete'):
            raise ValueError('Acquisition does not match audited snapshot: ' + name)
        path = verify_file(record)
        _provider_checksum(path, configured)
        sidecars = record.get('license_sidecars', [])
        expected_sidecars = configured.get('license_sidecars', [])
        if not expected_sidecars or len(sidecars) != len(expected_sidecars):
            raise ValueError('Missing acquired license evidence: ' + name)
        for evidence, declared in zip(sidecars, expected_sidecars):
            if evidence['provenance_url'] != declared['url'] or evidence['license_id'] != audited['license_id']:
                raise ValueError('License evidence does not match acquisition plan: ' + name)
            verify_file(evidence)
        original_path = path
        if name == 'coconut':
            path = expand_coconut(path, output)
        source = SourceSpec(name=name, path=str(path.resolve()), sha256=sha256_file(path),
                            provenance_url=audited['url'], license_id=audited['license_id'],
                            license_url=sidecars[0]['provenance_url'], license_reviewed=True,
                            training_allowed=True, redistribution_allowed=True, review_date=date,
                            smiles_column=audited['smiles_column'], format=audited['format'],
                            redistribution_scope='public', snapshot_metadata={
                                'acquired_path': str(original_path), 'acquired_sha256': record['sha256'],
                                'license_evidence': sidecars})
        source.validate()
        sources.append(asdict(source))
    if clean_meta is not None:
        path, evidence = prepare_clean_train(clean_meta, stage1_manifest, output)
        sources.append(asdict(SourceSpec(
            name='train', path=str(path.resolve()), sha256=sha256_file(path),
            provenance_url='https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra',
            license_id='competition-private',
            license_url='https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules',
            license_reviewed=True, training_allowed=True, redistribution_allowed=True,
            review_date=date, redistribution_scope='private_competition', snapshot_metadata=evidence)))
    result = {'sources': sources, 'acquisition_manifest_sha256': sha256_file(acquisition_path),
              'acquisition_plan_sha256': sha256_file(plan_path),
              'redistribution_scope': 'private_competition' if clean_meta is not None else 'public',
              'public_release_allowed': clean_meta is None}
    (output / 'reviewed_sources.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquisition', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--clean-meta', type=Path)
    parser.add_argument('--stage1-manifest', type=Path)
    parser.add_argument('--sources', nargs='+', choices=sorted(AUDITED))
    args = parser.parse_args()
    report = prepare_catalog(args.acquisition, args.plan, args.output, clean_meta=args.clean_meta,
                             stage1_manifest=args.stage1_manifest, selected=args.sources)
    print(json.dumps({'manifest': str(args.output / 'reviewed_sources.json'),
                      'sources': [source['name'] for source in report['sources']],
                      'redistribution_scope': report['redistribution_scope']}))


if __name__ == '__main__':
    main()
