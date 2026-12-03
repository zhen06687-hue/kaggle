"""RDKit-pinned, metric-compatible molecular identities.

Official metric v14 removes stereo *before* tautomer canonicalization. We retain
the official enumerator defaults; changing enumeration limits changes identity.
The batch supervisor terminates slow workers instead of changing those limits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import time
from typing import Iterable

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

EXPECTED_RDKIT_VERSION = "2026.03.3"
OFFICIAL_METRIC_URL = "https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank"
OFFICIAL_METRIC_VERSION = 14
OFFICIAL_NOTEBOOK_SHA256 = "bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd"


def assert_rdkit_version() -> None:
    if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        raise RuntimeError(
            f"RDKit {EXPECTED_RDKIT_VERSION} is required for scoring identity; "
            f"found {rdkit.__version__}. Install rdkit==2026.3.3."
        )


def enumerator_settings() -> dict:
    assert_rdkit_version()
    enum = rdMolStandardize.TautomerEnumerator()
    return {
        "rdkit_version": rdkit.__version__,
        "max_tautomers": enum.GetMaxTautomers(),
        "max_transforms": enum.GetMaxTransforms(),
        "remove_stereo_before_enumeration": True,
        "official_metric_version": OFFICIAL_METRIC_VERSION,
    }


@dataclass(frozen=True)
class MoleculeRecord:
    normalized_smiles: str | None
    tautomer_inchikey14: str | None = None
    exact_neutral_mass: float | None = None
    original_inchikey14: str | None = None
    canonical_smiles: str | None = None
    formal_charge: int | None = None
    normalization_status: str = "invalid"
    enumeration_status: str | None = None
    num_tautomers: int | None = None
    error: str | None = None


def _invalid(smiles, status="invalid", error=None) -> MoleculeRecord:
    return MoleculeRecord(
        normalized_smiles=smiles if isinstance(smiles, str) else None,
        normalization_status=status,
        error=error,
    )


@lru_cache(maxsize=500_000)
def _normalize_cached(smiles: str) -> MoleculeRecord:
    assert_rdkit_version()
    if not smiles.strip():
        return _invalid(smiles, error="empty SMILES")
    try:
        # Silence parse diagnostics for untrusted candidate strings locally.
        with rdkit.rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return _invalid(smiles, error="RDKit could not parse a nonempty molecule")
        original = Chem.MolToInchiKey(mol)
        charge = Chem.GetFormalCharge(mol)
        # Do not uncharge or discard salts: neither is part of official identity.
        # A nonzero-charge structure has no unambiguous neutral mass here.
        neutral_mass = float(rdMolDescriptors.CalcExactMolWt(mol)) if charge == 0 else None
        Chem.RemoveStereochemistry(mol)
        enum = rdMolStandardize.TautomerEnumerator()
        result = enum.Enumerate(mol)
        canonical = enum.PickCanonical(result)
        key = Chem.MolToInchiKey(canonical)
        if not key or len(key) < 14:
            return _invalid(smiles, "error", "InChIKey generation failed")
        return MoleculeRecord(
            normalized_smiles=smiles,
            tautomer_inchikey14=key[:14],
            exact_neutral_mass=neutral_mass,
            original_inchikey14=original[:14] if original else None,
            canonical_smiles=Chem.MolToSmiles(canonical, isomericSmiles=False),
            formal_charge=charge,
            normalization_status="ok",
            enumeration_status=str(result.status),
            num_tautomers=len(result),
        )
    except (ValueError, RuntimeError, TypeError) as exc:
        return _invalid(smiles, "error", f"{type(exc).__name__}: {exc}")


def normalize_smiles(smiles) -> MoleculeRecord:
    """Return identity, neutral exact mass and explicit enumeration diagnostics.

    ``normalization_status=ok`` can still have a bounded enumeration status
    such as MaxTautomersReached: this is exactly the official bounded default,
    not a custom approximation. Nonneutral inputs have a key but no neutral mass.
    """
    if not isinstance(smiles, str):
        return _invalid(smiles, error="SMILES must be a string")
    return _normalize_cached(smiles)


def smiles_to_tautomer_inchikey14(smiles) -> str | None:
    """Metric-compatible key, or None for invalid molecules."""
    return normalize_smiles(smiles).tautomer_inchikey14


def _worker(connection) -> None:
    RDLogger.DisableLog("rdApp.*")
    try:
        while True:
            item = connection.recv()
            if item is None:
                return
            index, smiles = item
            connection.send((index, asdict(normalize_smiles(smiles))))
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


def _parallel_records(smiles: list, workers: int, timeout_seconds: float) -> list[dict]:
    """Run persistent workers, killing/restarting a worker on molecule timeout."""
    context = mp.get_context("spawn")
    records: list[dict | None] = [None] * len(smiles)
    active = {}
    next_index = 0
    completed = 0

    def report_progress():
        nonlocal completed
        completed += 1
        if completed % 10000 == 0 or completed == len(smiles):
            print(f"Molecule normalization: {completed}/{len(smiles)}", flush=True)

    def start_worker():
        parent, child = context.Pipe()
        process = context.Process(target=_worker, args=(child,), daemon=True)
        process.start()
        child.close()
        active[parent] = {"process": process, "index": None, "started": 0.0}
        return parent

    def submit(connection):
        nonlocal next_index
        if next_index >= len(smiles):
            return False
        index = next_index
        next_index += 1
        connection.send((index, smiles[index]))
        active[connection]["index"] = index
        active[connection]["started"] = time.monotonic()
        return True

    def stop(connection):
        state = active.pop(connection)
        process = state["process"]
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        connection.close()

    try:
        for _ in range(min(workers, len(smiles))):
            submit(start_worker())
        while active:
            ready = wait(list(active), timeout=min(timeout_seconds, 0.25))
            for connection in ready:
                state = active[connection]
                index = state["index"]
                try:
                    returned_index, record = connection.recv()
                    if returned_index != index:
                        raise RuntimeError("Molecular worker returned a mismatched task ID")
                    records[index] = record
                    report_progress()
                except (EOFError, OSError):
                    records[index] = asdict(_invalid(smiles[index], "worker_error", "worker exited"))
                    report_progress()
                    stop(connection)
                    if next_index < len(smiles):
                        submit(start_worker())
                    continue
                if not submit(connection):
                    stop(connection)
            now = time.monotonic()
            for connection, state in list(active.items()):
                if now - state["started"] > timeout_seconds:
                    index = state["index"]
                    records[index] = asdict(_invalid(
                        smiles[index], "timeout", f"exceeded {timeout_seconds:g} seconds"
                    ))
                    report_progress()
                    stop(connection)
                    if next_index < len(smiles):
                        submit(start_worker())
    finally:
        for connection in list(active):
            stop(connection)
    if any(record is None for record in records):
        raise RuntimeError("Molecular normalization finished without all task results")
    return records


def build_molecule_mapping(
    unique_smiles: Iterable,
    output_path: str | Path | None = None,
    workers: int = 16,
    timeout_seconds: float | None = 60.0,
):
    """Deduplicate input SMILES, normalize with bounded subprocesses, return Polars.

    Use ``timeout_seconds=None, workers=1`` only for small trusted unit fixtures.
    Timeouts include process startup; a failed molecule is never assigned a key.
    """
    import polars as pl

    assert_rdkit_version()
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive or None")
    unique = list(dict.fromkeys(s if isinstance(s, str) else None for s in unique_smiles))
    workers = min(workers, os.cpu_count() or 1)
    if not unique:
        records = []
    elif timeout_seconds is None:
        if workers != 1:
            raise ValueError("Unbounded normalization is only supported with workers=1")
        records = [asdict(normalize_smiles(s)) for s in unique]
    else:
        records = _parallel_records(unique, workers, float(timeout_seconds))
    schema = {
        "normalized_smiles": pl.String,
        "tautomer_inchikey14": pl.String,
        "exact_neutral_mass": pl.Float64,
        "original_inchikey14": pl.String,
        "canonical_smiles": pl.String,
        "formal_charge": pl.Int32,
        "normalization_status": pl.String,
        "enumeration_status": pl.String,
        "num_tautomers": pl.UInt32,
        "error": pl.String,
    }
    frame = pl.DataFrame(records, schema=schema)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)
    return frame


def normalize_unique_molecules(
    train_path: str | Path,
    output_path: str | Path,
    workers: int = 16,
    timeout_seconds: float = 60.0,
):
    import polars as pl

    unique = (
        pl.scan_parquet(train_path).select("normalized_smiles")
        .unique(maintain_order=True).collect(engine="streaming")
        .get_column("normalized_smiles").to_list()
    )
    return build_molecule_mapping(unique, output_path, workers, timeout_seconds)
