"""Private, provenance-gated candidate structures with bounded-memory storage.

External access being free does not establish permission to redistribute. Every
input therefore needs a local, SHA-pinned license evidence file. HMDB and unknown
licenses fail closed. Competition structures can be used privately, but make an
index ineligible for public redistribution. No network downloads happen here.

The builder streams into SQLite on the output disk, deduplicates official
identities there, then exports mass-sorted mmap arrays. A 256-D model embedding
is deliberately absent until an actual trained model supplies it.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Iterator
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.chemistry.official_identity import assert_rdkit_version, canonicalize_smiles_to_ik14
from src.utils.artifacts import sha256_file

SCHEMA_VERSION = 1
KEY = "tautomer_inchikey14"
ELEMENTS = frozenset({"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
SOURCE_FLAGS = {"train": 1, "coconut": 2, "lotus": 4, "npatlas": 8,
                "chebi": 16, "massspecgym": 32, "pubchem": 64}
PERMISSIVE_LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "PDDL-1.0"})
FP_BITS = 4096 + 167
FP_BYTES = (FP_BITS + 7) // 8


@dataclass(frozen=True)
class CandidateSource:
    name: str
    path: str
    license_spdx: str
    license_url: str
    license_evidence_path: str
    license_evidence_sha256: str
    redistributable: bool
    format: str = "parquet"
    smiles_column: str = "normalized_smiles"
    delimiter: str = "\t"

    def validate(self) -> None:
        if self.name not in SOURCE_FLAGS:
            raise ValueError("Unknown/unapproved structure source; HMDB is excluded pending permissive licensing")
        if self.name == "train":
            if self.license_spdx != "Competition-Rules" or self.redistributable:
                raise ValueError("Competition train structures are private-only under Competition-Rules")
        elif self.license_spdx not in PERMISSIVE_LICENSES or self.redistributable is not True:
            raise ValueError("External source requires an explicitly redistributable permissive license")
        license_url = urlsplit(self.license_url)
        if license_url.scheme != "https" or not license_url.hostname or license_url.username or license_url.password or license_url.query:
            raise ValueError("A public HTTPS license evidence URL is required")
        evidence = Path(self.license_evidence_path)
        if not evidence.is_file() or sha256_file(evidence) != self.license_evidence_sha256:
            raise ValueError("License evidence file is absent or its SHA-256 differs")
        if self.format not in {"parquet", "csv", "tsv", "smi", "jsonl"}:
            raise ValueError("Unsupported candidate format")
        if not Path(self.path).is_file():
            raise FileNotFoundError(self.path)


def iter_source_smiles(source: CandidateSource, batch_size: int = 8192) -> Iterator[str]:
    """Only deserialize a bounded input batch and the declared SMILES field."""
    if source.format == "parquet":
        parquet = pq.ParquetFile(source.path)
        if source.smiles_column not in parquet.schema_arrow.names:
            raise ValueError("Declared SMILES column is absent")
        for batch in parquet.iter_batches(batch_size=batch_size, columns=[source.smiles_column]):
            yield from batch.column(0).to_pylist()
        return
    opener = gzip.open if str(source.path).endswith(".gz") else open
    with opener(source.path, "rt", encoding="utf-8", newline="") as stream:
        if source.format in {"csv", "tsv"}:
            delimiter = "," if source.format == "csv" else source.delimiter
            reader = csv.DictReader(stream, delimiter=delimiter)
            if source.smiles_column not in (reader.fieldnames or []):
                raise ValueError("Declared SMILES column is absent")
            for row in reader:
                yield row[source.smiles_column]
        elif source.format == "jsonl":
            for line in stream:
                if line.strip():
                    yield json.loads(line).get(source.smiles_column)
        else:
            for line in stream:
                if line.strip() and not line.lstrip().startswith("#"):
                    yield line.split()[0]


def normalize_candidate(smiles, *, min_mass: float = 140.0, max_mass: float = 1200.0) -> dict | None:
    """Extract a neutral organic parent, then key the exact final SMILES.

    Parent extraction is an explicit candidate-library operation, never a
    replacement for the official metric. Permanently charged parents, metals,
    disconnected parents and nonstandard isotopes are rejected. Natural isotope
    labels are rejected too so formula_hash cannot alias an isotopic mass.
    """
    assert_rdkit_version()
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or not mol.GetNumAtoms():
                return None
            fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            organic = [m for m in fragments if any(a.GetAtomicNum() == 6 for a in m.GetAtoms())]
            if not organic:
                return None
            # Deterministic parent selection also handles salts with inorganic
            # counterions. Equal-size organic mixtures are not a unique parent.
            sizes = sorted((m.GetNumHeavyAtoms() for m in organic), reverse=True)
            if len(sizes) > 1 and sizes[0] == sizes[1]:
                return None
            parent = max(organic, key=lambda m: m.GetNumHeavyAtoms())
            parent = rdMolStandardize.Uncharger().uncharge(parent)
            if Chem.GetFormalCharge(parent) != 0:
                return None
            if any(a.GetSymbol() not in ELEMENTS or a.GetIsotope() for a in parent.GetAtoms()):
                return None
            Chem.RemoveStereochemistry(parent)
            canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(parent)
            output_smiles = Chem.MolToSmiles(canonical, isomericSmiles=False)
            # Bounded Canonicalize can depend on the serialized representation.
            # The final string is the authoritative scoring/dedup boundary.
            key = canonicalize_smiles_to_ik14(output_smiles)
            final = Chem.MolFromSmiles(output_smiles)
            if not key or len(key) != 14 or len(Chem.GetMolFrags(final)) != 1:
                return None
            mass = float(rdMolDescriptors.CalcExactMolWt(final))
            if not math.isfinite(mass) or not min_mass <= mass <= max_mass:
                return None
            formula = rdMolDescriptors.CalcMolFormula(final)
            return {KEY: key, "smiles": output_smiles, "exact_neutral_mass": mass, "formula": formula}
    except (ValueError, RuntimeError, TypeError):
        return None


def packed_fingerprints(smiles: str) -> bytes:
    mol = Chem.MolFromSmiles(smiles)
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprint(mol)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    bits = np.zeros(FP_BITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(morgan, bits[:4096])
    DataStructs.ConvertToNumpyArray(maccs, bits[4096:])
    return np.packbits(bits, bitorder="little").tobytes()


def _formula_hash(formula: str) -> int:
    return int.from_bytes(hashlib.blake2b(formula.encode("ascii"), digest_size=8).digest(), "little")


_NP_SCORER = None
_NP_MODEL = None


def _worker_init(compute_np_likeness: bool) -> None:
    global _NP_SCORER, _NP_MODEL
    _NP_SCORER = _NP_MODEL = None
    if compute_np_likeness:
        from rdkit.Contrib.NP_Score import npscorer
        _NP_SCORER = npscorer
        _NP_MODEL = npscorer.readNPModel()


def _prepare_candidate(arguments) -> dict | None:
    smiles, min_mass, max_mass = arguments
    record = normalize_candidate(smiles, min_mass=min_mass, max_mass=max_mass)
    if record is not None:
        record["np_likeness"] = (float(_NP_SCORER.scoreMol(Chem.MolFromSmiles(record["smiles"]), _NP_MODEL))
                                  if _NP_SCORER is not None else None)
        record["fp"] = packed_fingerprints(record["smiles"])
    return record


def _prepared_source(source, batch_size, min_mass, max_mass, executor):
    # ProcessPoolExecutor.map eagerly submits its iterable on Python <= 3.13;
    # explicit batches keep millions of pending futures out of RAM.
    batch = []
    for smiles in iter_source_smiles(source, batch_size):
        batch.append((smiles, min_mass, max_mass))
        if len(batch) >= batch_size:
            yield from (executor.map(_prepare_candidate, batch, chunksize=32) if executor else map(_prepare_candidate, batch))
            batch.clear()
    if batch:
        yield from (executor.map(_prepare_candidate, batch, chunksize=32) if executor else map(_prepare_candidate, batch))


def _file_manifest(directory: Path) -> list[dict]:
    return [{"name": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in sorted(directory.iterdir()) if path.is_file() and path.name != "manifest.json"]


def build_candidate_database(sources: list[CandidateSource], output_dir: str | Path, *,
                             min_mass: float = 140, max_mass: float = 1200,
                             batch_size: int = 8192, compute_np_likeness: bool = True,
                             workers: int = 1) -> dict:
    """Build without retaining all structures or fingerprints in RAM.

    SQLite scratch and final arrays both reside beside output_dir. Reserve
    roughly 2-3 times the eventual index size there; use AutoDL's data disk.
    Failed/partial outputs never acquire a completed manifest or replace a
    previous database. No fixed million-count claim is made for an input union.
    """
    assert_rdkit_version()
    if not sources or batch_size < 1 or workers < 1 or not 0 < min_mass <= max_mass:
        raise ValueError("Nonempty sources, positive batch_size and valid mass limits are required")
    for source in sources:
        source.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Candidate database already exists; choose a fresh output directory")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    working = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-building-", dir=output_dir.parent))
    counts = Counter()
    provenance = []
    database = sqlite3.connect(working / "dedup.sqlite3")
    executor = None
    try:
        if workers > 1:
            executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_worker_init, initargs=(compute_np_likeness,))
        else:
            _worker_init(compute_np_likeness)
        database.execute("PRAGMA journal_mode=OFF")
        database.execute("PRAGMA temp_store=FILE")
        database.execute("CREATE TABLE candidates (key TEXT PRIMARY KEY, smiles TEXT, mass REAL, formula TEXT, flags INTEGER, np REAL, fp BLOB)")
        # Incrementally maintained B-tree avoids ORDER BY's large scratch sort
        # on the system disk. Both B-trees live in the output-disk SQLite file.
        database.execute("CREATE INDEX mass_order ON candidates(mass,key)")
        for source in sources:
            source_hash = sha256_file(Path(source.path))
            source_counts = Counter()
            for index, record in enumerate(_prepared_source(source, batch_size, min_mass, max_mass, executor)):
                source_counts["input_rows"] += 1
                if record is None:
                    source_counts["rejected_rows"] += 1
                    continue
                prior = database.execute("SELECT 1 FROM candidates WHERE key=?", (record[KEY],)).fetchone()
                if prior:
                    database.execute("UPDATE candidates SET flags=flags|? WHERE key=?", (SOURCE_FLAGS[source.name], record[KEY]))
                    source_counts["duplicate_identity_rows"] += 1
                else:
                    database.execute("INSERT INTO candidates VALUES (?,?,?,?,?,?,?)", (
                        record[KEY], record["smiles"], record["exact_neutral_mass"], record["formula"],
                        SOURCE_FLAGS[source.name], record["np_likeness"], record["fp"]))
                    source_counts["new_identity_rows"] += 1
                if (index + 1) % batch_size == 0:
                    database.commit()
            database.commit()
            if sha256_file(Path(source.path)) != source_hash:
                raise ValueError("Candidate source changed while building the index")
            counts.update(source_counts)
            provenance.append({**asdict(source), "input_sha256": source_hash,
                               "input_size_bytes": Path(source.path).stat().st_size, "counts": dict(source_counts)})
        n = database.execute("SELECT count(*) FROM candidates").fetchone()[0]
        if not n:
            raise ValueError("No valid candidate structures survived filtering")
        arrays = {
            "exact_neutral_mass": ("<f8", (n,)), "formula_hash": ("<u8", (n,)),
            "source_flags": ("<u2", (n,)), "np_likeness": ("<f2", (n,)),
            "fingerprints": ("u1", (n, FP_BYTES)), "keys": ("S14", (n,)),
            "smiles_offsets": ("<u8", (n + 1,)), "formula_offsets": ("<u8", (n + 1,)),
        }
        mapped = {name: np.lib.format.open_memmap(working / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)
                  for name, (dtype, shape) in arrays.items()}
        mapped["smiles_offsets"][0] = mapped["formula_offsets"][0] = 0
        with (working / "smiles.bin").open("wb") as smiles_out, (working / "formula.bin").open("wb") as formula_out:
            for i, (key, smiles, mass, formula, flags, score, fp) in enumerate(database.execute(
                    "SELECT * FROM candidates ORDER BY mass,key")):
                mapped["exact_neutral_mass"][i] = mass
                mapped["formula_hash"][i] = _formula_hash(formula)
                mapped["source_flags"][i] = flags
                mapped["np_likeness"][i] = score if score is not None else np.nan
                mapped["fingerprints"][i] = np.frombuffer(fp, dtype=np.uint8)
                mapped["keys"][i] = key.encode("ascii")
                smiles_out.write(smiles.encode("utf-8"))
                formula_out.write(formula.encode("ascii"))
                mapped["smiles_offsets"][i + 1] = smiles_out.tell()
                mapped["formula_offsets"][i + 1] = formula_out.tell()
        for value in mapped.values():
            value.flush()
        mapped.clear()
        database.close()
        (working / "dedup.sqlite3").unlink()
        manifest = {"schema_version": SCHEMA_VERSION, "status": "STRUCTURE_INDEX_COMPLETE",
                    "created_at_utc": datetime.now(timezone.utc).isoformat(), "candidate_count": n,
                    "counts": dict(counts), "sources": provenance,
                    "mass_range_da": [min_mass, max_mass], "rdkit_version": "2026.03.3",
                    "identity": "official metric-v14 direct Canonicalize on final serialized parent SMILES",
                    "fingerprints": {"morgan_radius": 2, "morgan_bits": 4096, "maccs_bits": 167,
                                     "packed_bytes": FP_BYTES, "bitorder": "little"},
                    "np_likeness": "RDKit NP_Score" if compute_np_likeness else "unavailable; stored as NaN",
                    "embeddings": {"status": "absent", "required_dimension": 256},
                    "public_redistribution_eligible": all(s.redistributable for s in sources),
                    "source_flags": SOURCE_FLAGS, "arrays": {k: {"dtype": d, "shape": list(s)} for k, (d, s) in arrays.items()},
                    "files": _file_manifest(working)}
        (working / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        working.rename(output_dir)
        return manifest
    except BaseException:
        database.close()
        shutil.rmtree(working, ignore_errors=True)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def _parquet_keys(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError("Required fold candidate restriction file is absent")
    if KEY not in pq.read_schema(path).names:
        raise ValueError("Fold restrictions must contain canonical tautomer_inchikey14")
    result = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=[KEY]):
        for key in batch.column(0).to_pylist():
            if not isinstance(key, str) or len(key) != 14:
                raise ValueError("Fold restrictions contain an invalid canonical key")
            result.add(key)
    return result


class CandidateDatabase:
    def __init__(self, directory: str | Path, *, verify_hashes: bool = True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("schema_version") != SCHEMA_VERSION or self.manifest.get("status") != "STRUCTURE_INDEX_COMPLETE":
            raise ValueError("Candidate index is incomplete or incompatible")
        if verify_hashes:
            for entry in self.manifest["files"]:
                path = self.directory / entry["name"]
                if not path.is_file() or path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]:
                    raise ValueError("Candidate index artifact hash differs")
        self.arrays = {name: np.load(self.directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                       for name in self.manifest["arrays"]}
        self._strings = {name: np.memmap(self.directory / (name + ".bin"), mode="r", dtype="u1")
                         for name in ("smiles", "formula")}
        if np.any(np.diff(self.arrays["exact_neutral_mass"]) < 0):
            raise ValueError("Candidate masses are not sorted")

    def text(self, name: str, index: int) -> str:
        offsets = self.arrays[name + "_offsets"]
        return bytes(self._strings[name][int(offsets[index]):int(offsets[index + 1])]).decode("utf-8")

    def for_fold(self, forbidden_candidate_keys: str | Path, candidate_structures: str | Path, *,
                 pool: str, ground_truth: str | Path) -> "CandidateView":
        """Both comparison arms load the exact same mandatory Class 3 blocklist.

        Ground truth is mandatory to add official final-string/parent aliases
        from Stage 1 helper keys. Original-control membership is recomputed from
        exact original strings, without adding newly normalized parent keys.
        No validation structures are added to either candidate pool.
        """
        if pool not in {"original", "expanded"}:
            raise ValueError("pool must be original or expanded")
        forbidden = _parquet_keys(Path(forbidden_candidate_keys))
        original_stored = _parquet_keys(Path(candidate_structures))
        if forbidden & original_stored:
            raise ValueError("Fold original candidates contain forbidden Class 3 keys")
        table = pq.read_table(ground_truth)
        smiles_field = next((c for c in ("normalized_smiles", "smiles") if c in table.column_names), None)
        if KEY not in table.column_names or "novelty_class" not in table.column_names or smiles_field is None:
            raise ValueError("Ground truth needs canonical key, novelty_class and a SMILES field")
        class3 = [row for row in table.to_pylist() if row["novelty_class"] == 3]
        if {row[KEY] for row in class3} != forbidden:
            raise ValueError("Ground truth Class 3 keys do not match the mandatory forbidden file")
        for row in class3:
            official = canonicalize_smiles_to_ik14(row[smiles_field])
            if not official:
                raise ValueError("Class 3 truth has no valid official identity")
            forbidden.add(official)
            parent = normalize_candidate(row[smiles_field])
            if parent:
                forbidden.add(parent[KEY])
        original = set()
        original_file = pq.ParquetFile(candidate_structures)
        original_smiles = next((c for c in ("normalized_smiles", "smiles") if c in original_file.schema_arrow.names), None)
        if original_smiles is None:
            raise ValueError("Original candidate structures need their exact serialized SMILES")
        for batch in original_file.iter_batches(columns=[original_smiles]):
            for smiles in batch.column(0).to_pylist():
                key = canonicalize_smiles_to_ik14(smiles)
                if not key:
                    raise ValueError("Original candidate has no valid official identity")
                original.add(key)
        if original & forbidden:
            raise ValueError("Original candidate official aliases contain forbidden Class 3 identity")
        return CandidateView(self, forbidden, original if pool == "original" else None, pool)

    def for_production(self) -> "CandidateView":
        """An explicit production choice; never use this view for CV metrics."""
        return CandidateView(self, set(), None, "production")


@dataclass(frozen=True)
class CandidateView:
    database: CandidateDatabase
    forbidden: set[str]
    allowed: set[str] | None
    pool: str

    def search_mass(self, neutral_mass: float, ppm: float = 15, *, formula: str | None = None) -> np.ndarray:
        if not math.isfinite(neutral_mass) or neutral_mass <= 0 or not math.isfinite(ppm) or ppm < 0:
            raise ValueError("Mass must be positive and finite; ppm must be nonnegative and finite")
        arrays = self.database.arrays
        width = neutral_mass * ppm * 1e-6
        low = np.searchsorted(arrays["exact_neutral_mass"], neutral_mass - width, side="left")
        high = np.searchsorted(arrays["exact_neutral_mass"], neutral_mass + width, side="right")
        result = []
        for i in range(int(low), int(high)):
            key = arrays["keys"][i].decode("ascii")
            if key in self.forbidden or (self.allowed is not None and key not in self.allowed):
                continue
            # Hash is an accelerator only; equality resolves possible collisions.
            if formula is not None and (arrays["formula_hash"][i] != _formula_hash(formula)
                                        or self.database.text("formula", i) != formula):
                continue
            result.append(i)
        selected = np.asarray(result, dtype=np.int64)
        if any(arrays["keys"][i].decode("ascii") in self.forbidden for i in selected):
            raise AssertionError("Class 3 candidate leakage")
        return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-json", required=True, help="JSON list of CandidateSource records")
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-np-score", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    sources = [CandidateSource(**row) for row in json.loads(Path(args.sources_json).read_text())]
    result = build_candidate_database(sources, args.output, compute_np_likeness=not args.skip_np_score, workers=args.workers)
    print(json.dumps({"status": result["status"], "candidate_count": result["candidate_count"],
                      "public_redistribution_eligible": result["public_redistribution_eligible"]}))


if __name__ == "__main__":
    main()
