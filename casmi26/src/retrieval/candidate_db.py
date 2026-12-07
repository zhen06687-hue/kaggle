"""Disk-backed, official-identity candidate catalogue and leakage-safe fold views.

Input acquisition is deliberately separate from import: every external snapshot
needs a reviewed license/provenance record. SQLite handles deduplication and the
mass sort on disk; neither the SMILES universe nor fingerprints are held in RAM.
Run ``python -m src.retrieval.candidate_db --help`` from ``casmi26``.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, field
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sqlite3
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDConfig, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from ..chemistry.official_identity import assert_rdkit_version, canonicalize_smiles_to_ik14

KEY = "tautomer_inchikey14"
ALLOWED_ELEMENTS = frozenset({"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
SOURCE_FLAGS = {name: 1 << i for i, name in enumerate(
    ("train", "coconut", "lotus", "npatlas", "hmdb", "chebi", "massspecgym", "pubchem"))}
MORGAN_BITS, MACCS_BITS = 4096, 167
PACKED_BYTES = (MORGAN_BITS + MACCS_BITS + 7) // 8
FORMAT_VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def formula_hash(formula: str) -> int:
    """Stable non-Python hash; exact formula identity must not rely on collisions."""
    return int.from_bytes(hashlib.blake2b(formula.encode(), digest_size=8).digest(), "little")


@dataclass(frozen=True)
class SourceSpec:
    name: str
    path: str
    sha256: str
    provenance_url: str
    license_id: str
    license_url: str
    license_reviewed: bool = False
    training_allowed: bool = False
    redistribution_allowed: bool = False
    review_date: str = ""
    smiles_column: str = "normalized_smiles"
    format: str = "auto"
    redistribution_scope: str = "public"
    snapshot_metadata: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.name not in SOURCE_FLAGS:
            raise ValueError(f"Unknown candidate source: {self.name}")
        if self.redistribution_scope not in {"public", "private_competition"}:
            raise ValueError("Redistribution scope must be public or private_competition")
        if self.name == "train" and (self.redistribution_scope != "private_competition"
                                     or self.license_id != "competition-private"):
            raise ValueError("Official training structures require private_competition scope and competition-private terms")
        if not (self.license_reviewed is True and self.training_allowed is True and self.redistribution_allowed is True
                and self.review_date and self.license_id and self.license_url and self.provenance_url):
            raise ValueError(f"Source {self.name} requires a reviewed training/redistribution license record")
        if not all(url.startswith("https://") for url in (self.provenance_url, self.license_url)):
            raise ValueError("Source and license references must be HTTPS URLs")
        if len(self.sha256) != 64 or any(char not in "0123456789abcdef" for char in self.sha256):
            raise ValueError("Every source snapshot requires a lowercase SHA-256")
        if sha256_file(self.path) != self.sha256:
            raise ValueError(f"Snapshot SHA-256 mismatch: {self.name}")


def load_sources(path: str | Path) -> list[SourceSpec]:
    manifest_path = Path(path).resolve()
    raw = json.loads(manifest_path.read_text())
    sources = []
    for item in raw["sources"]:
        values = dict(item)
        source_path = Path(values["path"])
        values["path"] = str(source_path if source_path.is_absolute() else manifest_path.parent / source_path)
        sources.append(SourceSpec(**values))
    if not sources:
        raise ValueError("At least one reviewed source snapshot is required")
    return sources


def iter_source_smiles(source: SourceSpec, batch_size: int = 8192) -> Iterator[str]:
    """Bounded readers for public snapshot formats; spectrum arrays are not read."""
    path = Path(source.path)
    suffixes = path.suffixes
    kind = source.format
    if kind == "auto":
        kind = (suffixes[-2] if suffixes and suffixes[-1] == ".gz" else path.suffix).lstrip(".")
    if kind == "parquet":
        for batch in pq.ParquetFile(path).iter_batches(columns=[source.smiles_column], batch_size=batch_size):
            for value in batch.column(0).to_pylist():
                if isinstance(value, str) and value.strip():
                    yield value
        return
    opener = gzip.open if path.suffix == ".gz" else open
    if kind in {"sdf", "sd"}:
        with opener(path, "rb") as stream:
            with rdBase.BlockLogs():
                for molecule in Chem.ForwardSDMolSupplier(stream):
                    if molecule is not None:
                        yield Chem.MolToSmiles(molecule)
        return
    if kind not in {"csv", "tsv", "smi", "smiles", "txt"}:
        raise ValueError(f"Unsupported snapshot format: {kind}")
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        if kind in {"csv", "tsv"}:
            reader = csv.DictReader(stream, delimiter="\t" if kind == "tsv" else ",")
            if source.smiles_column not in (reader.fieldnames or []):
                raise ValueError(f"Missing SMILES column {source.smiles_column}")
            for row in reader:
                value = row.get(source.smiles_column)
                if value and value.strip():
                    yield value
        else:
            for line in stream:
                value = line.strip()
                if value and not value.startswith("#"):
                    yield value.split()[0]


class CandidateChemistry:
    """Canonical neutral parent plus packed structural features, without text encoders."""
    def __init__(self):
        assert_rdkit_version()
        self.parent = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        self.uncharger = rdMolStandardize.Uncharger()
        self.tautomers = rdMolStandardize.TautomerEnumerator()
        self.morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS)
        # Use RDKit's distributed public NP-score model, never a synthetic prior.
        from importlib.util import module_from_spec, spec_from_file_location
        module_path = Path(RDConfig.RDContribDir) / "NP_Score" / "npscorer.py"
        spec = spec_from_file_location("casmi26_npscorer", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("RDKit NP_Score contribution/model is required")
        self.np = module_from_spec(spec)
        spec.loader.exec_module(self.np)
        with gzip.open(module_path.parent / "publicnp.model.gz", "rb") as stream:
            import pickle
            self.np_model = pickle.load(stream)  # trusted model bundled with the pinned RDKit wheel

    def canonicalize(self, smiles: str) -> dict | None:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or not molecule.GetNumAtoms():
                return None
            molecule = self.uncharger.uncharge(self.parent.choose(molecule))
            if (len(Chem.GetMolFrags(molecule)) != 1 or Chem.GetFormalCharge(molecule) != 0
                    or any(atom.GetSymbol() not in ALLOWED_ELEMENTS or atom.GetNumRadicalElectrons()
                           for atom in molecule.GetAtoms())
                    or not any(atom.GetSymbol() == "C" for atom in molecule.GetAtoms())):
                return None
            Chem.RemoveStereochemistry(molecule)
            molecule = self.tautomers.Canonicalize(molecule)
            canonical_smiles = Chem.MolToSmiles(molecule, isomericSmiles=False)
            # Every exported property must describe the exported string.
            # isomericSmiles=False also removes isotope labels, so using the
            # preceding molecule here can give that string an isotope's mass,
            # fingerprint or NP score.
            molecule = Chem.MolFromSmiles(canonical_smiles)
            if molecule is None:
                return None
            # Literal official identity is evaluated on the string that will be
            # returned at inference, including default bounded-enumeration cases.
            key = canonicalize_smiles_to_ik14(canonical_smiles)
            mass = float(rdMolDescriptors.CalcExactMolWt(molecule))
            if not key or not 140.0 <= mass <= 1200.0:
                return None
            formula = rdMolDescriptors.CalcMolFormula(molecule)
            return {KEY: key, "smiles": canonical_smiles, "mass": mass,
                    "formula": formula, "molecule": molecule}

    def features(self, molecule) -> tuple[bytes, float]:
        morgan = self.morgan.GetFingerprint(molecule)
        maccs = MACCSkeys.GenMACCSKeys(molecule)
        bits = np.zeros(MORGAN_BITS + MACCS_BITS, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(morgan, bits[:MORGAN_BITS])
        DataStructs.ConvertToNumpyArray(maccs, bits[MORGAN_BITS:])
        score = float(self.np.scoreMol(molecule, self.np_model))
        if not math.isfinite(score):
            raise ValueError("Nonfinite NP-likeness score")
        return np.packbits(bits, bitorder="little").tobytes(), score


def _array(path: Path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _export(connection: sqlite3.Connection, output: Path, sources: list[SourceSpec], counts: Counter) -> dict:
    count = connection.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
    if count == 0:
        raise ValueError("No eligible neutral 140–1200 Da molecules remain")
    connection.execute("CREATE INDEX IF NOT EXISTS by_mass ON molecules(mass, key)")
    arrays = {
        "masses": _array(output / "masses.npy", "<f8", (count,)),
        "formula_hashes": _array(output / "formula_hashes.npy", "<u8", (count,)),
        "source_flags": _array(output / "source_flags.npy", "<u4", (count,)),
        "np_likeness": _array(output / "np_likeness.npy", "<f2", (count,)),
        "fingerprints": _array(output / "fingerprints.npy", "u1", (count, PACKED_BYTES)),
        "keys": _array(output / "keys.npy", "S14", (count,)),
        "smiles_offsets": _array(output / "smiles_offsets.npy", "<u8", (count + 1,)),
    }
    metadata_schema = pa.schema([(KEY, pa.string()), ("canonical_smiles", pa.string()),
                                 ("molecular_formula", pa.string())])
    with (output / "smiles.utf8").open("wb") as smiles_stream, pq.ParquetWriter(
            output / "structures.parquet", metadata_schema, compression="zstd") as writer:
        cursor = connection.execute("SELECT key,smiles,mass,formula,flags,np_score,fp FROM molecules ORDER BY mass,key")
        index, offset = 0, 0
        while rows := cursor.fetchmany(8192):
            metadata = []
            for key, smiles, mass, formula, flags, np_score, packed in rows:
                arrays["masses"][index] = mass
                arrays["formula_hashes"][index] = formula_hash(formula)
                arrays["source_flags"][index] = flags
                arrays["np_likeness"][index] = np_score
                arrays["fingerprints"][index] = np.frombuffer(packed, dtype="u1")
                arrays["keys"][index] = key.encode("ascii")
                arrays["smiles_offsets"][index] = offset
                encoded = smiles.encode("utf-8")
                smiles_stream.write(encoded)
                offset += len(encoded)
                metadata.append({KEY: key, "canonical_smiles": smiles, "molecular_formula": formula})
                index += 1
            writer.write_table(pa.Table.from_pylist(metadata, schema=metadata_schema))
        arrays["smiles_offsets"][count] = offset
    for array in arrays.values():
        array.flush()
    del arrays
    file_names = sorted(["smiles.utf8", "structures.parquet"] + [name + ".npy" for name in (
        "masses", "formula_hashes", "source_flags", "np_likeness", "fingerprints", "keys", "smiles_offsets")])
    manifest = {
        "format_version": FORMAT_VERSION, "rows": count, "rdkit_version": "2026.03.3",
        "identity": "metric-v14 literal Canonicalize on serialized neutral single-component parent",
        "parent_policy": "largest organic fragment; RDKit Uncharger; remove stereo; default tautomer Canonicalize",
        "mass_range_da": [140.0, 1200.0], "elements": sorted(ALLOWED_ELEMENTS),
        "order": ["exact_neutral_mass", KEY], "formula_hash": "blake2b-64 little-endian",
        "fingerprints": {"morgan_radius": 2, "morgan_bits": MORGAN_BITS, "maccs_bits": MACCS_BITS,
                         "bytes_per_row": PACKED_BYTES, "bitorder": "little"},
        "source_flags": SOURCE_FLAGS, "sources": [asdict(source) for source in sources],
        "redistribution_scope": ("private_competition" if any(
            source.redistribution_scope == "private_competition" for source in sources) else "public"),
        "public_release_allowed": all(source.redistribution_scope == "public" for source in sources),
        "counts": dict(counts), "embeddings": None,
        "files": {name: {"sha256": sha256_file(output / name), "bytes": (output / name).stat().st_size}
                  for name in file_names},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


_worker_chemistry = None


def _initialize_worker():
    global _worker_chemistry
    _worker_chemistry = CandidateChemistry()


def _prepare_batch(smiles_batch):
    result = []
    for smiles in smiles_batch:
        try:
            record = _worker_chemistry.canonicalize(smiles)
            if record is None:
                result.append((None, "filtered_invalid_mass_elements_charge"))
            else:
                packed, score = _worker_chemistry.features(record.pop("molecule"))
                record.update({"packed": packed, "score": score})
                result.append((record, None))
        except (ValueError, RuntimeError):
            result.append((None, "chemistry_errors"))
    return result


def _prepared_batches(batches, executor):
    if executor is None:
        for batch in batches:
            yield _prepare_batch(batch)
        return
    pending = deque()
    for batch in batches:
        pending.append(executor.submit(_prepare_batch, batch))
        if len(pending) >= executor._max_workers * 2:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def build_candidate_db(sources: list[SourceSpec], output_dir: str | Path, *, max_records: int | None = None,
                       workers: int = 1, batch_size: int = 256) -> dict:
    """Validate every snapshot before creating output; disk use scales with catalogue size.

    ``max_records`` is an explicit development limit and is recorded in the
    manifest; a limited import must never be reported as the full source library.
    """
    assert_rdkit_version()
    if not sources or workers < 1 or batch_size < 1 or (max_records is not None and max_records < 1):
        raise ValueError("Need sources and a positive optional record limit")
    for source in sources:
        source.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    database_path = output / "build.sqlite"
    connection = sqlite3.connect(database_path)
    executor = (ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                   initializer=_initialize_worker) if workers > 1 else None)
    if executor is None:
        _initialize_worker()
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA cache_size=-65536")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("CREATE TABLE molecules(key TEXT PRIMARY KEY,smiles TEXT,mass REAL,formula TEXT,flags INTEGER,np_score REAL,fp BLOB) WITHOUT ROWID")
        connection.execute("CREATE TABLE raw_seen(smiles TEXT,source INTEGER,PRIMARY KEY(smiles,source)) WITHOUT ROWID")
        for source in sources:
            flag = SOURCE_FLAGS[source.name]

            def input_batches():
                batch = []
                for smiles in iter_source_smiles(source):
                    if max_records is not None and counts["input_records"] >= max_records:
                        break
                    counts["input_records"] += 1
                    counts[f"{source.name}_input_records"] += 1
                    inserted = connection.execute("INSERT OR IGNORE INTO raw_seen VALUES(?,?)", (smiles, flag)).rowcount
                    if not inserted:
                        counts["deduplicated_raw_records"] += 1
                        continue
                    batch.append(smiles)
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []
                if batch:
                    yield batch

            for prepared in _prepared_batches(input_batches(), executor):
                before = counts["processed_records"]
                counts["processed_records"] += len(prepared)
                for molecule, error in prepared:
                    if error:
                        counts[error] += 1
                        continue
                    key = molecule[KEY]
                    existing = connection.execute("SELECT flags FROM molecules WHERE key=?", (key,)).fetchone()
                    if existing:
                        connection.execute("UPDATE molecules SET flags=flags|? WHERE key=?", (flag, key))
                        counts["deduplicated_records"] += 1
                    else:
                        connection.execute("INSERT INTO molecules VALUES(?,?,?,?,?,?,?)", (
                            key, molecule["smiles"], molecule["mass"], molecule["formula"], flag,
                            molecule["score"], molecule["packed"]))
                        counts["unique_molecules"] += 1
                connection.commit()
                if counts["processed_records"] // 10000 > before // 10000:
                    print(json.dumps({"event": "candidate_import_progress", "source": source.name,
                                      "processed_records": counts["processed_records"],
                                      "input_records": counts["input_records"],
                                      "unique_molecules": counts["unique_molecules"]}), flush=True)
            connection.commit()
        manifest = _export(connection, output, sources, counts)
        manifest["development_record_limit"] = max_records
        manifest["workers"] = workers
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        connection.close()
    # The index is now the portable artifact; remove the redundant staging DB.
    database_path.unlink()
    for suffix in ("-wal", "-shm"):
        database_path.with_name(database_path.name + suffix).unlink(missing_ok=True)
    return manifest


class CandidateDB:
    def __init__(self, directory: str | Path, *, verify_hashes: bool = True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["format_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported candidate DB format")
        if verify_hashes:
            for name, details in self.manifest["files"].items():
                if sha256_file(self.directory / name) != details["sha256"]:
                    raise ValueError(f"Candidate artifact hash mismatch: {name}")
        for name in ("masses", "formula_hashes", "source_flags", "np_likeness", "fingerprints", "keys", "smiles_offsets"):
            setattr(self, name, np.load(self.directory / f"{name}.npy", mmap_mode="r", allow_pickle=False))
        self.smiles_bytes = np.memmap(self.directory / "smiles.utf8", mode="r", dtype="u1")
        self.embeddings = (np.load(self.directory / "embeddings.npy", mmap_mode="r", allow_pickle=False)
                           if self.manifest["embeddings"] is not None else None)
        count = self.manifest["rows"]
        if (self.masses.shape != (count,) or self.fingerprints.shape != (count, PACKED_BYTES)
                or self.keys.shape != (count,) or self.smiles_offsets.shape != (count + 1,)
                or self.smiles_offsets[-1] != len(self.smiles_bytes)):
            raise ValueError("Invalid candidate array shapes/offsets")
        for start in range(0, count, 1_000_000):
            values = self.masses[max(0, start - 1):start + 1_000_000]
            if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
                raise ValueError("Candidate mass array must be finite and sorted")

    def __len__(self):
        return self.manifest["rows"]

    def smiles(self, index: int) -> str:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, stop = self.smiles_offsets[index:index + 2]
        return self.smiles_bytes[int(start):int(stop)].tobytes().decode("utf-8")

    def search_mass(self, neutral_mass: float, ppm: float = 15.0, *, molecular_formula: str | None = None) -> np.ndarray:
        if not math.isfinite(neutral_mass) or neutral_mass <= 0 or not math.isfinite(ppm) or ppm < 0:
            raise ValueError("Neutral mass must be positive and ppm must be finite/nonnegative")
        delta = neutral_mass * ppm * 1e-6
        start, stop = np.searchsorted(self.masses, [neutral_mass - delta, neutral_mass + delta], side="left")
        # Inclusive upper ppm boundary.
        stop = np.searchsorted(self.masses, neutral_mass + delta, side="right")
        indices = np.arange(start, stop, dtype=np.int64)
        if molecular_formula is not None:
            indices = indices[self.formula_hashes[indices] == formula_hash(molecular_formula)]
            # A compact hash is only a prefilter; collisions must not turn a
            # different elemental formula into an exact-formula candidate.
            indices = np.asarray([index for index in indices if rdMolDescriptors.CalcMolFormula(
                Chem.MolFromSmiles(self.smiles(int(index)))) == molecular_formula], dtype=np.int64)
        return indices

    def for_fold(self, fold_directory: str | Path, *, expanded: bool) -> "FoldCandidateView":
        return FoldCandidateView(self, fold_directory, expanded=expanded)


def _load_keys(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required fold artifact is missing: {path.name}")
    result = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=[KEY]):
        for value in batch.column(0).to_pylist():
            if not isinstance(value, str) or len(value) != 14 or not value.isascii() or not value.isalpha() or value.upper() != value:
                raise ValueError(f"Invalid official identity in {path.name}")
            result.add(value)
    return result


class FoldCandidateView:
    """Mandatory Class-3 blacklist plus original/expanded candidate contrast."""
    def __init__(self, database: CandidateDB, fold_directory: str | Path, *, expanded: bool):
        self.database = database
        fold = Path(fold_directory)
        forbidden_path = fold / "forbidden_candidate_keys.parquet"
        forbidden = _load_keys(forbidden_path)
        originals = _load_keys(fold / "candidate_structures.parquet")
        if forbidden & originals:
            raise AssertionError("Fold original candidates contain forbidden Class-3 identities")
        self.allowed = np.zeros(len(database), dtype=bool)
        blacklist = np.asarray(sorted(forbidden), dtype="S14")
        original_keys = np.asarray(sorted(originals), dtype="S14")
        # Chunking avoids an N-by-M broadcast and bounds np.isin working memory.
        for start in range(0, len(database), 1_000_000):
            keys = database.keys[start:start + 1_000_000]
            allowed = ~np.isin(keys, blacklist)
            if not expanded:
                allowed &= np.isin(keys, original_keys)
            self.allowed[start:start + len(keys)] = allowed
        self.audit = {"expanded": expanded, "forbidden_keys": len(forbidden),
                      "original_keys": len(originals), "allowed_candidates": int(self.allowed.sum()),
                      "forbidden_artifact_sha256": sha256_file(forbidden_path),
                      "original_artifact_sha256": sha256_file(fold / "candidate_structures.parquet"),
                      "class3_leakage_count": 0}

    def search_mass(self, *args, **kwargs) -> np.ndarray:
        indices = self.database.search_mass(*args, **kwargs)
        return indices[self.allowed[indices]]


def attach_embeddings(directory: str | Path, source_path: str | Path, *, row_keys_path: str | Path,
                      checkpoint_sha256: str, training_manifest_sha256: str, batch_size: int = 8192) -> dict:
    """Attach row-aligned float16 256D embeddings after validating their norms.

    A separate DB/release is required per fold-trained encoder: reusing a tower
    trained on held-out labels is not made safe by masking candidate identities.
    """
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for digest in (checkpoint_sha256, training_manifest_sha256):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Embedding checkpoint/training manifest SHA-256 required")
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    source_keys = np.load(row_keys_path, mmap_mode="r", allow_pickle=False)
    database_keys = np.load(directory / "keys.npy", mmap_mode="r", allow_pickle=False)
    if source.shape != (manifest["rows"], 256):
        raise ValueError("Embeddings must be row-aligned N x 256")
    if source_keys.shape != database_keys.shape or source_keys.dtype != np.dtype("S14"):
        raise ValueError("Embedding row keys must be an N-element S14 identity array")
    temporary = directory / "embeddings.pending.npy"
    target = _array(temporary, "<f2", source.shape)
    try:
        for start in range(0, len(source), batch_size):
            if not np.array_equal(source_keys[start:start + batch_size], database_keys[start:start + batch_size]):
                raise ValueError("Embedding row identity order does not match candidate catalogue")
            block = np.asarray(source[start:start + batch_size], dtype=np.float32)
            norms = np.linalg.norm(block, axis=1)
            if not np.isfinite(block).all() or np.any(np.abs(norms - 1) > 2e-3):
                raise ValueError("Embeddings must be finite L2-normalized vectors")
            target[start:start + len(block)] = block
        target.flush()
    except BaseException:
        del target
        temporary.unlink(missing_ok=True)
        raise
    del target
    temporary.replace(directory / "embeddings.npy")
    details = {"sha256": sha256_file(directory / "embeddings.npy"),
               "bytes": (directory / "embeddings.npy").stat().st_size}
    manifest["files"]["embeddings.npy"] = details
    manifest["embeddings"] = {"shape": list(source.shape), "dtype": "float16", "l2_normalized": True,
                              "checkpoint_sha256": checkpoint_sha256,
                              "training_manifest_sha256": training_manifest_sha256,
                              "row_keys_sha256": sha256_file(row_keys_path)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest["embeddings"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, help="Reviewed JSON source snapshot manifest")
    parser.add_argument("--output", required=True, help="New persistent-disk directory")
    parser.add_argument("--max-records", type=int, help="Development limit; never a complete-catalogue run")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    result = build_candidate_db(load_sources(args.sources), args.output, max_records=args.max_records,
                                workers=args.workers, batch_size=args.batch_size)
    print(json.dumps({"rows": result["rows"], "counts": result["counts"],
                      "development_record_limit": result["development_record_limit"]}))


if __name__ == "__main__":
    main()
