"""Prepare identity-disjoint isomer data from the official competition labels only.

Generated Parquet/JSON files contain competition data: never publish them to GitHub.
The catalogue is fixed from ALL official public training labels before holdout selection.
This supports Class-2 retrieval CV, not a claim of Class-3 structure generation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Iterable, Mapping

PINNED_RDKIT = "2026.03.3"
REQUIRED_COLUMNS = ("normalized_smiles", "ingest_lib", "ms2_mzs",
                    "ms2_normalized_intensities", "precursor_mz", "adduct",
                    "ionization_mode", "collision_energy_ev")
NP_LIBRARY = "enveda-np-examples"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity_hash(seed: int, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{seed}|{namespace}|{value}".encode("utf-8")).hexdigest()


def require_rdkit():
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if rdBase.rdkitVersion != PINNED_RDKIT:
        raise RuntimeError(f"RDKit {PINNED_RDKIT} required; found {rdBase.rdkitVersion}")
    return Chem, rdMolDescriptors, rdMolStandardize


@dataclass(frozen=True)
class Structure:
    candidate_id: str
    smiles: str
    formula: str
    exact_mass: float
    atom_count: int
    connected_fragments: int


class Canonicalizer:
    """Metric identity is immutable; charge/isotope representatives are key-checked."""
    def __init__(self):
        self.Chem, self.descriptors, standardize = require_rdkit()
        self.enumerator = standardize.TautomerEnumerator()
        self.uncharger = standardize.Uncharger()
        self.cache: dict[str, Structure] = {}
        self.normalization_counts = Counter()
        self.normalization_examples = []

    def _describe(self, molecule) -> Structure:
        key = self.Chem.MolToInchiKey(molecule).split("-")[0]
        if len(key) != 14 or not key.isalpha() or not key.isupper():
            raise ValueError("cannot compute canonical InChIKey14")
        return Structure(key, self.Chem.MolToSmiles(molecule, isomericSmiles=True),
                         self.descriptors.CalcMolFormula(molecule),
                         self.descriptors.CalcExactMolWt(molecule),
                         molecule.GetNumAtoms(), len(self.Chem.GetMolFrags(molecule)))

    def __call__(self, smiles: str) -> Structure:
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("official normalized_smiles is missing")
        if smiles in self.cache:
            return self.cache[smiles]
        molecule = self.Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"invalid official normalized_smiles: {smiles[:100]}")
        self.Chem.RemoveStereochemistry(molecule)
        molecule = self.enumerator.Canonicalize(molecule)
        original = self._describe(molecule)
        chosen = original
        has_charge = any(atom.GetFormalCharge() for atom in molecule.GetAtoms())
        has_isotope = any(atom.GetIsotope() for atom in molecule.GetAtoms())
        variants = []
        if has_charge:
            variants.append(("neutralized", self.uncharger.uncharge(self.Chem.Mol(molecule))))
        if has_isotope:
            stripped = self.Chem.Mol(molecule)
            for atom in stripped.GetAtoms():
                atom.SetIsotope(0)
            stripped = self.Chem.RemoveHs(stripped)
            variants.append(("isotope_stripped", stripped))
            if has_charge:
                variants.append(("neutralized_and_isotope_stripped", self.uncharger.uncharge(self.Chem.Mol(stripped))))
        accepted = []
        for label, variant in variants:
            self.Chem.RemoveStereochemistry(variant)
            variant = self.enumerator.Canonicalize(variant)
            candidate = self._describe(variant)
            if candidate.candidate_id == original.candidate_id:
                chosen = choose_representative(chosen, candidate)
                accepted.append(label)
            else:
                self.normalization_counts["rejected_identity_changing_transform_unique_labels"] += 1
        if chosen != original:
            self.normalization_counts["normalized_unique_input_labels"] += 1
            if has_charge:
                self.normalization_counts["charged_unique_input_labels_normalized"] += 1
            if has_isotope:
                self.normalization_counts["isotopic_unique_input_labels_normalized"] += 1
            if len(self.normalization_examples) < 25:
                self.normalization_examples.append({"candidate_id": original.candidate_id,
                    "original_smiles": original.smiles, "original_formula": original.formula,
                    "representative_smiles": chosen.smiles, "representative_formula": chosen.formula,
                    "identity_preserved": True, "key_preserving_transforms": accepted})
        self.cache[smiles] = chosen
        return chosen


@lru_cache(maxsize=None)
def representative_rank(structure: Structure) -> tuple:
    """Prefer neutral, nonisotopic, connected forms, with deterministic tie breaks."""
    Chem, _, _ = require_rdkit()
    molecule = Chem.MolFromSmiles(structure.smiles)
    if molecule is None:
        raise ValueError("representative SMILES cannot be reparsed")
    net_charge = abs(Chem.GetFormalCharge(molecule))
    isotopes = sum(atom.GetIsotope() != 0 for atom in molecule.GetAtoms())
    absolute_atom_charge = sum(abs(atom.GetFormalCharge()) for atom in molecule.GetAtoms())
    return (net_charge, isotopes, len(Chem.GetMolFrags(molecule)), absolute_atom_charge,
            structure.smiles, structure.formula, structure.exact_mass)


def choose_representative(existing: Structure, incoming: Structure) -> Structure:
    if existing.candidate_id != incoming.candidate_id:
        raise ValueError("cannot merge representatives of different metric identities")
    if existing == incoming:
        return existing
    return min((existing, incoming), key=representative_rank)


def select_holdout(catalogue: Mapping[str, Structure], np_keys: Iterable[str], *,
                   seed: int, target: int = 250, allow_smaller: bool = False,
                   supplied_keys: Iterable[str] | None = None) -> dict:
    available = set(np_keys) if supplied_keys is None else set(supplied_keys)
    missing = available - catalogue.keys()
    if missing:
        raise ValueError(f"holdout contains {len(missing)} unknown identities")
    if len(available) < target and not allow_smaller:
        raise ValueError(f"only {len(available)} holdout identities; need {target}; "
                         "use --allow-smaller-holdout to record reduced coverage")
    if len(available) < 2:
        raise ValueError("at least two holdout identities needed for separate partitions")
    ordered = sorted(available, key=lambda key: (identity_hash(seed, "holdout", key), key))
    # An explicit file reserves ALL its identities; it is never silently truncated.
    selected = ordered[:target] if supplied_keys is None else ordered
    midpoint = len(selected) // 2
    result = {"tuning": sorted(selected[:midpoint]),
              "assessment": sorted(selected[midpoint:]),
              "target": target, "available": len(available),
              "selected": len(selected), "smaller_holdout_authorized": allow_smaller,
              "selection": "explicit_file" if supplied_keys is not None else "NP_identity_hash"}
    assert not set(result["tuning"]) & set(result["assessment"])
    return result


def build_isomer_groups(catalogue: Mapping[str, Structure], keys: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for key in sorted(set(keys)):
        groups.setdefault(catalogue[key].formula, []).append(key)
    return {formula: members for formula, members in sorted(groups.items()) if len(members) >= 2}


def assert_isomer_groups(groups: Mapping[str, list[str]], catalogue: Mapping[str, Structure],
                         allowed_keys: set[str]) -> None:
    for formula, members in groups.items():
        if len(set(members)) != len(members) or len(members) < 2:
            raise ValueError("isomer group needs at least two distinct identities")
        if not set(members) <= allowed_keys:
            raise ValueError("negative candidate crosses training partition")
        if any(catalogue[key].formula != formula for key in members):
            raise ValueError("different-formula negative forbidden")


def clean_spectrum(row: dict, key: str, max_peaks: int = 256) -> dict:
    import numpy as np
    mzs = np.asarray(row["ms2_mzs"], dtype=np.float64)
    intensities = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
    if (mzs.ndim != 1 or intensities.ndim != 1 or len(mzs) != len(intensities)
            or len(mzs) == 0 or not np.isfinite(mzs).all()
            or not np.isfinite(intensities).all() or (mzs <= 0).any()
            or (intensities < 0).any() or not (intensities > 0).any()):
        raise ValueError("invalid_peak_arrays")
    precursor = float(row["precursor_mz"])
    if not math.isfinite(precursor) or precursor <= 0:
        raise ValueError("invalid_precursor")
    mode = str(row["ionization_mode"]).lower()
    if mode not in {"positive", "negative"}:
        raise ValueError("unknown_polarity")
    keep = np.flatnonzero(intensities > 0)
    keep = keep[np.lexsort((mzs[keep], -intensities[keep]))[:max_peaks]]
    keep = keep[np.lexsort((intensities[keep], mzs[keep]))]
    mzs = mzs[keep].astype("<f4")
    intensities = (intensities[keep] / intensities[keep].max()).astype("<f4")
    energies = row.get("collision_energy_ev")
    if energies is None:
        energies = []
    elif isinstance(energies, (int, float)):
        energies = [float(energies)]
    energies = [float(value) for value in energies if value is not None]
    if any(not math.isfinite(value) or value < 0 for value in energies):
        raise ValueError("invalid_collision_energy")
    adduct = row.get("adduct")
    if not isinstance(adduct, str) or not adduct.strip():
        raise ValueError("missing_adduct")
    record = {"molecule_id": key, "mzs": mzs, "intensities": intensities,
              "precursor_mz": precursor, "polarity": 1 if mode == "positive" else -1,
              "ionization_mode": mode, "adduct": adduct,
              "collision_energy_ev": sorted(energies), "ingest_lib": str(row["ingest_lib"])}
    signature = json.dumps({name: value for name, value in record.items()
                            if name not in {"ingest_lib", "mzs", "intensities"}},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(signature.encode())
    digest.update(mzs.tobytes())
    digest.update(intensities.tobytes())
    record["record_id"] = digest.hexdigest()
    return record


class SpectrumReservoir:
    """Hash-priority reservoir: independent of batch/order, duplicate views deduplicated."""
    def __init__(self, maximum: int = 3, seed: int = 20261210):
        if not 1 <= maximum <= 3:
            raise ValueError("max spectra per molecule must be between 1 and 3")
        self.maximum, self.seed = maximum, seed
        self.views: dict[str, dict[str, tuple[str, dict]]] = {}

    def add(self, record: dict) -> None:
        key, record_id = record["molecule_id"], record["record_id"]
        bank = self.views.setdefault(key, {})
        priority = identity_hash(self.seed, key, record_id)
        if record_id in bank:
            # Stable provenance representative for exact duplicate views across sources.
            if record["ingest_lib"] < bank[record_id][1]["ingest_lib"]:
                bank[record_id] = (priority, record)
        elif len(bank) < self.maximum:
            bank[record_id] = (priority, record)
        else:
            worst_id = max(bank, key=lambda value: (bank[value][0], value))
            if (priority, record_id) < (bank[worst_id][0], worst_id):
                del bank[worst_id]
                bank[record_id] = (priority, record)

    def records(self, key: str) -> list[dict]:
        return [pair[1] for _, pair in sorted(self.views.get(key, {}).items(),
                                             key=lambda item: (item[1][0], item[0]))]


def read_holdout_keys(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8-sig")
    values = json.loads(text) if text.lstrip().startswith("[") else text.splitlines()
    values = [str(value).strip() for value in values if str(value).strip()]
    if len(values) != len(set(values)):
        raise ValueError("explicit holdout file repeats identities")
    if any(len(value) != 14 or not value.isalpha() or not value.isupper() for value in values):
        raise ValueError("holdout key file must contain canonical InChIKey14 identities")
    return values


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_parquet_rows(path: Path, rows: Iterable[dict], schema, batch_size: int = 2048) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    count, pending = 0, []
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for row in rows:
            pending.append(row)
            if len(pending) >= batch_size:
                writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                count += len(pending)
                pending = []
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=schema))
            count += len(pending)
    return count


def prepare(args) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    started = time.monotonic()
    source = Path(args.train_parquet).resolve(strict=True)
    destination = Path(args.output_dir).resolve()
    if destination.exists():
        raise FileExistsError("--output-dir must be a NEW directory; existing assets are never overwritten")
    canonicalize = Canonicalizer()
    parquet = pq.ParquetFile(source)
    absent = set(REQUIRED_COLUMNS) - set(parquet.schema_arrow.names)
    if absent:
        raise ValueError(f"official input missing columns: {sorted(absent)}")
    expected_sha = args.verify_sha256
    actual_sha = sha256_file(source) if expected_sha else None
    if expected_sha and actual_sha.lower() != expected_sha.lower():
        raise ValueError("official train SHA-256 differs from supplied expected value")
    destination.mkdir(parents=True, exist_ok=False)
    catalogue: dict[str, Structure] = {}
    np_keys: set[str] = set()
    reservoir = SpectrumReservoir(args.max_spectra_per_molecule, args.seed)
    skipped: dict[str, int] = {}
    row_count = 0
    representative_alias_counts = Counter()
    representative_alias_keys = set()
    representative_alias_examples = []
    for number, batch in enumerate(parquet.iter_batches(batch_size=4096, columns=list(REQUIRED_COLUMNS)), 1):
        for row in batch.to_pylist():
            row_count += 1
            structure = canonicalize(row["normalized_smiles"])
            prior = catalogue.get(structure.candidate_id)
            if prior is not None and prior != structure:
                representative_alias_counts["alias_encounter_rows"] += 1
                representative_alias_keys.add(structure.candidate_id)
                if prior.formula != structure.formula:
                    representative_alias_counts["different_formula_alias_encounter_rows"] += 1
                selected = choose_representative(prior, structure)
                if len(representative_alias_examples) < 25:
                    representative_alias_examples.append({"candidate_id": structure.candidate_id,
                        "existing_smiles": prior.smiles, "existing_formula": prior.formula,
                        "incoming_smiles": structure.smiles, "incoming_formula": structure.formula,
                        "selected_smiles": selected.smiles, "selected_formula": selected.formula})
                catalogue[structure.candidate_id] = selected
            elif prior is None:
                catalogue[structure.candidate_id] = structure
            if row["ingest_lib"] == NP_LIBRARY:
                np_keys.add(structure.candidate_id)
            try:
                reservoir.add(clean_spectrum(row, structure.candidate_id, args.max_peaks))
            except (TypeError, ValueError) as error:
                reason = str(error)
                skipped[reason] = skipped.get(reason, 0) + 1
        if number == 1 or number % 10 == 0:
            print(json.dumps({"event": "prepare_progress", "rows": row_count,
                              "identities": len(catalogue), "skipped_spectra": sum(skipped.values()),
                              "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    np_with_views = np_keys & reservoir.views.keys()
    split = select_holdout(catalogue, np_with_views, seed=args.seed,
                           allow_smaller=args.allow_smaller_holdout,
                           supplied_keys=read_holdout_keys(args.holdout_key_file))
    holdout = set(split["tuning"]) | set(split["assessment"])
    if not holdout <= reservoir.views.keys():
        raise ValueError("selected holdout identity has no valid spectrum")
    training_keys = set(catalogue) - holdout
    groups = build_isomer_groups(catalogue, training_keys & reservoir.views.keys())
    assert_isomer_groups(groups, catalogue, training_keys)
    grouped_keys = {key for members in groups.values() for key in members}
    if not groups:
        raise ValueError("no same-formula training groups remain after holdout exclusion")
    all_formula_counts: dict[str, int] = {}
    for structure in catalogue.values():
        all_formula_counts[structure.formula] = all_formula_counts.get(structure.formula, 0) + 1
    candidate_schema = pa.schema([("candidate_id", pa.string()), ("smiles", pa.string()),
                                  ("formula", pa.string()), ("exact_mass", pa.float64()),
                                  ("atom_count", pa.int32()), ("connected_fragments", pa.int32())])
    record_schema = pa.schema([("record_id", pa.string()), ("molecule_id", pa.string()),
                              ("smiles", pa.string()), ("formula", pa.string()),
                              ("mzs", pa.list_(pa.float32())), ("intensities", pa.list_(pa.float32())),
                              ("precursor_mz", pa.float64()), ("polarity", pa.int8()),
                              ("ionization_mode", pa.string()), ("adduct", pa.string()),
                              ("collision_energy_ev", pa.list_(pa.float32())), ("ingest_lib", pa.string())])
    def records(keys):
        for key in sorted(keys):
            structure = catalogue[key]
            for record in reservoir.records(key):
                yield {**record, "smiles": structure.smiles, "formula": structure.formula}
    outputs = {}
    outputs["candidate_catalogue.parquet"] = write_parquet_rows(
        destination / "candidate_catalogue.parquet",
        (asdict(catalogue[key]) for key in sorted(catalogue)), candidate_schema)
    for filename, keys in (("train_records.parquet", grouped_keys),
                           ("tuning_records.parquet", split["tuning"]),
                           ("assessment_records.parquet", split["assessment"])):
        outputs[filename] = write_parquet_rows(destination / filename, records(keys), record_schema)
    write_json(destination / "train_groups.json", groups)
    split["np_library_identities_total"] = len(np_keys)
    split["np_library_identities_with_valid_views"] = len(np_with_views)
    split["training_excluded_holdout_identities"] = sorted(holdout)
    split["singleton_formula_holdout"] = {
        name: sum(all_formula_counts[catalogue[key].formula] == 1 for key in split[name])
        for name in ("tuning", "assessment")}
    write_json(destination / "holdout_manifest.json", split)
    report = {"schema_version": 1, "seed": args.seed, "rdkit_version": PINNED_RDKIT,
              "competition_data_do_not_commit": True,
              "source": {"path": str(source), "bytes": source.stat().st_size,
                         "sha256": actual_sha, "sha256_verified": bool(expected_sha)},
              "preparation_source_sha256": sha256_file(Path(__file__)),
              "holdout_key_file_sha256": sha256_file(args.holdout_key_file) if args.holdout_key_file else None,
              "official_input_rows": row_count, "canonical_identities": len(catalogue),
              "training_isomer_groups": len(groups), "training_group_identities": len(grouped_keys),
              "all_training_identities_excluding_holdout": len(training_keys),
              "max_spectra_per_molecule": args.max_spectra_per_molecule,
              "max_peaks": args.max_peaks, "skipped_invalid_spectra": skipped,
              "identity_rule": "RemoveStereochemistry -> canonical tautomer -> InChIKey14",
              "formula_rule": "RDKit CalcMolFormula of final deterministic key-preserving neutral/nonisotopic representative; raw formula ignored",
              "representative_alias_audit": {"normalization_unique_label_counts": dict(canonicalize.normalization_counts),
                  "normalization_examples": canonicalize.normalization_examples,
                  "remaining_alias_row_counts": dict(representative_alias_counts),
                  "remaining_alias_identity_count": len(representative_alias_keys),
                  "remaining_alias_examples": representative_alias_examples,
                  "representative_priority": "abs net charge, isotopic atoms, components, total atom charge, smiles, formula, exact_mass",
                  "metric_identity_is_unchanged": True},
              "negative_rule": "official real training-partition identities within exact same formula only",
              "candidate_membership": "fixed ALL official public training structures, identical for every feature; no per-query truth injection",
              "evaluation_scope": "Class2-style known-structure retrieval; no Class3 generalization claim",
              "split_manifest": "holdout_manifest.json", "records_written": outputs,
              "elapsed_seconds": round(time.monotonic() - started, 3),
              "files": {path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                        for path in sorted(destination.iterdir()) if path.is_file()}}
    write_json(destination / "metadata.json", report)
    print(json.dumps({"event": "prepare_complete", **report}, sort_keys=True), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-key-file", type=Path)
    parser.add_argument("--max-spectra-per-molecule", type=int, default=3)
    parser.add_argument("--max-peaks", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--allow-smaller-holdout", action="store_true")
    parser.add_argument("--verify-sha256", help="Expected official train SHA-256; streams input once for verification")
    args = parser.parse_args(argv)
    if not 1 <= args.max_peaks <= 256:
        parser.error("--max-peaks must be between 1 and 256")
    if args.verify_sha256 and (len(args.verify_sha256) != 64 or
                              any(c not in "0123456789abcdefABCDEF" for c in args.verify_sha256)):
        parser.error("--verify-sha256 must be 64 hexadecimal characters")
    prepare(args)


if __name__ == "__main__":
    main()

