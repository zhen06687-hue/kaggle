"""Audit two READY official libraries against the same official raw row/peak IDs.

This is a train-data transformation audit and descriptive calibration diagnostic,
not a retrieval evaluation or an instruction to alter hidden test data.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
import html
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import library_core as core

RAW_SHA = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
ORGANIZER_SNAPSHOT_SHA = "750efe9a34a68831b46c2b57a29998f3f685975e2632989ac9c820fdf06d6a96"
ORGANIZER_URL = "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882#3538202"
ELECTRON_SHIFT_DA = .000548
TIMS_HYPOTHESIS_PPM = -1.5
TARGET_SOURCE = "enveda-180"
META_COLUMNS = ["ingest_lib", "normalized_smiles", "inchikey14", "instrument_type",
                "adduct", "ionization_mode", "precursor_mz", "precursor_error_ppm"]
PEAK_COLUMNS = ["ms2_mzs", "ms2_normalized_intensities"]


def summary(values):
    array = np.asarray(values, np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0}
    quantiles = np.quantile(array, [0, .01, .05, .25, .5, .75, .95, .99, 1])
    return {"count": len(array), "mean": float(array.mean()), "std": float(array.std()),
            **{name: float(value) for name, value in zip(
                ("min", "q01", "q05", "q25", "median", "q75", "q95", "q99", "max"), quantiles)},
            }



def bitwise_equal(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return (left.shape == right.shape and left.dtype == right.dtype
            and np.array_equal(np.ascontiguousarray(left).view(np.uint8),
                               np.ascontiguousarray(right).view(np.uint8)))


def changed_bytes(left, right):
    return int(np.count_nonzero(np.ascontiguousarray(left).view(np.uint8)
                                != np.ascontiguousarray(right).view(np.uint8)))

def finite_number(value):
    if isinstance(value, (str, bytes, bool)) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mode_of(row):
    try:
        return core.polarity_value(row.get("ionization_mode"))
    except core.InvalidSpectrum:
        return None


def is_target(row):
    return row.get("ingest_lib") == TARGET_SOURCE and mode_of(row) == 1


def is_tims(row):
    return bool(re.search(r"tims[\s_-]*tof", str(row.get("instrument_type", "")), re.I))


def ppm_residual(observed, reference):
    if not math.isfinite(observed) or not math.isfinite(reference) or observed <= 0 or reference <= 0:
        raise ValueError("positive finite mass/reference required")
    return (observed / reference - 1.) * 1e6


def reported_reference(row):
    observed = finite_number(row.get("precursor_mz"))
    error = finite_number(row.get("precursor_error_ppm"))
    if observed is None or error is None or observed <= 0 or 1 + error * 1e-6 <= 0:
        return None
    return observed / (1 + error * 1e-6)


@lru_cache(maxsize=65536)
def neutral_exact_mass(smiles):
    """Optional independent chemistry reference; refuse charged/isotopic/mixture labels."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("chemistry reference requires pinned RDKit2026.03.3")
    if not isinstance(smiles, str):
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if (mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0
            or any(atom.GetIsotope() for atom in mol.GetAtoms())):
        return None
    value = float(rdMolDescriptors.CalcExactMolWt(mol))
    return value if math.isfinite(value) and value > 0 else None


def chemistry_reference(row):
    mass = neutral_exact_mass(row.get("normalized_smiles"))
    if mass is None:
        return None
    try:
        _, adduct = core.adduct_definition(row.get("adduct"), mode_of(row))
    except core.UnsupportedAdduct:
        return None
    return (mass * adduct.multiplier + adduct.shift) / abs(adduct.charge)


def select_peak_ids(mzs, intensities, maximum, shift=0.):
    """Original raw-array positions under the exact clean_peaks selection contract."""
    # core performs the numerical validation and the authoritative transformation.
    core.clean_peaks(mzs, intensities, maximum, mz_shift=shift)
    mz, intensity = np.asarray(mzs, np.float64) - shift, np.asarray(intensities, np.float64)
    chosen = np.flatnonzero(intensity > 0)
    chosen = chosen[np.lexsort((mz[chosen], -intensity[chosen]))[:maximum]]
    return chosen[np.argsort(mz[chosen], kind="stable")]


def _walk_comments(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_comments(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_comments(child)


def verify_organizer(snapshot):
    if core.sha256_file(snapshot) != ORGANIZER_SNAPSHOT_SHA:
        raise ValueError("organizer #748882 snapshot differs from independently pinned bytes")
    document = json.loads(Path(snapshot).read_text("utf-8"))
    if document.get("topic", {}).get("id") != 748882:
        raise ValueError("wrong organizer topic")
    matches = [r for r in _walk_comments(document.get("comments"))
               if r.get("id") == 3538202 and r.get("authorName") == "Marie Killian"]
    if len(matches) != 1:
        raise ValueError("the pinned host answer is missing or ambiguous")
    text = html.unescape(re.sub("<[^>]+>", " ", matches[0].get("content", "")))
    for token in ("only to the hidden test set", "not the Enveda-180", "0.000548"):
        if token not in text:
            raise ValueError("host answer no longer contains the pinned correction scope")
    return {"url": ORGANIZER_URL, "snapshot_sha256": ORGANIZER_SNAPSHOT_SHA,
            "comment_id": 3538202, "author": "Marie Killian",
            "known_scope": "hidden test already corrected; positive Enveda-180 training m/z can be shifted -0.000548Da",
            "field_scope_limit": "host says m/z values without separately resolving precursor versus MS2 fields; both-field correction is the explicit experiment audited here"}


def validate_pair(base, corrected):
    if (base.manifest["source"].get("sha256") != RAW_SHA
            or corrected.manifest["source"].get("sha256") != RAW_SHA):
        raise ValueError("both libraries must bind the same verified official train")
    if base.config.correct_enveda_positive_ms2 or base.config.correct_enveda_positive_precursor:
        raise ValueError("baseline must have both correction switches OFF")
    cfg = corrected.config
    if (not cfg.correct_enveda_positive_ms2 or not cfg.correct_enveda_positive_precursor
            or tuple(cfg.correction_sources) != (TARGET_SOURCE,)
            or cfg.electron_shift_da != ELECTRON_SHIFT_DA):
        raise ValueError("corrected library must target ONLY positive enveda-180, both fields, -0.000548Da")
    for name in ("max_peaks", "mass_ppm", "fragment_tolerance"):
        if getattr(base.config, name) != getattr(cfg, name):
            raise ValueError("baseline/corrected measurement config differs: " + name)
    if base.manifest["rows"] != corrected.manifest["rows"]:
        raise ValueError("library raw-row counts differ")
    if base.catalogue != corrected.catalogue or base.sources != corrected.sources:
        raise ValueError("library identity catalogue/source IDs changed")
    return {"baseline_config": asdict(base.config), "corrected_config": asdict(cfg),
            "baseline_source_code_sha256": base.manifest["source_code_sha256"],
            "corrected_source_code_sha256": corrected.manifest["source_code_sha256"]}


class Diagnostics:
    def __init__(self, with_chemistry=False):
        self.with_chemistry = with_chemistry
        self.residuals = defaultdict(lambda: defaultdict(list))
        self.pair_masses = defaultdict(lambda: {1: [], -1: []})
        self.counts = Counter()

    def add(self, row):
        mode = mode_of(row)
        observed = finite_number(row.get("precursor_mz"))
        if mode not in (1, -1) or observed is None or observed <= 0:
            self.counts["invalid_diagnostic_metadata"] += 1
            return
        source = row.get("ingest_lib") or "__missing__"
        tims = is_tims(row)
        target = is_target(row)
        if not tims and not target:
            self.counts["outside_diagnostic_scope"] += 1
            return
        # These are separate fixed hypotheses, never fitted on diagnostic residuals.
        variants = {"original": observed,
                    "enveda_both_fields_experiment": observed - ELECTRON_SHIFT_DA if target else observed}
        if tims:
            variants["tims_minus_1p5ppm_hypothesis"] = observed * (1 + TIMS_HYPOTHESIS_PPM * 1e-6)
        references = {"reported_error_reference": reported_reference(row)}
        if self.with_chemistry:
            references["neutral_nonisotopic_single_component_chemistry"] = chemistry_reference(row)
        for reference_name, reference in references.items():
            if reference is None:
                self.counts["missing_reference:" + reference_name] += 1
                continue
            if tims or target:
                group = (source, "positive" if mode == 1 else "negative",
                         "timsTOF" if tims else "other_instrument", reference_name)
                for name, value in variants.items():
                    self.residuals[group][name].append(ppm_residual(value, reference))
        if tims and row.get("adduct") == ("[M+H]+" if mode == 1 else "[M-H]-"):
            identity = row.get("inchikey14")
            if not isinstance(identity, str) or not re.fullmatch("[A-Z]{14}", identity):
                self.counts["missing_pair_identity"] += 1
                return
            group = (source, str(row.get("instrument_type", "")), identity)
            self.pair_masses[group][mode].append(observed)
        self.counts["diagnostic_rows_seen"] += 1

    def result(self):
        residuals = [{"source": key[0], "polarity": key[1], "instrument_family": key[2],
                      "reference": key[3],
                      "variants_ppm": {variant: summary(values) for variant, values in stats.items()}}
                     for key, stats in sorted(self.residuals.items())]
        by_source, paired_count = defaultdict(lambda: defaultdict(list)), 0
        for (source, instrument, identity), modes in self.pair_masses.items():
            if not modes[1] or not modes[-1]:
                continue
            positive, negative = np.asarray(modes[1]), np.asarray(modes[-1])
            raw_pos, raw_neg = positive - core.PROTON, negative + core.PROTON
            shifted_pos = positive * (1 + TIMS_HYPOTHESIS_PPM * 1e-6) - core.PROTON
            shifted_neg = negative * (1 + TIMS_HYPOTHESIS_PPM * 1e-6) + core.PROTON
            center = (float(np.median(raw_pos)) + float(np.median(raw_neg))) / 2
            if center <= 0:
                self.counts["invalid_pair_center"] += 1
                continue
            group = by_source[(source, instrument)]
            group["original_Hplus_minus_Hminus_ppm"].append((float(np.median(raw_pos)) - float(np.median(raw_neg))) / center * 1e6)
            group["tims_hypothesis_Hplus_minus_Hminus_ppm"].append((float(np.median(shifted_pos)) - float(np.median(shifted_neg))) / center * 1e6)
            group["original_Hplus_within_identity_range_ppm"].append(float(np.ptp(raw_pos)) / center * 1e6)
            group["original_Hminus_within_identity_range_ppm"].append(float(np.ptp(raw_neg)) / center * 1e6)
            group["Hplus_observations_per_identity"].append(len(positive))
            group["Hminus_observations_per_identity"].append(len(negative))
            paired_count += 1
        pairs = [{"source": key[0], "instrument_type": key[1],
                  "statistics": {name: summary(values) for name, values in groups.items()}}
                 for key, groups in sorted(by_source.items())]
        return {"counts": dict(self.counts), "precursor_residuals": residuals,
                "tims_Hplus_Hminus_concordance": {"paired_identities": paired_count, "by_source": pairs,
                    "grouping": "same official inchikey14 + source + exact observed instrument text; no private keys emitted",
                    "limitation": "a common-mode precursor scale shift is not identifiable from H+/H- concordance alone"},
                "hypothesis_snippet": {
                    "constant": "TIMS_HYPOTHESIS_PPM=-1.5",
                    "reported_reference": "reference=observed_precursor/(1+provided_precursor_error_ppm*1e-6)",
                    "candidate": "candidate_precursor=observed_precursor*(1-1.5e-6)",
                    "residual": "residual_ppm=(candidate_precursor/reference-1)*1e6",
                    "interpretation": "fixed descriptive train-data hypothesis; no parameter fitting, no baseline/LB claim"}}


def audit(raw_train, baseline_dir, corrected_dir, organizer_snapshot, *, with_chemistry=False):
    import pyarrow.parquet as pq
    started = time.monotonic()
    if core.sha256_file(raw_train) != RAW_SHA:
        raise ValueError("official raw train current SHA mismatch")
    organizer = verify_organizer(organizer_snapshot)
    base = core.SpectralLibrary(baseline_dir, verify=True)
    corrected = core.SpectralLibrary(corrected_dir, verify=True)
    pair = validate_pair(base, corrected)
    parquet = pq.ParquetFile(raw_train)
    if parquet.metadata.num_rows != base.manifest["rows"]:
        raise ValueError("raw/library row alignment count mismatch")
    if not set(META_COLUMNS + PEAK_COLUMNS) <= set(parquet.schema_arrow.names):
        raise ValueError("official diagnostic columns are incomplete")
    counts, violations = Counter(), Counter()
    deltas = defaultdict(list)
    diag = Diagnostics(with_chemistry)
    row_offset = 0
    fixed_arrays = ("length", "weights", "structure_id", "adduct_id", "source_id", "polarity", "valid")
    for batch in parquet.iter_batches(batch_size=4096, columns=META_COLUMNS + PEAK_COLUMNS):
        metadata = batch.select(META_COLUMNS).to_pylist()
        targets = np.asarray([is_target(row) for row in metadata], bool)
        selected = slice(row_offset, row_offset + len(metadata))
        counts["raw_rows_checked"] += len(metadata)
        counts["raw_positive_enveda180_rows"] += int(targets.sum())
        for name in fixed_arrays:
            a, b = base.arrays[name][selected], corrected.arrays[name][selected]
            if not bitwise_equal(a, b):
                violations["changed_invariant_array:" + name] += changed_bytes(a, b)
        for name in ("mzs", "neutral_mass"):
            a, b = base.arrays[name][selected][~targets], corrected.arrays[name][selected][~targets]
            if not bitwise_equal(a, b):
                violations["non_target_changed:" + name] += changed_bytes(a, b)
        for index, row in enumerate(metadata):
            reference_id = row_offset + index
            diag.add(row)
            if not targets[index]:
                continue
            if not base.arrays["valid"][reference_id] or not corrected.arrays["valid"][reference_id]:
                counts["target_not_valid_in_both_libraries"] += 1
                continue
            counts["target_valid_in_both"] += 1
            mz = batch.column(batch.schema.get_field_index("ms2_mzs"))[index].as_py()
            intensity = batch.column(batch.schema.get_field_index("ms2_normalized_intensities"))[index].as_py()
            try:
                old_ids = select_peak_ids(mz, intensity, base.config.max_peaks)
                new_ids = select_peak_ids(mz, intensity, base.config.max_peaks, ELECTRON_SHIFT_DA)
                if not np.array_equal(old_ids, new_ids):
                    violations["observed_peak_id_selection_changed"] += 1
                counts["target_same_observed_peak_ids"] += int(np.array_equal(old_ids, new_ids))
                old_mz, old_w = core.clean_peaks(mz, intensity, base.config.max_peaks)
                new_mz, new_w = core.clean_peaks(mz, intensity, base.config.max_peaks, mz_shift=ELECTRON_SHIFT_DA)
                length = len(old_mz)
                counts["target_peaks_checked"] += length
                for name, library, expected_mz, expected_w in (
                    ("baseline", base, old_mz, old_w), ("corrected", corrected, new_mz, new_w)):
                    if (int(library.arrays["length"][reference_id]) != len(expected_mz)
                            or not bitwise_equal(library.arrays["mzs"][reference_id, :len(expected_mz)], expected_mz)
                            or not bitwise_equal(library.arrays["weights"][reference_id, :len(expected_w)], expected_w)):
                        violations[name + "_peaks_differ_from_same_raw_ids_recipe"] += 1
                if len(old_mz) == len(new_mz):
                    actual_old = np.asarray(base.arrays["mzs"][reference_id, :length], np.float64)
                    actual_new = np.asarray(corrected.arrays["mzs"][reference_id, :length], np.float64)
                    deltas["stored_MS2_delta_Da"].extend((actual_new-actual_old).tolist())
                _, adduct = core.adduct_definition(row["adduct"], mode_of(row))
                observed = float(row["precursor_mz"])
                for name, library, expected_observed in (
                    ("baseline", base, observed),
                    ("corrected", corrected, observed-ELECTRON_SHIFT_DA)):
                    expected_mass = core.neutral_mass(expected_observed, row["adduct"], 1)
                    actual_mass = float(library.arrays["neutral_mass"][reference_id])
                    if actual_mass != expected_mass:
                        violations[name + "_neutral_mass_differs_from_observed_recipe"] += 1
                reconstructed_old = (float(base.arrays["neutral_mass"][reference_id])*adduct.multiplier+adduct.shift)/abs(adduct.charge)
                reconstructed_new = (float(corrected.arrays["neutral_mass"][reference_id])*adduct.multiplier+adduct.shift)/abs(adduct.charge)
                deltas["reconstructed_precursor_delta_Da"].append(reconstructed_new-reconstructed_old)
            except (ValueError, TypeError) as error:
                violations["target_recipe_error:" + type(error).__name__] += 1
        row_offset += len(metadata)
        if row_offset % (4096 * 50) == 0:
            print(json.dumps({"event": "calibration_audit_progress", "raw_rows": row_offset,
                              "target_rows": counts["raw_positive_enveda180_rows"],
                              "violation_count": sum(violations.values())}), flush=True)
    if row_offset != parquet.metadata.num_rows:
        violations["stream_row_count_mismatch"] += 1
    return {"schema": "casmi26-official-mass-calibration-audit-v1",
            "status": "PASS" if not violations else "FAIL",
            "organizer": organizer, "raw_train_sha256": RAW_SHA,
            "baseline_manifest_sha256": core.sha256_file(Path(baseline_dir)/"manifest.json"),
            "corrected_manifest_sha256": core.sha256_file(Path(corrected_dir)/"manifest.json"),
            "audit_source_sha256": core.sha256_file(Path(__file__)),
            "config_and_code_bindings": pair, "counts": dict(counts),
            "violations": dict(violations), "target_delta_summaries": {name: summary(v) for name, v in deltas.items()},
            "descriptive_diagnostics": diag.result(),
            "scope": {"source": TARGET_SOURCE, "mode": "positive", "precursor_shift_Da": -ELECTRON_SHIFT_DA,
                      "MS2_shift_Da": -ELECTRON_SHIFT_DA,
                      "all_other_sources_modes_and_nonmass_arrays": "must remain bit-identical at the same raw row IDs",
                      "MS2_comparison": "same original raw-array peak IDs; float32 stored values checked against exact clean_peaks recipe",
                      "reported_error_assumption": "provided ppm is (observed/reference-1)*1e6; optional chemistry is a separate qualified reference",
                      "tims_hypothesis": "separate -1.5ppm scaling of original precursor, not composed with Enveda Da shift and not applied to library",
                      "no_test_data_processed": True, "private_rows_or_identities_emitted": False,
                      "retrieval_gain_or_calibration_optimality_claimed": False},
            "elapsed_seconds": time.monotonic()-started}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-train", type=Path, required=True)
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--corrected-library", type=Path, required=True)
    parser.add_argument("--organizer-snapshot", type=Path, required=True)
    parser.add_argument("--with-chemistry", action="store_true",
                        help="also compute qualified neutral single-component RDKit references")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("audit output must be new")
    try:
        result = audit(args.raw_train, args.baseline_library, args.corrected_library,
                       args.organizer_snapshot, with_chemistry=args.with_chemistry)
        code = 0 if result["status"] == "PASS" else 2
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        result = {"schema": "casmi26-official-mass-calibration-audit-v1", "status": "ERROR",
                  "error_type": type(error).__name__, "error": str(error),
                  "audit_source_sha256": core.sha256_file(Path(__file__))}
        code = 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "sha256": core.sha256_file(args.output)}), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
