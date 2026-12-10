from bisect import bisect_left
from collections import Counter
import argparse
import csv
import heapq
import json
import math
from pathlib import Path
import time

import numpy as np

import clean_pipeline as cp
from library_core import InvalidSpectrum, UnsupportedAdduct, neutral_mass, polarity_value


EMPTY_POOL_ERROR = "production query has no legal candidates; no silent fallback or truth injection"


def coarse_mass_hint(rows):
    """Estimate a mass from measured precursors or fragment bounds only."""
    exact, approximate, fragments = [], [], []
    for row in rows:
        measured = row.get("precursor_mz")
        if isinstance(measured, (int, float)) and math.isfinite(measured) and measured > 0:
            try:
                exact.append(neutral_mass(measured, row.get("adduct")))
            except (InvalidSpectrum, UnsupportedAdduct):
                try:
                    mode = polarity_value(row.get("ionization_mode", row.get("polarity")))
                except InvalidSpectrum:
                    approximate.append(float(measured))
                else:
                    try:
                        estimate = neutral_mass(measured, "[M+H]+" if mode == 1 else "[M-H]-")
                    except InvalidSpectrum:
                        estimate = float(measured)
                    approximate.append(estimate)
        raw_peaks = row.get("mzs", row.get("ms2_mzs"))
        if raw_peaks is not None:
            values = [float(value) for value in raw_peaks
                      if isinstance(value, (int, float)) and math.isfinite(value) and value > 0]
            if values:
                fragments.append(max(values))
    for values, source in ((exact, "observed_neutral_mass"), (approximate, "approximate_precursor_mass"),
                           (fragments, "observed_fragment_upper_mz")):
        if values:
            return float(np.median(values)), source
    return None, "no_finite_mass_observation"


def classify_groups(groups):
    ready, fallback_only, rejected = {}, {}, Counter()
    for query, rows in groups.items():
        accepted, unscorable = [], []
        for row in rows:
            try:
                accepted.append((row, cp.standard_spectrum(row) is not None))
            except (InvalidSpectrum, UnsupportedAdduct) as error:
                rejected[type(error).__name__ + ":" + str(error)] += 1
                unscorable.append(row)
        if any(is_measured for _, is_measured in accepted) or not unscorable:
            ready[query] = [row for row, _ in accepted]
        else:
            hint = coarse_mass_hint(unscorable)
            if hint[0] is None:
                rejected["molecule_with_no_finite_mass_observation"] += 1
            else:
                fallback_only[query] = hint
    return ready, fallback_only, rejected


def nearest_verified_candidates(index, mass, limit=25):
    if not index.bounds:
        raise ValueError("Verified base mass index is empty")
    position = bisect_left([high for _, high in index.bounds], mass)
    indices = range(max(0, position - 1), min(len(index.bounds), position + 2))
    rows = (row for number in indices for row in index.file.read_row_group(
        number, columns=["candidate_id", "smiles", "exact_mass"]).to_pylist())
    chosen = heapq.nsmallest(limit, rows, key=lambda row: (
        abs(float(row["exact_mass"]) - mass), row["candidate_id"]))
    if not chosen or len({row["candidate_id"] for row in chosen}) != len(chosen):
        raise ValueError("Verified base index did not provide unique nearest candidates")
    return chosen


def install_production_guards(pipeline, diagnostics):
    original_predict = pipeline.predict

    def predict(query, spectra, exclude_keys=None, query_key=None):
        try:
            return original_predict(query, spectra, exclude_keys, query_key)
        except ValueError as error:
            if query_key is not None or error.args != (EMPTY_POOL_ERROR,):
                raise
        start = time.monotonic()
        _, mass, _ = cp.spectrum_weights(spectra)
        candidates = nearest_verified_candidates(pipeline.candidates.base, mass)
        keys = [row["candidate_id"] for row in candidates]
        diagnostics["empty_narrow_pool"] += 1
        return {
            "query_id": query, "spectra": spectra, "candidates": candidates,
            "all_candidates": candidates, "baseline_keys": keys, "prediction": candidates,
            "candidate_pool_sha256": cp.pool_digest(keys),
            "guard_reasons": ["STRAT:empty_narrow_pool_mass_only"],
            "changed": False, "reports": {"mass_only_fallback": "nearest verified base candidates"},
            "timings": {"observed_input_fallback": time.monotonic() - start},
        }

    pipeline.predict = predict
    if pipeline.stage5 is None:
        return
    original_stage5_score = pipeline.stage5.score

    def score_stage5(query, spectra, candidates, weights, query_key=None):
        usable = [i for i, row in enumerate(spectra)
                  if row.get("instrument_type") is not None and row.get("collision_energy_ev") is not None]
        missing = len(spectra) - len(usable)
        if not missing:
            return original_stage5_score(query, spectra, candidates, weights, query_key)
        diagnostics["stage5_views_missing_metadata"] += missing
        if usable:
            scores = np.asarray(weights)[usable]
            result = original_stage5_score(query, [spectra[i] for i in usable], candidates,
                                           scores / scores.sum(), query_key)
        else:
            result = {
                "channels": {f"stage5_{name}": np.zeros(len(candidates)) for name in pipeline.stage5.selected},
                "available": np.zeros(len(candidates), dtype=bool),
                "report": {"scored_views": 0},
            }
        result["report"]["metadata_excluded_views"] = missing
        return result

    pipeline.stage5.score = score_stage5


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def add_fallback_only_rows(pipeline, output, summary, by_query):
    extra = []
    details = []
    for query, (mass, source) in sorted(by_query.items()):
        candidates = nearest_verified_candidates(pipeline.candidates.base, mass)
        extra.append({"molecule_id": query, "smiles": ";".join(row["smiles"] for row in candidates)})
        details.append({"molecule_id": query, "real_spectra": 0, "candidates": len(candidates),
                        "guard_reasons": ["STRAT:no_scoreable_observed_view_mass_only"],
                        "capabilities": {"mass_hint_source": source}, "timings": {}})
    paths = [output/"submission.csv", output/"baseline_submission.csv"]
    predicted = csv_rows(paths[0])
    prior = csv_rows(paths[1])
    complete = predicted + extra
    real_ids = [row["molecule_id"] for row in predicted] + list(by_query)
    summary["assertions"] = cp.assert_submission(complete, real_ids, pipeline.canonicalizer)
    for path, rows in zip(paths, [complete, prior + extra], strict=True):
        temp = path.with_suffix(".csv.partial")
        cp.write_submission(temp, rows)
        if csv_rows(temp) != rows:
            raise AssertionError("Full output CSV round-trip mismatch")
        temp.replace(path)
    summary["assertions"]["10_csv_roundtrip"] = True
    summary["per_molecule"].extend(details)
    summary["real_molecules_processed"] += len(extra)
    summary["real_molecules_available"] += len(extra)
    summary["baseline_sha256"] = cp.digest_file(paths[1])
    summary["final_sha256"] = cp.digest_file(paths[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--test-parquet", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    pipeline = cp.load_pipeline(args.config)
    groups, fallback_only, rejected_views = classify_groups(cp.read_groups(args.test_parquet))
    diagnostics = Counter()
    install_production_guards(pipeline, diagnostics)
    summary = pipeline.run(groups, args.output_dir, max_molecules=None, full_hidden=True)
    if fallback_only:
        add_fallback_only_rows(pipeline, args.output_dir, summary, fallback_only)
    details = {"excluded_measured_views_by_reason": dict(rejected_views),
               "empty_narrow_pool": diagnostics["empty_narrow_pool"],
               "stage5_views_missing_metadata": diagnostics["stage5_views_missing_metadata"],
               "mass_only_molecules_with_no_usable_view": len(fallback_only)}
    print(json.dumps({"event": "production_input_guard_complete", **details}, sort_keys=True), flush=True)
    summary["production_input_guard"] = details
    summary["production_input_guard_sha256"] = cp.digest_file(__file__)
    summary["elapsed_seconds"] = time.monotonic() - start
    pending = args.output_dir/"run_summary.partial.json"
    cp.json_write(pending, summary)
    pending.replace(args.output_dir/"run_summary.json")


if __name__ == "__main__":
    main()
