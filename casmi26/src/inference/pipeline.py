"""Offline production runner; predictions are grouped from the live test file."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import polars as pl

from src.evaluation.metrics import deduplicate_candidates
from .submission import write_submission

OBSERVED_COLUMNS = (
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
    "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
    "collision_energy_orig", "collision_energy_orig_units",
)


def run_inference(bundle_root, test_path, output_path="/kaggle/working/submission.csv", config=None):
    """Load the attached index and call Stage 2 fusion once per actual molecule.

    Query inputs are an explicit observed-column allowlist. No truth labels,
    exact neutral masses or precomputed predictions are loaded from the test.
    Runtime reporting never claims a validation or leaderboard score.
    """
    from src.pipeline.stage2 import predict_molecule
    from src.retrieval.spectral_library import SpectrumLibrary

    started = time.monotonic()
    root = Path(bundle_root)
    configuration = (json.loads((root / "config.json").read_text()) if config is None else dict(config))
    inference_config = configuration.get("inference", {})
    pipeline_config = configuration.get("pipeline_config", {key: value for key, value in configuration.items() if key != "inference"})
    time_limit = float(inference_config.get("max_runtime_seconds", 8.5 * 3600))
    if not 0 < time_limit < 9 * 3600:
        raise ValueError("Offline inference budget must be positive and below nine hours")
    available = pl.read_parquet_schema(test_path)
    essential = {"molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"}
    if not essential <= set(available):
        raise ValueError("Test input lacks required observed spectrum fields")
    queries = pl.read_parquet(test_path, columns=[name for name in OBSERVED_COLUMNS if name in available])
    if queries.is_empty() or queries["molecule_id"].null_count():
        raise ValueError("Actual test input must have nonnull molecule IDs and spectra")
    if queries.schema["molecule_id"] != pl.String:
        raise ValueError("Actual test molecule IDs must be strings")
    library = SpectrumLibrary(root / "index")
    reference_ids = library.metadata["row_id"].to_numpy()
    if len(reference_ids) == 0:
        raise ValueError("Production reference index is empty")
    # Match CV's known-structure prior using only the attached training index.
    # This set informs membership; the fusion layer still permits new products.
    known_keys = set(library.metadata["tautomer_inchikey14"].drop_nulls().unique().to_list())
    predictions = []
    expected_ids = queries["molecule_id"].unique(maintain_order=True).to_list()
    for ordinal, group in enumerate(queries.partition_by("molecule_id", maintain_order=True), 1):
        if time.monotonic() - started >= time_limit:
            raise TimeoutError("Offline inference exceeded its configured runtime budget")
        molecule_id = group["molecule_id"][0]
        # The group-to-predictor handoff drops the molecule ID as well as labels.
        spectra = group.drop("molecule_id").to_dicts()
        guesses = predict_molecule(spectra, library, reference_ids, candidate_keys=known_keys, config=pipeline_config,
                                   enable_analog=pipeline_config.get("variant", "entropy_multi_analog").endswith("analog"))
        guesses = deduplicate_candidates(guesses, max_k=25)
        if not guesses:
            raise ValueError("Production predictor returned no valid structure candidates")
        predictions.append({"molecule_id": molecule_id, "smiles": ";".join(guesses)})
        if ordinal % 25 == 0 or ordinal == len(expected_ids):
            print(f"Offline inference: {ordinal}/{len(expected_ids)} molecules", flush=True)
    frame = pl.DataFrame(predictions, schema={"molecule_id": pl.String, "smiles": pl.String})
    validation = write_submission(frame, expected_ids, output_path)
    elapsed = time.monotonic() - started
    if elapsed >= time_limit:
        raise TimeoutError("Offline inference and validation exceeded the runtime budget")
    report = {"status": "offline_submission_ready", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_spectra": queries.height, "test_molecules": len(expected_ids), "elapsed_seconds": elapsed,
        "runtime_budget_seconds": time_limit, "submission_validation": validation,
        "known_training_structures": len(known_keys),
        "scores": {"cv": None, "leaderboard": None},
        "provenance": "Fresh inference from the currently attached test spectra; no cached test predictions or dummy IDs."}
    Path(output_path).with_name("offline_inference_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
