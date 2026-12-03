"""Ten explicit submission assertions, evaluated against actual query IDs."""
from __future__ import annotations

import io
from pathlib import Path

import polars as pl
from rdkit import rdBase

from src.chemistry.mol_utils import EXPECTED_RDKIT_VERSION, smiles_to_tautomer_inchikey14
from src.evaluation.metrics import SubmissionValidationError


ASSERTION_NAMES = (
    "pinned_rdkit_version", "exact_two_column_schema", "nonempty_submission",
    "nonempty_string_values", "unique_molecule_ids", "exact_query_id_coverage",
    "one_to_twenty_five_nonempty_candidates", "all_candidates_have_valid_identity",
    "unique_canonical_candidates_per_molecule", "csv_roundtrip_integrity",
)


def _frame(value):
    if isinstance(value, pl.DataFrame):
        return value
    if isinstance(value, (str, Path)):
        return pl.read_csv(value, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    if hasattr(value, "to_pylist"):
        value = value.to_pylist()
    elif hasattr(value, "to_dict") and hasattr(value, "columns"):
        value = value.to_dict(orient="records")
    return pl.DataFrame(value)


def validate_submission(predictions, expected_ids, *, csv_path=None):
    """Validate all candidates without changing ranking, IDs or SMILES.

    ``expected_ids`` comes from the current test input, including Kaggle's
    replacement test. No fixed row count, example IDs or sample CSV is assumed.
    The report contains only aggregate counts and assertion results.
    """
    frame = _frame(predictions)
    expected = list(expected_ids)
    if not expected or any(not isinstance(value, str) or not value.strip() for value in expected):
        raise SubmissionValidationError("Actual test molecule IDs must be nonempty strings")
    expected = set(expected)
    checks = {}

    def require(name, passed):
        checks[name] = bool(passed)
        if not passed:
            raise SubmissionValidationError("Submission assertion failed: " + name)

    require(ASSERTION_NAMES[0], rdBase.rdkitVersion == EXPECTED_RDKIT_VERSION)
    require(ASSERTION_NAMES[1], frame.columns == ["molecule_id", "smiles"])
    require(ASSERTION_NAMES[2], frame.height > 0)
    require(ASSERTION_NAMES[3], all(isinstance(row[key], str) and bool(row[key].strip())
        for row in frame.iter_rows(named=True) for key in ("molecule_id", "smiles")))
    require(ASSERTION_NAMES[4], frame["molecule_id"].n_unique() == frame.height)
    require(ASSERTION_NAMES[5], set(frame["molecule_id"]) == expected)
    parsed = [value.split(";") for value in frame["smiles"]]
    require(ASSERTION_NAMES[6], all(1 <= len(candidates) <= 25
        and all(candidate and candidate == candidate.strip() for candidate in candidates)
        for candidates in parsed))
    keys = [[smiles_to_tautomer_inchikey14(candidate) for candidate in candidates]
            for candidates in parsed]
    require(ASSERTION_NAMES[7], all(key is not None for row in keys for key in row))
    require(ASSERTION_NAMES[8], all(len(set(row)) == len(row) for row in keys))
    schema = {"molecule_id": pl.String, "smiles": pl.String}
    reread = (pl.read_csv(csv_path, schema_overrides=schema) if csv_path is not None
              else pl.read_csv(io.StringIO(frame.write_csv()), schema_overrides=schema))
    require(ASSERTION_NAMES[9], frame.equals(reread))
    return {"all_passed": True, "assertions": checks, "assertions_count": len(checks),
        "molecules": frame.height, "candidates": sum(map(len, parsed)),
        "candidate_count_min": min(map(len, parsed)), "candidate_count_max": max(map(len, parsed)),
        "expected_ids_source": "current test input molecule_id values; no hardcoded example IDs"}


def write_submission(predictions, expected_ids, output_path):
    frame = _frame(predictions)
    # Validate before exposing a partially valid submission at the final path.
    validate_submission(frame, expected_ids)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    frame.write_csv(temporary)
    report = validate_submission(frame, expected_ids, csv_path=temporary)
    temporary.replace(output)
    return report
