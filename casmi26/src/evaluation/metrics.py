"""Molecule-level MRR@25 with the official candidate-ranking semantics.

Deduplication is an explicit preprocessing helper. Scoring never silently
deduplicates a submission: duplicates and invalid SMILES occupy their ranks.
Empty semicolon fields are removed, matching the official v14 parser.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from src.chemistry.official_identity import canonicalize_smiles_to_ik14


class SubmissionValidationError(ValueError):
    pass


def deduplicate_candidates(smiles_list, max_k: int = 25) -> list[str]:
    if not isinstance(max_k, int) or not 1 <= max_k <= 25:
        raise ValueError("max_k must be an integer from 1 to 25")
    if isinstance(smiles_list, str):
        smiles_list = smiles_list.split(";")
    if smiles_list is None:
        return []
    seen = set()
    result = []
    for candidate in smiles_list:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        candidate = candidate.strip()
        key = canonicalize_smiles_to_ik14(candidate)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(candidate)
        if len(result) >= max_k:
            break
    return result


def _rows(frame) -> list[dict]:
    if hasattr(frame, "to_dicts"):
        return frame.to_dicts()  # Polars
    if hasattr(frame, "to_pylist"):
        return frame.to_pylist()  # PyArrow
    if hasattr(frame, "to_dict") and hasattr(frame, "columns"):
        return frame.to_dict(orient="records")  # pandas
    if isinstance(frame, Mapping):
        keys = list(frame)
        lengths = {len(frame[k]) for k in keys}
        if len(lengths) != 1:
            raise SubmissionValidationError("Column lengths differ")
        return [dict(zip(keys, values)) for values in zip(*(frame[k] for k in keys))]
    return [dict(row) for row in frame]


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _index_rows(frame, label: str, *, allow_empty=False) -> dict:
    rows = _rows(frame)
    if not rows and not allow_empty:
        raise SubmissionValidationError(f"{label} is empty")
    indexed = {}
    for row in rows:
        if label == "Ground truth" and "smiles" not in row and "normalized_smiles" in row:
            row = {**row, "smiles": row["normalized_smiles"]}
        if "molecule_id" not in row or "smiles" not in row:
            raise SubmissionValidationError(f"{label} requires molecule_id and smiles columns")
        identity = row["molecule_id"]
        if _missing(identity) or _missing(row["smiles"]):
            raise SubmissionValidationError(f"{label} contains null in required columns")
        if identity in indexed:
            raise SubmissionValidationError(f"{label} repeats molecule_id {identity!r}")
        indexed[identity] = row
    return indexed


def _class_value(row, class_column):
    value = row.get(class_column) if class_column else row.get("novelty_class", row.get("class", row.get("val_class")))
    if value is None:
        return None
    text = str(value).lower().replace("val-", "").replace("class", "").replace("_", "").strip()
    return text if text in {"1", "2", "3"} else str(value)


def _aggregate(details) -> dict:
    n = len(details)
    if not n:
        return {"n_molecules": 0, "mrr_at_25": None, **{f"recall_at_{k}": None for k in [1, 5, 10, 25]}}
    metrics = {
        "n_molecules": n,
        "mrr_at_25": sum(d["reciprocal_rank"] for d in details) / n,
    }
    for k in (1, 5, 10, 25):
        metrics[f"recall_at_{k}"] = sum(d["rank"] is not None and d["rank"] <= k for d in details) / n
    return metrics


def compute_mrr_at_25(
    predictions_df,
    ground_truth_df,
    *,
    strict_ids: bool = True,
    class_column: str | None = None,
) -> dict:
    """Return aggregate, per-class and per-molecule metrics.

    ``strict_ids=True`` adds a useful local submission check: ID sets must match
    exactly. With False, missing predictions score zero and unknown IDs do not
    affect the mean, matching the official scorer. More than 25 nonempty guesses
    is rejected, not truncated. ``deduplicate_candidates`` can truncate before
    constructing a submission, but must never be applied implicitly here.
    """
    predictions = _index_rows(predictions_df, "Submission")
    ground_truth = _index_rows(ground_truth_df, "Ground truth")
    unknown = set(predictions) - set(ground_truth)
    missing = set(ground_truth) - set(predictions)
    if strict_ids and (unknown or missing):
        raise SubmissionValidationError(
            f"ID coverage mismatch: {len(missing)} missing, {len(unknown)} unknown"
        )
    parsed = {}
    for identity, row in predictions.items():
        raw = row["smiles"]
        if isinstance(raw, (list, tuple)):
            raise SubmissionValidationError("smiles must be a semicolon-separated scalar field")
        guesses = [s.strip() for s in str(raw).split(";") if s.strip()]
        if not guesses:
            raise SubmissionValidationError(f"No guesses for molecule_id {identity}")
        if len(guesses) > 25:
            raise SubmissionValidationError(f"At most 25 guesses for molecule_id {identity}; got {len(guesses)}")
        parsed[identity] = guesses
    details = []
    for identity, row in ground_truth.items():
        raw = row["smiles"]
        if not isinstance(raw, str):
            raise SubmissionValidationError(f"Invalid ground truth SMILES for {identity}")
        # Official scorer allows comma-separated accepted structures.
        acceptable = {canonicalize_smiles_to_ik14(s) for s in raw.split(",") if s}
        acceptable.discard(None)
        acceptable.discard("")
        if not acceptable:
            raise SubmissionValidationError(f"Unparseable ground truth for molecule_id {identity}")
        rank = next((i for i, guess in enumerate(parsed.get(identity, []), 1)
                     if canonicalize_smiles_to_ik14(guess) in acceptable), None)
        details.append({
            "molecule_id": identity,
            "rank": rank,
            "reciprocal_rank": 1.0 / rank if rank else 0.0,
            "novelty_class": _class_value(row, class_column),
        })
    overall = _aggregate(details)
    by_class = {f"class_{c}": _aggregate([d for d in details if d["novelty_class"] == str(c)])
                for c in (1, 2, 3)}
    return {**overall, "overall": overall, "by_class": by_class,
            "per_molecule": details, "unknown_ids": sorted(map(str, unknown)),
            "missing_ids": sorted(map(str, missing))}
