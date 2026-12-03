"""Deterministic, molecule-grouped three-novelty-class *proxy* validation.

Only the reference library may retain Class 1 labels. Supervised training excludes
every validation molecule. Query manifests deliberately omit label-derived fields.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl


KEY = "tautomer_inchikey14"
QUERY_LIBRARIES = ("enveda-np-examples", "enveda-180")
PUBLIC_REFERENCE_LIBRARIES = ("gnps", "riken", "mona", "massbank", "pluskal_ms2")
REQUIRED_COLUMNS = {
    "row_id", KEY, "exact_neutral_mass", "ingest_lib", "instrument_type", "is_clean"
}


@dataclass(frozen=True)
class CVConfig:
    n_folds: int = 5
    seed: int = 42
    enveda_sample_size: int = 1000
    mass_min: float = 157.0
    mass_max: float = 1159.0
    max_query_spectra: int = 16
    class_fractions: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    mass_bin_edges: tuple[float, ...] = (157, 200, 250, 300, 350, 400, 500, 650, 850, 1159)
    reference_libraries: tuple[str, ...] = PUBLIC_REFERENCE_LIBRARIES
    require_spectrum_fingerprints: bool = True

    def __post_init__(self) -> None:
        if self.n_folds < 2 or self.max_query_spectra < 1 or self.enveda_sample_size < 0:
            raise ValueError("Require n_folds >= 2, max_query_spectra >= 1, and sample size >= 0")
        if self.max_query_spectra > 16:
            raise ValueError("The test-domain protocol allows at most 16 query spectra per molecule")
        if not self.mass_min < self.mass_max:
            raise ValueError("mass_min must be less than mass_max")
        if len(self.class_fractions) != 3 or any(not np.isfinite(x) or x < 0 for x in self.class_fractions):
            raise ValueError("class_fractions must contain three finite nonnegative values")
        if sum(self.class_fractions) <= 0:
            raise ValueError("At least one class fraction must be positive")
        if len(self.mass_bin_edges) < 2 or any(not np.isfinite(x) for x in self.mass_bin_edges) or any(
            a >= b for a, b in zip(self.mass_bin_edges, self.mass_bin_edges[1:])
        ):
            raise ValueError("mass_bin_edges must be strictly increasing")


def _digest_strings(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def _digest_indices(frame: pl.DataFrame) -> str:
    data = np.asarray(frame["row_id"].sort().to_numpy(), dtype="<i8")
    return hashlib.sha256(data.tobytes()).hexdigest()


def _quotas(total: int, weights: Sequence[float]) -> list[int]:
    if total == 0:
        return [0] * len(weights)
    values = np.asarray(weights, dtype=float)
    if values.sum() <= 0:
        raise ValueError("Cannot allocate rows among zero-weight classes")
    raw = total * values / values.sum()
    result = np.floor(raw).astype(int)
    for index in sorted(range(len(weights)), key=lambda i: (-(raw[i] - result[i]), i))[: total - int(result.sum())]:
        result[index] += 1
    return result.tolist()


def _mass_bin(mass: float, config: CVConfig) -> int:
    return bisect_right(config.mass_bin_edges, mass) - 1


def _prepare_metadata(frame: pl.DataFrame, config: CVConfig) -> tuple[pl.DataFrame, bool]:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing CV metadata columns: {sorted(missing)}")
    if frame["row_id"].null_count() or frame["row_id"].n_unique() != frame.height:
        raise ValueError("row_id must be non-null and globally unique")
    if not frame.schema["row_id"].is_integer():
        raise ValueError("row_id must be an integer column, not rounded/coerced identifiers")
    if frame.height and frame["row_id"].min() < 0:
        raise ValueError("row_id must be nonnegative")
    valid = frame.with_columns(
        pl.col("row_id").cast(pl.Int64),
        pl.col("instrument_type").cast(pl.String).fill_null("").str.contains(r"(?i)tims[\s_-]*tof").alias("_is_tims"),
    ).filter(
        pl.col("is_clean").fill_null(False)
        & pl.col(KEY).is_not_null()
        & (pl.col(KEY).str.len_chars() > 0)
        & pl.col("exact_neutral_mass").is_finite()
        & (pl.col("exact_neutral_mass") > 0)
    )
    if valid.is_empty():
        raise ValueError("No clean, canonicalized spectra are available for CV")
    has_fingerprints = (
        "spectrum_fingerprint" in valid.columns
        and valid["spectrum_fingerprint"].null_count() == 0
        and valid.filter(pl.col("spectrum_fingerprint").cast(pl.String).str.len_chars() == 0).is_empty()
    )
    if config.require_spectrum_fingerprints and not has_fingerprints:
        raise ValueError("Complete spectrum_fingerprint values are required to verify exact-spectrum leakage")
    return valid, has_fingerprints


def _select_pool(valid: pl.DataFrame, config: CVConfig) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, int]]:
    # Define the validation domain from Enveda acquisitions only. A molecule
    # occurring in another timsTOF library must never supply query spectra.
    tims = valid.filter(pl.col("_is_tims") & pl.col("ingest_lib").is_in(QUERY_LIBRARIES))
    info = tims.group_by(KEY).agg(
        pl.col("exact_neutral_mass").min(),
        (pl.col("ingest_lib") == "enveda-np-examples").any().alias("is_natural_product_example"),
        (pl.col("ingest_lib") == "enveda-180").any().alias("has_enveda_180"),
    ).sort(KEY)
    lookup = {row[KEY]: row for row in info.iter_rows(named=True)}
    natural = [key for key, row in lookup.items() if row["is_natural_product_example"]]
    synthetic_bins: dict[int, list[str]] = defaultdict(list)
    for key, row in lookup.items():
        mass = row["exact_neutral_mass"]
        if not row["is_natural_product_example"] and row["has_enveda_180"] and config.mass_min <= mass <= config.mass_max:
            synthetic_bins[_mass_bin(mass, config)].append(key)
    rng = np.random.default_rng(config.seed)
    bins = sorted(synthetic_bins)
    available = sum(map(len, synthetic_bins.values()))
    requested = min(config.enveda_sample_size, available)
    counts = _quotas(requested, [len(synthetic_bins[index]) for index in bins]) if bins else []
    selected = []
    for index, count in zip(bins, counts):
        choices = np.asarray(sorted(synthetic_bins[index]), dtype=object)
        rng.shuffle(choices)
        selected.extend(choices[:count].tolist())
    pool = sorted(set(natural) | set(selected))
    if len(pool) < config.n_folds:
        raise ValueError(f"Validation pool has {len(pool)} molecules, fewer than {config.n_folds} folds")
    return pool, lookup, {
        "natural_product_molecules_available": len(natural),
        "natural_product_molecules_selected": len(natural),
        "enveda_180_molecules_available_in_mass_range": available,
        "enveda_180_molecules_requested": config.enveda_sample_size,
        "enveda_180_molecules_selected": len(selected),
    }


def _assign_folds(pool: list[str], lookup: dict[str, dict[str, Any]], config: CVConfig) -> list[list[str]]:
    strata: dict[tuple[bool, int], list[str]] = defaultdict(list)
    for key in pool:
        row = lookup[key]
        strata[(row["is_natural_product_example"], _mass_bin(row["exact_neutral_mass"], config))].append(key)
    folds: list[list[str]] = [[] for _ in range(config.n_folds)]
    rng = np.random.default_rng(config.seed + 1)
    for label in sorted(strata):
        keys = np.asarray(sorted(strata[label]), dtype=object)
        rng.shuffle(keys)
        # Rotate each stratum into the least-populated folds. This avoids empty
        # folds when many mass/source strata contain fewer than n_folds items.
        order = sorted(range(config.n_folds), key=lambda i: (len(folds[i]), i))
        for index, key in enumerate(keys.tolist()):
            folds[order[index % config.n_folds]].append(key)
    return [sorted(keys) for keys in folds]


def _choose_query_rows(rows: pl.DataFrame, config: CVConfig, has_fingerprints: bool) -> list[int]:
    """Preserve acquisition diversity before filling extra replicate slots."""
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    ordered = sorted(
        rows.iter_rows(named=True),
        key=lambda row: (
            row["ingest_lib"] != "enveda-np-examples",
            hashlib.sha256(f"{config.seed}:{row['row_id']}".encode()).digest(),
            row["row_id"],
        ),
    )
    for row in ordered:
        energy = row.get("collision_energy_ev")
        acquisition = (
            str(row.get("ionization_mode", "")), str(row.get("adduct", "")),
            json.dumps(energy, sort_keys=True, default=str),
        )
        strata[acquisition].append(row)
    result: list[int] = []
    seen_fingerprints: set[str] = set()
    queues = [deque(values) for values in strata.values()]
    while queues and len(result) < config.max_query_spectra:
        next_queues = []
        for queue in queues:
            while queue:
                row = queue.popleft()
                fingerprint = row.get("spectrum_fingerprint")
                if has_fingerprints and fingerprint in seen_fingerprints:
                    continue
                result.append(row["row_id"])
                if has_fingerprints:
                    seen_fingerprints.add(fingerprint)
                break
            if queue:
                next_queues.append(queue)
            if len(result) == config.max_query_spectra:
                break
        queues = next_queues
    return result


def _select_classes(
    fold_keys: list[str], eligible_class1: set[str], config: CVConfig, fold_index: int
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    target = _quotas(len(fold_keys), config.class_fractions)
    rng = np.random.default_rng(config.seed + 100 + fold_index)
    eligible = np.asarray(sorted(eligible_class1), dtype=object)
    rng.shuffle(eligible)
    chosen = set(eligible[: target[0]].tolist())
    remaining = np.asarray(sorted(set(fold_keys) - chosen), dtype=object)
    rng.shuffle(remaining)
    if len(chosen) < target[0] and sum(config.class_fractions[1:]) == 0:
        raise ValueError("Requested only Class 1 but insufficient independent cross-library references exist")
    class23 = _quotas(len(remaining), config.class_fractions[1:])
    mapping = {key: 1 for key in chosen}
    mapping.update({key: 2 for key in remaining[: class23[0]].tolist()})
    mapping.update({key: 3 for key in remaining[class23[0] :].tolist()})
    actual = {f"class_{i}": sum(value == i for value in mapping.values()) for i in (1, 2, 3)}
    target_dict = {f"class_{i + 1}": value for i, value in enumerate(target)}
    return mapping, target_dict, actual


def _write_frame(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, compression="zstd")


def filter_candidate_structures(candidates: pl.DataFrame, forbidden_keys: Sequence[str] | pl.Series) -> pl.DataFrame:
    """Apply the fold's Class 3 blocklist again after adding any external pool."""
    if KEY not in candidates.columns:
        raise ValueError(f"Candidate table must have canonicalized {KEY}; raw inchikey14 is insufficient")
    forbidden = forbidden_keys.to_list() if isinstance(forbidden_keys, pl.Series) else list(forbidden_keys)
    return candidates.filter(pl.col(KEY).is_not_null() & ~pl.col(KEY).is_in(forbidden))


def build_cv_splits(
    clean_meta: pl.DataFrame,
    output_dir: str | Path | None = None,
    summary_path: str | Path | None = None,
    config: CVConfig | None = None,
) -> dict[str, Any]:
    """Build and verify fold manifests without reading spectral payload arrays.

    Files are local/private artifacts. The JSON summary contains counts, schema,
    checks and digests only; it does not publish validation labels or structures.
    No score is computed or invented by constructing a split.
    """
    config = config or CVConfig()
    valid, has_fingerprints = _prepare_metadata(clean_meta, config)
    pool, lookup, selection = _select_pool(valid, config)
    fold_keys_all = _assign_folds(pool, lookup, config)
    assert len({key for fold in fold_keys_all for key in fold}) == len(pool)
    assert sum(map(len, fold_keys_all)) == len(pool)
    assert all(fold_keys_all), "Every fold must contain validation molecules"
    candidates_cols = [KEY, "exact_neutral_mass"]
    if "normalized_smiles" in valid.columns:
        candidates_cols.append("normalized_smiles")
    base_candidates = valid.sort("row_id").select(candidates_cols).unique(subset=[KEY], keep="first", maintain_order=True).sort(KEY)
    query_candidates = valid.filter(
        pl.col("_is_tims")
        & pl.col("ingest_lib").is_in(QUERY_LIBRARIES)
        & pl.col(KEY).is_in(pool)
    )
    query_rows_by_key = {
        key[0]: group for key, group in query_candidates.partition_by(KEY, as_dict=True).items()
    }
    query_selections = {
        key: _choose_query_rows(query_rows_by_key[key], config, has_fingerprints) for key in pool
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "protocol": "molecule_grouped_three_novelty_class_proxy",
        "novelty_class_caveat": "Class 2/3 are controlled local holdouts; no claim of actual PubChem membership or absence is made.",
        "supervised_training_policy": "Exclude every validation canonical molecule; Class 1 is retained only in the independent cross-library reference set.",
        "query_source_policy": "Only timsTOF spectra from enveda-np-examples or enveda-180 may form queries; no other-library fallback is allowed.",
        "query_input_policy": "Load only observed spectrum fields through query row IDs. Never expose normalized_smiles, canonical keys, molecular_formula, exact_neutral_mass or precursor_error_ppm to a model as query features.",
        "external_candidate_policy": "Canonicalize every external candidate with the same RDKit protocol, then reapply forbidden_candidate_keys for each fold.",
        "config": asdict(config),
        "input_rows": clean_meta.height,
        "eligible_clean_rows": valid.height,
        "excluded_unclean_or_invalid_rows": clean_meta.height - valid.height,
        "validation_pool_molecules": len(pool),
        "validation_pool_sha256": _digest_strings(pool),
        "selection": selection,
        "fingerprint_checks_verified": has_fingerprints,
        "fold_validation_keys_disjoint": True,
        "folds": [],
    }
    for fold_index, fold_keys in enumerate(fold_keys_all):
        key_to_id = {key: f"cv{fold_index}_{index:05d}" for index, key in enumerate(fold_keys)}
        row_to_key = {row_id: key for key in fold_keys for row_id in query_selections[key]}
        selected_ids = sorted(row_to_key)
        query_full = valid.filter(pl.col("row_id").is_in(selected_ids)).sort("row_id")
        if has_fingerprints:
            query_fingerprints = query_full["spectrum_fingerprint"].unique().to_list()
            no_query_duplicates = ~pl.col("spectrum_fingerprint").is_in(query_fingerprints)
        else:
            query_fingerprints = []
            no_query_duplicates = pl.lit(True)
        cross_library = valid.filter(
            pl.col("ingest_lib").is_in(config.reference_libraries)
            & ~pl.col("_is_tims") & pl.col(KEY).is_in(fold_keys)
            & no_query_duplicates
        )
        eligible_class1 = set(cross_library[KEY].unique().to_list())
        classes, requested_classes, actual_classes = _select_classes(fold_keys, eligible_class1, config, fold_index)
        class1 = [key for key, value in classes.items() if value == 1]
        class2 = [key for key, value in classes.items() if value == 2]
        class3 = [key for key, value in classes.items() if value == 3]
        train = valid.filter(~pl.col(KEY).is_in(fold_keys) & no_query_duplicates)
        reference = valid.filter(
            (
                ~pl.col(KEY).is_in(fold_keys)
                | (pl.col(KEY).is_in(class1) & pl.col("ingest_lib").is_in(config.reference_libraries) & ~pl.col("_is_tims"))
            ) & no_query_duplicates
        )
        candidates = filter_candidate_structures(base_candidates, class3)
        # Assertions operate on full metadata, not merely row ID overlap.
        checks: dict[str, bool | None] = {
            "all_queries_timsTOF": query_full["_is_tims"].all(),
            "all_queries_from_enveda_libraries": query_full["ingest_lib"].is_in(QUERY_LIBRARIES).all(),
            "query_row_ids_absent_from_train": train.filter(pl.col("row_id").is_in(selected_ids)).is_empty(),
            "query_row_ids_absent_from_reference": reference.filter(pl.col("row_id").is_in(selected_ids)).is_empty(),
            "all_validation_molecules_absent_from_supervised_train": train.filter(pl.col(KEY).is_in(fold_keys)).is_empty(),
            "class2_and_class3_molecules_absent_from_reference": reference.filter(pl.col(KEY).is_in(class2 + class3)).is_empty(),
            "all_validation_timsTOF_spectra_absent_from_reference": reference.filter(pl.col(KEY).is_in(fold_keys) & pl.col("_is_tims")).is_empty(),
            "class1_has_independent_cross_library_reference": set(class1).issubset(set(reference[KEY].unique().to_list())),
            "class2_structures_retained_in_candidates": set(class2).issubset(set(candidates[KEY].to_list())),
            "class3_structures_absent_from_candidates": not (set(class3) & set(candidates[KEY].to_list())),
            "query_fingerprints_absent_from_train": train.filter(pl.col("spectrum_fingerprint").is_in(query_fingerprints)).is_empty() if has_fingerprints else None,
            "query_fingerprints_absent_from_reference": reference.filter(pl.col("spectrum_fingerprint").is_in(query_fingerprints)).is_empty() if has_fingerprints else None,
        }
        group_counts = query_full.group_by(KEY).len()["len"]
        checks["query_spectrum_count_between_1_and_16"] = (
            query_full[KEY].n_unique() == len(fold_keys)
            and group_counts.min() >= 1
            and group_counts.max() <= config.max_query_spectra
        )
        if not all(value is True for value in checks.values() if value is not None):
            raise AssertionError(f"CV leakage check failed in fold {fold_index}: {checks}")
        ground_truth = base_candidates.filter(pl.col(KEY).is_in(fold_keys)).with_columns(
            pl.col(KEY).replace_strict(key_to_id).alias("molecule_id"),
            pl.col(KEY).replace_strict(classes, return_dtype=pl.Int64).alias("novelty_class"),
        ).sort("molecule_id")
        query_indices = query_full.select("row_id", KEY).with_columns(
            pl.col(KEY).replace_strict(key_to_id).alias("molecule_id")
        ).drop(KEY)
        train_indices = train.select("row_id").sort("row_id")
        reference_indices = reference.select("row_id").sort("row_id")
        files = {
            "train_indices": train_indices,
            "reference_indices": reference_indices,
            "candidate_structures": candidates,
            "forbidden_candidate_keys": pl.DataFrame({KEY: class3}, schema={KEY: pl.String}).sort(KEY),
            "query_indices": query_indices,
            "ground_truth": ground_truth,
        }
        paths = {}
        if output_dir is not None:
            fold_dir = Path(output_dir) / f"fold_{fold_index}"
            for name, frame in files.items():
                path = fold_dir / f"{name}.parquet"
                _write_frame(frame, path)
                paths[name] = str(path.resolve())
        fold_summary = {
            "fold": fold_index,
            "validation_molecules": len(fold_keys),
            "natural_product_molecules": sum(lookup[key]["is_natural_product_example"] for key in fold_keys),
            "validation_keys_sha256": _digest_strings(fold_keys),
            "class1_eligible_molecules": len(eligible_class1),
            "requested_class_counts": requested_classes,
            "class_counts": actual_classes,
            "class1_shortfall_reallocated_to_class2_and_class3": requested_classes["class_1"] - actual_classes["class_1"],
            "query_spectra": query_indices.height,
            "query_spectra_per_molecule": {"min": group_counts.min(), "median": group_counts.median(), "max": group_counts.max()},
            "supervised_train_spectra": train_indices.height,
            "reference_spectra": reference_indices.height,
            "candidate_structures": candidates.height,
            "excluded_query_duplicate_training_spectra": valid.filter(~pl.col(KEY).is_in(fold_keys)).height - train.height,
            "checks": checks,
            "all_required_checks_verified": has_fingerprints and all(value is True for value in checks.values()),
            "query_row_ids_sha256": _digest_indices(query_indices),
            "train_row_ids_sha256": _digest_indices(train_indices),
            "reference_row_ids_sha256": _digest_indices(reference_indices),
            "schemas": {name: {column: str(dtype) for column, dtype in frame.schema.items()} for name, frame in files.items()},
            "artifacts": paths,
        }
        result["folds"].append(fold_summary)
    result["all_required_checks_verified"] = all(fold["all_required_checks_verified"] for fold in result["folds"])
    if summary_path is not None:
        destination = Path(summary_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
