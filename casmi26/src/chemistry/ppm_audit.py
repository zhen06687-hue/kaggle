"""Check mass arithmetic against recorded ppm without assuming noiseless spectra."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.chemistry.adducts import precursor_error_ppm
from src.data.audit import NumericSummary


def audit_precursor_ppm(metadata_path, output_path=None, batch_size=65536):
    counts = Counter()
    unsupported = Counter()
    summaries = {}
    aggregate = NumericSummary(seed=42)
    within = Counter()
    columns = ["precursor_mz", "exact_neutral_mass", "adduct", "precursor_error_ppm"]
    for batch in pq.ParquetFile(metadata_path).iter_batches(batch_size=batch_size, columns=columns):
        groups = defaultdict(list)
        for row in batch.to_pylist():
            counts["rows"] += 1
            try:
                values = [float(row[key]) for key in ("precursor_mz", "exact_neutral_mass", "precursor_error_ppm")]
                valid = all(np.isfinite(value) for value in values) and all(value > 0 for value in values[:2])
            except (TypeError, ValueError):
                valid = False
            if not valid:
                counts["missing_or_invalid_mass_mz_or_recorded_ppm"] += 1
                continue
            groups[row["adduct"]].append(values)
        for adduct, values in groups.items():
            values = np.asarray(values)
            try:
                residuals = precursor_error_ppm(values[:, 0], values[:, 1], adduct) - values[:, 2]
            except ValueError:
                unsupported[str(adduct)] += len(values)
                continue
            counts["comparable_rows"] += len(values)
            summaries.setdefault(adduct, NumericSummary(seed=42))
            for residual in residuals:
                aggregate.add(residual)
                summaries[adduct].add(residual)
                within[adduct] += abs(residual) < .01
    comparable = counts["comparable_rows"]
    result = {
        "counts": dict(counts), "unsupported_adduct_counts": dict(unsupported),
        "formula": "(measured_mz - theoretical_mz) / theoretical_mz * 1e6 minus recorded_ppm",
        "metadata_residual_ppm": aggregate.result(),
        "fraction_abs_residual_below_0_01_ppm": sum(within.values()) / comparable if comparable else None,
        "by_adduct": {key: {"residual_ppm": value.result(),
                              "fraction_abs_residual_below_0_01_ppm": within[key] / value.count}
                       for key, value in sorted(summaries.items())},
        "interpretation": "Metadata disagreement requires investigation of curation, adducts, rounding and calibration; it is not proof of zero acquisition error.",
    }
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2) + "\n")
    return result
