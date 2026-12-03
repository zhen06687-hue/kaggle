"""Deterministic, aligned MS/MS peak processing.

Only the precursor + 2 Da exclusion is an official test curation constraint.
Intensity-floor and top-k choices are configurable modelling decisions, not a
claim that the organiser applied those transformations to the hidden test set.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class CleanSpectrum:
    mzs: np.ndarray
    intensities: np.ndarray
    neutral_losses: np.ndarray
    original_peak_count: int
    dropped_peak_count: int

    def as_dict(self) -> dict:
        return {
            "ms2_mzs": self.mzs.tolist(),
            "ms2_normalized_intensities": self.intensities.tolist(),
            "neutral_losses": self.neutral_losses.tolist(),
            "original_peak_count": self.original_peak_count,
            "dropped_peak_count": self.dropped_peak_count,
        }


def _peak_arrays(mzs: Sequence[float] | None, intensities: Sequence[float] | None):
    if mzs is None and intensities is None:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if mzs is None or intensities is None:
        raise ValueError("Both aligned peak arrays must be supplied, or both null")
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.ndim != 1 or intensity.ndim != 1:
        raise ValueError("Peak arrays must be one dimensional")
    if mz.size != intensity.size:
        raise ValueError("m/z and intensity arrays have different lengths")
    return mz, intensity


def clean_spectrum(
    ms2_mzs: Sequence[float] | None,
    ms2_normalized_intensities: Sequence[float] | None,
    precursor_mz: float,
    *,
    relative_intensity_floor: float = 1e-4,
    top_k: int | None = 256,
    precursor_tolerance_da: float = 2.0,
) -> CleanSpectrum:
    """Clean aligned arrays without changing the order of their pairing.

    Invalid/nonfinite peaks, nonpositive m/z, and nonpositive intensities are
    discarded. An invalid precursor or malformed arrays raises ``ValueError``.
    Ties at the top-k boundary prefer lower m/z, then original peak position.
    Output is sorted by m/z. ``precursor_mz - peak_mz`` can be negative for
    isotope peaks in the retained +2 Da region; these values are not clipped.
    """
    try:
        precursor = float(precursor_mz)
    except (TypeError, ValueError) as exc:
        raise ValueError("precursor_mz must be a positive finite number") from exc
    if not np.isfinite(precursor) or precursor <= 0:
        raise ValueError("precursor_mz must be a positive finite number")
    if not np.isfinite(relative_intensity_floor) or not 0 <= relative_intensity_floor <= 1:
        raise ValueError("relative_intensity_floor must lie in [0, 1]")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if not np.isfinite(precursor_tolerance_da) or precursor_tolerance_da < 0:
        raise ValueError("precursor_tolerance_da must be finite and nonnegative")
    mz, intensity = _peak_arrays(ms2_mzs, ms2_normalized_intensities)
    original_count = mz.size
    good = (
        np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        & (mz <= precursor + precursor_tolerance_da)
    )
    mz, intensity = mz[good], intensity[good]
    if intensity.size:
        intensity = intensity / intensity.max()
        keep = intensity >= relative_intensity_floor
        mz, intensity = mz[keep], intensity[keep]
        if top_k is not None and mz.size > top_k:
            # Stable deterministic tie breaking is important for cached features.
            order = np.lexsort((np.arange(mz.size), mz, -intensity))[:top_k]
            mz, intensity = mz[order], intensity[order]
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
    return CleanSpectrum(mz, intensity, precursor - mz, original_count, original_count - mz.size)


def spectrum_fingerprint(ms2_mzs, ms2_normalized_intensities) -> str | None:
    """Hash exact peak content, independent of peak order and metadata.

    All numbers are encoded as little-endian float64; no rounding or tolerance
    merges near-duplicates. Invalid/nonfinite/empty arrays return ``None``.
    This is an exact-content safeguard, not a near-duplicate detector.
    """
    try:
        mz, intensity = _peak_arrays(ms2_mzs, ms2_normalized_intensities)
    except (TypeError, ValueError):
        return None
    if not mz.size or not np.all(np.isfinite(mz)) or not np.all(np.isfinite(intensity)):
        return None
    order = np.lexsort((intensity, mz))
    mz = np.asarray(mz[order], dtype="<f8").copy()
    intensity = np.asarray(intensity[order], dtype="<f8").copy()
    mz[mz == 0] = 0  # Match floating-point equality for signed zero.
    intensity[intensity == 0] = 0
    digest = hashlib.sha256(b"casmi26-peak-pairs-f64-v1\0")
    digest.update(struct.pack("<Q", int(mz.size)))
    digest.update(mz.tobytes())
    digest.update(intensity.tobytes())
    return digest.hexdigest()
