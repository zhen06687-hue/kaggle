"""Stage 5 cross-polarity neutral-loss evidence with fold-safe base retrieval.

Cross-mode evidence never masquerades as direct-fragment entropy/cosine and
therefore cannot trigger the high-entropy exact-library Rank-1 protection.
Only explicitly singly charged precursor adducts are eligible; analog mass
transforms retain the original same-polarity policy.
"""
from dataclasses import replace
from collections import OrderedDict
import json
from pathlib import Path
import re

import numpy as np

from .spectral_library import SpectrumLibrary, _neutral_loss_entropy


def _polarity(value):
    value = str(value).strip().lower()
    return {"positive": "+", "pos": "+", "+": "+", "negative": "-", "neg": "-", "-": "-"}.get(value)


def _single_charge_adduct(value, polarity):
    # Explicit charge notation: do not treat missing/unknown precursor charge
    # as singly charged or compare losses from multiply charged ions.
    text = str(value).replace(" ", "")
    match = re.fullmatch(r"\[[^\[\]]+\](1?)([+-])", text)
    return match is not None and match[2] == polarity


def cross_polarity_loss_eligible(query, reference, *, analog=False):
    qmode, rmode = _polarity(query.get("ionization_mode")), _polarity(reference.get("ionization_mode"))
    return (not analog and qmode is not None and rmode is not None and qmode != rmode
            and _single_charge_adduct(query.get("adduct"), qmode)
            and _single_charge_adduct(reference.get("adduct"), rmode))


class Stage5SpectrumLibrary(SpectrumLibrary):
    """Base readonly mass-window/mask searches plus separately limited loss evidence.

    Reuses every base index/mmap and applies ``allowed_reference_ids`` before
    scoring. External references require IK14-based fold masks in their own
    index order; raw competition row IDs cannot be reused on an appended index.
    """
    def _score(self, query, index, params, delta=0.0, analog=False):
        mz, intensity, _, row = self._reference(index)
        qmode, rmode = _polarity(query.get("ionization_mode")), _polarity(row.get("ionization_mode"))
        if qmode is not None and rmode is not None and qmode != rmode:
            if not cross_polarity_loss_eligible(query, row, analog=analog):
                # Existing continuous-evidence scans explicitly request every
                # polarity and expect a score dictionary for each permitted
                # pair. An unsupported cross-mode pair contributes no evidence.
                if not params.same_mode_only:
                    return {name: 0.0 for name in ("entropy", "neutral_loss_entropy", "sqrt_cosine",
                                                   "instrument_match", "adduct_match", "energy_match")}
                return None
            loss = _neutral_loss_entropy(query["mz"], query["p"], query["precursor_mz"],
                                         mz, intensity, float(row["precursor_mz"]),
                                         params.fragment_tolerance_da, params.fragment_tolerance_ppm)
            return {"entropy": 0.0, "neutral_loss_entropy": float(loss), "sqrt_cosine": 0.0,
                    "instrument_match": 0.0, "adduct_match": 0.0, "energy_match": 0.0}
        # Normalize known spellings on both sides so '+' and 'positive' do not
        # accidentally count as cross-mode or get rejected by raw-string tests.
        if qmode is not None and qmode == rmode:
            return super()._score(query, index, replace(params, same_mode_only=False), delta, analog)
        # Missing polarity remains subject to the preexisting base policy; it
        # never qualifies for our cross-polarity extension.
        return super()._score(query, index, params, delta, analog)


class MultiSourceSpectrumLibrary(Stage5SpectrumLibrary):
    """Virtual global index over immutable source mmaps; never copies peak arrays.

    Official raw IDs retain their values. External raw IDs are offset by the
    original raw-row count, whereas index positions are offset by indexed-row
    counts. A base-only input mask is extended with external rows; callers MUST
    apply the current view's forbidden IK14 mask to the concatenated metadata.
    ``mask_for_view`` performs that operation explicitly. The current-view mask
    must also be used by library guarding and network/reference features.
    """
    def __init__(self, base_library, external_libraries, *, source_descriptors=()):
        import polars as pl
        self.libraries = [base_library, *external_libraries]
        self.base_library = base_library
        # Stage4's parallel worker descriptor uses this base origin. Actual
        # external descriptors are independently cache-bound by the Stage5
        # caller; no merged peak tree is created at this path.
        self.index_dir = base_library.index_dir
        self.base_index_rows = base_library.metadata.height
        self.base_raw_rows = len(base_library.row_id_to_index)
        self.index_offsets = np.r_[0, np.cumsum([x.metadata.height for x in self.libraries])]
        self.raw_offsets = np.r_[0, np.cumsum([len(x.row_id_to_index) for x in self.libraries])]
        parts, mappings = [], []
        for i, library in enumerate(self.libraries):
            parts.append(library.metadata.with_columns(
                (pl.col("row_id") + int(self.raw_offsets[i])).alias("row_id")))
            mapping = np.asarray(library.row_id_to_index).copy()
            mapping[mapping >= 0] += self.index_offsets[i]
            mappings.append(mapping)
        self.metadata = pl.concat(parts, how="vertical_relaxed")
        self.row_id_to_index = np.concatenate(mappings)
        self._row_ids = self.metadata["row_id"].to_numpy()
        self._mask_cache = OrderedDict()
        masses = self.metadata["exact_neutral_mass"].to_numpy()
        self.mass_order = np.argsort(masses, kind="stable").astype(np.int64)
        self.sorted_masses = masses[self.mass_order]
        self.manifest = {**base_library.manifest, "stage5_virtual_sources": list(source_descriptors),
                         "stage5_total_indexed_rows": self.metadata.height,
                         "stage5_total_raw_rows": len(self.row_id_to_index)}
        self.source_descriptors = tuple(source_descriptors)

    def prepare_reference_mask(self, allowed_reference_ids=None):
        if allowed_reference_ids is None:
            return np.ones(self.metadata.height, dtype=bool)
        values = np.asarray(allowed_reference_ids)
        if values.dtype == bool and values.ndim == 1:
            if len(values) == self.metadata.height:
                return values
            if len(values) == self.base_index_rows:
                return np.r_[values, np.ones(self.metadata.height - self.base_index_rows, dtype=bool)]
            raise ValueError("Reference mask must match base or complete global index rows")
        if values.ndim != 1 or (values.size and not np.issubdtype(values.dtype, np.integer)):
            raise ValueError("Reference row IDs must be a one-dimensional integer vector")
        if values.size and (values.min() < 0 or values.max() >= len(self.row_id_to_index)):
            raise ValueError("Global reference row ID out of range")
        values = values.astype(np.int64)
        mask = np.zeros(self.metadata.height, dtype=bool)
        indexes = self.row_id_to_index[values]
        mask[indexes[indexes >= 0]] = True
        # Base raw-ID lists are the legacy official reference policy. External
        # spectra are eligible only after the caller applies identity masks.
        if not values.size or values.max() < self.base_raw_rows:
            mask[self.base_index_rows:] = True
        return mask

    def mask_for_view(self, base_reference_ids, forbidden_reference_keys):
        mask = self.prepare_reference_mask(base_reference_ids).copy()
        forbidden = frozenset(str(key) for key in forbidden_reference_keys)
        if forbidden:
            mask &= ~self.metadata["tautomer_inchikey14"].is_in(sorted(forbidden)).to_numpy()
        return mask

    def _window(self, mass, ppm, allowed_mask):
        parts = []
        for i, library in enumerate(self.libraries):
            start, stop = map(int, self.index_offsets[i:i + 2])
            local_mask = None if allowed_mask is None else allowed_mask[start:stop]
            parts.append(library._window(mass, ppm, local_mask) + start)
        return np.concatenate(parts).astype(np.int64, copy=False)

    def _reference(self, index):
        if not 0 <= index < self.metadata.height:
            raise IndexError(index)
        source = int(np.searchsorted(self.index_offsets[1:], index, side="right"))
        local_index = int(index - self.index_offsets[source])
        mz, p, w, row = self.libraries[source]._reference(local_index)
        row = {**row, "row_id": int(row["row_id"] + self.raw_offsets[source]),
               "reference_namespace": "official" if source == 0 else f"external-{source}"}
        return mz, p, w, row


def from_descriptors(base_library, descriptors, *, verifier):
    """Validate each external source receipt before opening its readonly index."""
    libraries = []
    for descriptor in descriptors:
        root = Path(descriptor["root"])
        manifest_path = root / "manifest.json"
        document, actual_sha = verifier.manifest(manifest_path, descriptor["manifest_sha256"])
        if (actual_sha != descriptor["manifest_sha256"] or document.get("status") != "complete"
                or document.get("stage5_external_source", {}).get("record_filtering_verified") is not True):
            raise ValueError("External spectrum index lacks its acquired, record-reviewed source binding")
        for row in document["files"]:
            name = row["name"]
            if Path(name).name != name:
                raise ValueError("External index asset must be a basename")
            verifier.verify(root / name, row["sha256"], expected_bytes=row["size_bytes"])
        libraries.append(SpectrumLibrary(root))
    return MultiSourceSpectrumLibrary(base_library, libraries, source_descriptors=descriptors)


def collect_continuous_stage2_evidence(spectra, library, allowed_reference_ids, *, candidate_keys=None,
        config=None, enable_analog=True, denied_reference_keys=(), max_extra_reference_spectra=10000,
        max_extra_reference_pairs=100000):
    """Stage5 collector: same-mode peak counts and separate opposite-mode losses.

    Signature matches the frozen Stage4 collector for worker integration. The
    legacy ``cross_mode_best_entropy`` direct-fragment feature is kept at zero;
    genuine cross-polarity loss evidence has an explicitly named field and the
    ordinary neutral-loss component. No forbidden-reference identity is scored.
    """
    import time
    from src.pipeline.stage2 import collect_molecule_features, configuration, observed_spectra
    from src.pipeline import stage4_features as legacy_features
    from .spectral_library import _params, _queries
    settings = configuration(config)
    if (type(max_extra_reference_spectra) is not int or max_extra_reference_spectra < 1
            or type(max_extra_reference_pairs) is not int or max_extra_reference_pairs < 1):
        raise ValueError("Positive explicit supplementary retrieval budgets required")
    mask = library.prepare_reference_mask(allowed_reference_ids).copy()
    denied = frozenset(denied_reference_keys)
    if denied:
        mask &= ~library.metadata["tautomer_inchikey14"].is_in(sorted(denied)).to_numpy()
    started = time.monotonic()
    result = collect_molecule_features(spectra, library, mask, candidate_keys=candidate_keys,
                                      config=settings, enable_analog=enable_analog)
    base_seconds = time.monotonic() - started
    extra_started = time.monotonic()
    params = _params(settings)
    prepared = _queries(observed_spectra(spectra), params)
    selected = set()
    for hypothesis in result["mass"]["mass_hypotheses"][:settings["max_mass_hypotheses"]]:
        mass = float(hypothesis["neutral_mass"])
        ppm = max(params.mass_ppm, float(hypothesis.get("ppm_window", params.mass_ppm)))
        selected.update(map(int, library._window(mass, ppm, mask)))
    diagnostics = {"algorithm": "stage5-same-polarity-peaks-opposite-single-charge-neutral-loss-v1",
        "base_retrieval_seconds": base_seconds, "extra_references_in_allowed_mass_windows": len(selected),
        "extra_query_reference_pairs": len(selected) * len(prepared), "source_reference_mask_reused": True,
        "denied_reference_keys": len(denied), "partial_maxima_returned_as_complete": False,
        "matched_peaks_definition": "maximum direct non-reusing count over known SAME-polarity permitted pairs only",
        "cross_mode_best_entropy_definition": "zero; opposite-polarity fragment masses are not exact-fragment evidence",
        "cross_mode_best_neutral_loss_entropy_definition": "maximum loss entropy over explicit singly charged opposite-polarity pairs"}
    if len(selected) > max_extra_reference_spectra or len(selected) * len(prepared) > max_extra_reference_pairs:
        diagnostics.update(status="SUPPLEMENTARY_BUDGET_EXCEEDED", complete=False,
                           extra_retrieval_seconds=time.monotonic() - extra_started)
        result["continuous_diagnostics"] = diagnostics
        return result
    allowed_keys = None if candidate_keys is None else frozenset(candidate_keys)
    extra, representatives = {}, {}
    all_modes = replace(params, same_mode_only=False)
    for index in sorted(selected):
        reference_mz, reference_p, _, reference = library._reference(index)
        key = reference["tautomer_inchikey14"]
        if key in denied or allowed_keys is not None and key not in allowed_keys:
            continue
        row = extra.setdefault(key, {"matched_peaks": 0, "same_mode_best_entropy": 0.,
            "cross_mode_best_entropy": 0., "cross_mode_best_neutral_loss_entropy": 0.,
            "cross_mode_query_neutral_loss_entropy": [0.] * len(prepared), "mode_pairs_complete": True})
        representatives.setdefault(key, reference)
        for query_position, query in enumerate(prepared):
            qmode, rmode = _polarity(query.get("ionization_mode")), _polarity(reference.get("ionization_mode"))
            if qmode is None or rmode is None:
                row["mode_pairs_complete"] = False
                continue
            if qmode == rmode:
                score = library._score(query, index, all_modes)
                if score is None:
                    raise RuntimeError("Same-mode supplemental scorer dropped a permitted pair")
                row["matched_peaks"] = max(row["matched_peaks"], legacy_features.matched_peak_count(
                    query["mz"], reference_mz, tolerance_da=params.fragment_tolerance_da,
                    tolerance_ppm=params.fragment_tolerance_ppm))
                row["same_mode_best_entropy"] = max(row["same_mode_best_entropy"], float(score["entropy"]))
            elif cross_polarity_loss_eligible(query, reference):
                loss = _neutral_loss_entropy(query["mz"], query["p"], query["precursor_mz"],
                    reference_mz, reference_p, float(reference["precursor_mz"]),
                    params.fragment_tolerance_da, params.fragment_tolerance_ppm)
                row["cross_mode_best_neutral_loss_entropy"] = max(row["cross_mode_best_neutral_loss_entropy"], float(loss))
                row["cross_mode_query_neutral_loss_entropy"][query_position] = max(
                    row["cross_mode_query_neutral_loss_entropy"][query_position], float(loss))
    existing = {row["tautomer_inchikey14"]: row for row in result["multi"]}
    for key, measurements in extra.items():
        if key not in existing:
            reference = representatives[key]
            row = {"tautomer_inchikey14": key, "normalized_smiles": reference["normalized_smiles"],
                "exact_neutral_mass": float(reference["exact_neutral_mass"]),
                "reference_row_id": int(reference["row_id"]), "fused_score": 0., "score": 0.,
                "components": {}, "candidate_origin": "cross_polarity_neutral_loss_evidence_only"}
            result["multi"].append(row)
            existing[key] = row
        row = existing[key]
        row["matched_peaks"] = measurements["matched_peaks"]
        row["cross_mode_best_entropy"] = 0.
        row["cross_mode_best_neutral_loss_entropy"] = measurements["cross_mode_best_neutral_loss_entropy"]
        if measurements["mode_pairs_complete"]:
            row["same_mode_best_entropy"] = measurements["same_mode_best_entropy"]
        components = row.setdefault("components", {})
        components["matched_peaks"] = measurements["matched_peaks"]
        components["neutral_loss_entropy"] = max(float(components.get("neutral_loss_entropy", 0.)),
                                                  measurements["cross_mode_best_neutral_loss_entropy"])
        # The ranker reads per-query components preferentially. Preserve the
        # actual query position of every measured loss rather than broadcasting
        # a global best loss to all spectra or silently leaving the old zeros.
        query_components = row.get("query_components")
        if query_components:
            if len(query_components) != len(prepared):
                raise ValueError("Stage5 spectral query components lost observation alignment")
            for position, query_component in enumerate(query_components):
                query_component["neutral_loss_entropy"] = max(
                    float(query_component.get("neutral_loss_entropy", 0.)),
                    measurements["cross_mode_query_neutral_loss_entropy"][position])
    diagnostics.update(status="CONTINUOUS_SPECTRAL_EVIDENCE_COMPLETED", complete=True,
        extra_candidate_keys=len(extra), peak_count_backend=legacy_features._PEAK_COUNT_BACKEND,
        extra_retrieval_seconds=time.monotonic() - extra_started)
    result["continuous_diagnostics"] = diagnostics
    return result
