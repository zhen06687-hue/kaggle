"""One-hop, observed-spectrum network features from original model predictions.

An edge is not an identification: it requires a known signed mass change and
modified entropy >= .60. Chemistry is applied only to an independently confident
original prediction. Newly propagated candidates never become anchors. CV callers
must use one held-out context per network, so another fold cannot expose labels.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from src.analog.analog_propagation import enumerate_analog_candidates
from src.chemistry.adducts import parse_adduct, precursor_mz_to_neutral_mass
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.retrieval.spectral_library import modified_entropy_similarity
from .virtual_np_expansion import resolve_transformations, _key, _positive

FORBIDDEN_OBSERVED_FIELDS = frozenset({"normalized_smiles", "canonical_smiles", "smiles",
    "tautomer_inchikey14", "inchikey", "inchikey14", "molecular_formula", "exact_neutral_mass",
    "truth", "truth_smiles", "true_key", "novelty_class"})
MODEL_SCOPES = frozenset({"heldout_model", "production_model", "heldout_reference_match", "production_reference_match"})


@dataclass(frozen=True)
class AnchorPrediction:
    smiles: str
    confidence: float
    margin: float
    context_id: str
    model_scope: str

    def __post_init__(self):
        if (not isinstance(self.smiles, str) or not self.smiles.strip()
                or not self.context_id or self.model_scope not in MODEL_SCOPES
                or isinstance(self.confidence, (bool, np.bool_)) or isinstance(self.margin, (bool, np.bool_))
                or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1
                or not math.isfinite(self.margin) or not 0 <= self.margin <= 1):
            raise ValueError("Anchors need calibrated confidence/margin and an explicit model context")


def _observed_scan(row, *, max_peaks):
    if FORBIDDEN_OBSERVED_FIELDS.intersection(row):
        raise ValueError("Network spectra must contain observed fields, not structural labels")
    try:
        precursor, adduct = float(row["precursor_mz"]), str(row["adduct"])
        spec = parse_adduct(adduct)
        mz, intensity = np.asarray(row["ms2_mzs"], float), np.asarray(row["ms2_normalized_intensities"], float)
        if mz.ndim != 1 or intensity.shape != mz.shape or not math.isfinite(precursor) or precursor <= 0:
            return None
        keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        mz, intensity = mz[keep], intensity[keep]
        if not len(mz):
            return None
        selected = np.argsort(-intensity, kind="stable")[:max_peaks]
        selected = selected[np.argsort(mz[selected], kind="stable")]
        return {"mzs": mz[selected], "intensities": intensity[selected], "precursor_mz": precursor,
            "adduct": spec, "neutral_mass": precursor_mz_to_neutral_mass(precursor, adduct)}
    except (KeyError, ValueError, TypeError):
        return None


def build_test_network(observed_spectra_by_id, mass_by_id=None, *, context_id, context_kind="production",
        transforms=None, include_composed=False, entropy_threshold=.60, delta_ppm=10.,
        fragment_ppm=10., fragment_tolerance_da=.02, max_spectra_per_query=6,
        max_peaks=256, minimum_peaks=3, max_neighbors=8, max_pair_evaluations=10000,
        max_seconds=5., clock=None):
    """Build directed target <- parent edges, with charge-correct observed shifts.

    Multi-charged and different-adduct pairs are omitted: fragment charges and
    adduct changes cannot safely be inferred from the precursor alone. Explicit
    neutral masses, when supplied, must themselves come from observed data.
    An explicit ``max_seconds=None`` selects deterministic bounded work: the
    pair/spectrum/peak/neighbor limits still apply, and elapsed time is audit
    data rather than a candidate-selection criterion.
    """
    if not isinstance(context_id, str) or not context_id or context_kind not in {"production", "heldout"}:
        raise ValueError("One explicit heldout/production context is required")
    if not .60 <= entropy_threshold <= 1 or not 0 < delta_ppm <= 12 or not 0 < fragment_ppm <= 20:
        raise ValueError("Network thresholds must be conservative and finite")
    if (not math.isfinite(fragment_tolerance_da) or fragment_tolerance_da < 0
            or (max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0))):
        raise ValueError("Invalid fragment tolerance or runtime budget")
    for name, value in (("max_spectra_per_query", max_spectra_per_query), ("max_peaks", max_peaks),
            ("minimum_peaks", minimum_peaks), ("max_neighbors", max_neighbors), ("max_pair_evaluations", max_pair_evaluations)):
        _positive(value, name)
    clock = time.monotonic if clock is None else clock
    started = clock()
    specs = resolve_transformations(transforms, include_composed=include_composed)
    scans, masses = {}, {}
    audit = {"context_id": context_id, "context_kind": context_kind, "input_queries": len(observed_spectra_by_id),
        "pair_evaluations": 0, "incompatible_charge_or_adduct_pairs": 0,
        "pair_cap_reached": False, "deadline_reached": False,
        "truth_fields_consulted": False, "maximum_hops": 1,
        "entropy_threshold": entropy_threshold, "mass_delta_ppm": delta_ppm,
        "elementary_rules": sum(not spec.steps for spec in specs),
        "composed_rules": sum(bool(spec.steps) for spec in specs)}
    for query_id, rows in observed_spectra_by_id.items():
        if not isinstance(query_id, str) or not query_id:
            raise ValueError("Query IDs must be nonempty strings")
        values = []
        for row in rows:
            scan = _observed_scan(row, max_peaks=max_peaks)
            if scan is not None and len(scan["mzs"]) >= minimum_peaks:
                values.append(scan)
            if len(values) >= max_spectra_per_query:
                break
        scans[query_id] = values
        mass = (mass_by_id.get(query_id) if mass_by_id is not None
                else np.median([s["neutral_mass"] for s in values]) if values else None)
        if mass is not None and math.isfinite(float(mass)) and float(mass) > 0:
            masses[query_id] = float(mass)
    ordered = sorted(masses, key=lambda q: (masses[q], q))
    sorted_masses = np.asarray([masses[q] for q in ordered])
    pairs = {}
    pair_cap = False
    for target_id in ordered:
        target = masses[target_id]
        for rule in specs:
            center = target - rule.delta_mass
            if center <= 0:
                continue
            # A product-side tolerance agrees with the later chemistry filter.
            error = target * delta_ppm * 1e-6
            lo = int(np.searchsorted(sorted_masses, center - error, side="left"))
            hi = int(np.searchsorted(sorted_masses, center + error, side="right"))
            for parent_id in ordered[lo:hi]:
                if parent_id != target_id:
                    if (target_id, parent_id) not in pairs and len(pairs) >= max_pair_evaluations:
                        pair_cap = True
                        break
                    pairs.setdefault((target_id, parent_id), []).append(rule.id)
            if pair_cap:
                break
        if pair_cap:
            break
    audit["pair_cap_reached"] = pair_cap
    edges = []
    for (target_id, parent_id), transform_ids in sorted(pairs.items()):
        if audit["pair_evaluations"] >= max_pair_evaluations:
            audit["pair_cap_reached"] = True
            break
        if max_seconds is not None and clock() - started >= max_seconds:
            audit["deadline_reached"] = True
            break
        audit["pair_evaluations"] += 1
        best = 0.
        for target_scan in scans[target_id]:
            for parent_scan in scans[parent_id]:
                a, b = target_scan["adduct"], parent_scan["adduct"]
                if abs(a.charge) != 1 or a.multiplier != 1 or a != b:
                    audit["incompatible_charge_or_adduct_pairs"] += 1
                    continue
                best = max(best, modified_entropy_similarity(target_scan["mzs"], target_scan["intensities"],
                    parent_scan["mzs"], parent_scan["intensities"],
                    target_scan["precursor_mz"] - parent_scan["precursor_mz"],
                    tolerance_da=fragment_tolerance_da, tolerance_ppm=fragment_ppm))
        if best >= entropy_threshold:
            edges.append({"target_id": target_id, "parent_id": parent_id,
                "target_neutral_mass": masses[target_id], "parent_neutral_mass": masses[parent_id],
                "modified_entropy": best, "transform_ids": sorted(set(transform_ids)),
                "context_id": context_id})
    retained = []
    for target_id in ordered:
        retained.extend(sorted((e for e in edges if e["target_id"] == target_id),
            key=lambda e: (-e["modified_entropy"], e["parent_id"]))[:max_neighbors])
    audit.update(retained_edges=len(retained), queries_with_edges=len({e["target_id"] for e in retained}),
        queries_with_valid_mass=len(masses), queries_with_eligible_spectra=sum(bool(v) for v in scans.values()),
        elapsed_seconds=clock() - started, cooperative_runtime_budget_seconds=max_seconds)
    return {"edges": retained, "audit": audit}


def propagate_network_candidates(network, predictions_by_id, *, confidence_threshold=.85,
        margin_threshold=.15, max_anchor_parents=3, max_candidates_per_query=128,
        max_products_per_transform=8, product_ppm=10., excluded_seed_keys_by_query=None,
        denied_catalog_keys_by_query=None, include_composed=False, max_seconds=5., clock=None):
    """One-shot chemistry from original anchors; never recursively self-confirm.

    With ``max_seconds=None``, only the explicit parent/product/candidate limits
    select work. Worker scheduling and warm caches then cannot end this loop.
    """
    if not 0 <= confidence_threshold <= 1 or not 0 <= margin_threshold <= 1 or not 0 < product_ppm <= 10:
        raise ValueError("Invalid confidence/margin or product-mass tolerance")
    for name, value in (("max_anchor_parents", max_anchor_parents), ("max_candidates_per_query", max_candidates_per_query),
            ("max_products_per_transform", max_products_per_transform)):
        _positive(value, name)
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive, or None for bounded-work mode")
    clock = time.monotonic if clock is None else clock
    started = clock()
    context = network["audit"]["context_id"]
    kind = network["audit"].get("context_kind", "production")
    anchors = {}
    for query_id, value in predictions_by_id.items():
        anchor = value if isinstance(value, AnchorPrediction) else AnchorPrediction(**value)
        if anchor.context_id != context or not anchor.model_scope.startswith(kind + "_"):
            raise ValueError("Network anchors cannot mix heldout/production training contexts")
        if anchor.confidence >= confidence_threshold and anchor.margin >= margin_threshold:
            anchors[query_id] = anchor
    candidates, parents_used = {}, {}
    audit = {"context_id": context, "original_confident_anchors": len(anchors), "maximum_hops": 1,
        "new_candidates_used_as_anchors": 0, "excluded_seed_hits": 0, "inconsistent_parent_mass": 0,
        "deadline_reached": False}
    for edge in sorted(network["edges"], key=lambda e: (-e["modified_entropy"], e["target_id"], e["parent_id"])):
        if max_seconds is not None and clock() - started >= max_seconds:
            audit["deadline_reached"] = True
            break
        if edge.get("context_id") != context or not .60 <= edge["modified_entropy"] <= 1:
            raise ValueError("Malformed network edge/context")
        target_id, parent_id = edge["target_id"], edge["parent_id"]
        if parent_id not in anchors or target_id == parent_id:
            continue
        used = parents_used.setdefault(target_id, set())
        if parent_id in used or len(used) >= max_anchor_parents:
            continue
        anchor = anchors[parent_id]
        parent_key = canonicalize_smiles_to_ik14(anchor.smiles)
        excluded = {_key(v) for v in (excluded_seed_keys_by_query or {}).get(target_id, ())}
        if not parent_key or parent_key in excluded:
            audit["excluded_seed_hits"] += 1
            continue
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(anchor.smiles)
        if molecule is None:
            continue
        mass = float(rdMolDescriptors.CalcExactMolWt(molecule))
        if abs(mass - edge["parent_neutral_mass"]) / edge["parent_neutral_mass"] * 1e6 > 15:
            audit["inconsistent_parent_mass"] += 1
            continue
        rules = resolve_transformations(edge["transform_ids"], include_composed=include_composed)
        used.add(parent_id)
        result = candidates.setdefault(target_id, {})
        denied = {_key(v) for v in (denied_catalog_keys_by_query or {}).get(target_id, ())}
        for product in enumerate_analog_candidates(anchor.smiles, edge["target_neutral_mass"],
                transforms=[rule.id for rule in rules], ppm_tolerance=product_ppm,
                max_candidates=max_candidates_per_query, max_products_per_transform=max_products_per_transform,
                max_intermediates=max_products_per_transform, max_heavy_atoms=128):
            key = canonicalize_smiles_to_ik14(product["smiles"])
            if not key or key == parent_key:
                continue
            score = float(anchor.confidence * edge["modified_entropy"] / len(product["transform_steps"]))
            item = {**product, "key": key, "tautomer_inchikey14": key,
                "candidate_source": "test_network_virtual", "origin": "test_network", "catalog_row_id": None,
                "catalog_lookup_permitted": False, "product_catalog_key_denied": key in denied,
                "test_network_score": score, "network_parent_id": parent_id,
                "virtual_route_prior": 1. / len(product["transform_steps"]),
                "reaction_step_count": len(product["transform_steps"]), "is_virtual_np": False,
                "network_parent_key": parent_key, "network_context_id": context,
                "network_parent_confidence": anchor.confidence, "network_parent_margin": anchor.margin,
                "network_modified_entropy": edge["modified_entropy"], "propagation_hops": 1}
            if key not in result or score > result[key]["test_network_score"]:
                result[key] = item
    output = {q: sorted(values.values(), key=lambda row: (-row["test_network_score"],
        abs(row["mass_error_ppm"]), row["key"]))[:max_candidates_per_query] for q, values in candidates.items()}
    audit.update(queries_with_generated_candidates=sum(bool(v) for v in output.values()),
        generated_candidates=sum(map(len, output.values())), elapsed_seconds=clock() - started,
        cooperative_runtime_budget_seconds=max_seconds)
    return {"candidates_by_query": output,
        "scores_by_query": {q: {row["key"]: row["test_network_score"] for row in rows} for q, rows in output.items()},
        "audit": audit}
