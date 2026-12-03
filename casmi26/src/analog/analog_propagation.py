"""Bounded, mass-checked reaction proposals from allowed reference structures.

This module never reads a query's structure, a CV candidate pool, or an external
molecular database. Reference priors, when supplied, must come only from the
caller's allowed training/reference partition. The NP score below is an explicit
untrained chemical heuristic, not a trained NP-likeness model.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Iterable, Sequence

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdChemReactions, rdMolDescriptors

from src.chemistry.adducts import parse_adduct
from src.chemistry.mol_utils import normalize_smiles
from .transformations import TransformationSpec, transformation_specs


@lru_cache(maxsize=256)
def _reaction(smarts: str):
    with rdBase.BlockLogs():
        reaction = rdChemReactions.ReactionFromSmarts(smarts)
        if reaction is None:
            raise ValueError("Invalid reaction SMARTS")
        reaction.Initialize()
    return reaction


def _resolve_transforms(transforms):
    specs = transformation_specs()
    by_id = {spec.id: spec for spec in specs}
    if transforms is None:
        return specs
    result = []
    for value in transforms:
        if isinstance(value, TransformationSpec):
            result.append(value)
        elif isinstance(value, str) and value in by_id:
            result.append(by_id[value])
        else:
            raise ValueError(f"Unknown transformation: {value!r}")
    return result


def _bounded_positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _target_mass(value):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_neutral_mass must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("target_neutral_mass must be finite and positive")
    return value


def analog_parent_mass_windows(target_neutral_mass, *, ppm_tolerance=15., transforms=None):
    """Mass windows to bisect in an allowed reference's sorted neutral masses."""
    target = _target_mass(target_neutral_mass)
    if not math.isfinite(ppm_tolerance) or not 0 < ppm_tolerance <= 100:
        raise ValueError("ppm_tolerance must lie in (0, 100]")
    windows = []
    for spec in _resolve_transforms(transforms):
        parent = target - spec.delta_mass
        if parent > 0:
            error = parent * ppm_tolerance * 1e-6
            windows.append({"transform_id": spec.id, "delta_mass": spec.delta_mass,
                            "parent_mass": parent, "lower_mass": parent - error,
                            "upper_mass": parent + error})
    return sorted(windows, key=lambda row: (row["parent_mass"], row["transform_id"]))


def _apply_single(mol, spec, limit, max_heavy_atoms):
    """Yield sanitized, connected products; never expand an unbounded reaction."""
    seen = set()
    parent_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
    for smarts in spec.reaction_smarts:
        with rdBase.BlockLogs():
            products = _reaction(smarts).RunReactants((mol,), maxProducts=limit)
        for product_tuple in products:
            if len(product_tuple) != 1:
                continue
            product = product_tuple[0]
            try:
                with rdBase.BlockLogs():
                    Chem.SanitizeMol(product)
                    if (Chem.GetFormalCharge(product) != 0
                            or len(Chem.GetMolFrags(product)) != 1
                            or not 0 < product.GetNumHeavyAtoms() <= max_heavy_atoms):
                        continue
                    if abs(rdMolDescriptors.CalcExactMolWt(product) - parent_mass - spec.delta_mass) > 1e-5:
                        continue
                    smiles = Chem.MolToSmiles(product, isomericSmiles=False)
                if smiles not in seen:
                    seen.add(smiles)
                    yield product, smiles
                    if len(seen) >= limit:
                        return
            except (ValueError, RuntimeError):
                continue


def _apply_transform(mol, spec, by_id, limit, max_intermediates, max_heavy_atoms):
    if not spec.steps:
        yield from _apply_single(mol, spec, limit, max_heavy_atoms)
        return
    current = [(mol, Chem.MolToSmiles(mol, isomericSmiles=False))]
    for step_id in spec.steps:
        next_products = {}
        for intermediate, _ in current:
            for product, smiles in _apply_single(intermediate, by_id[step_id],
                                                  max_intermediates, max_heavy_atoms):
                next_products.setdefault(smiles, product)
                if len(next_products) >= max_intermediates:
                    break
            if len(next_products) >= max_intermediates:
                break
        current = [(product, smiles) for smiles, product in sorted(next_products.items())]
        if not current:
            return
    yield from current[:limit]


def natural_product_heuristic_score(smiles: str) -> float:
    """Untrained [0, 1] structure-only heuristic; no fitted model or dataset.

    Saturated carbon, ring complexity and moderate oxygen content receive weak
    positive weights. This is only a tie-breaking descriptor, not evidence that
    a compound occurs in nature, is safe, or is biologically active.
    """
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumHeavyAtoms():
        return 0.
    heavy = mol.GetNumHeavyAtoms()
    carbons = sum(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms())
    oxygens = sum(atom.GetAtomicNum() == 8 for atom in mol.GetAtoms())
    unusual = sum(atom.GetAtomicNum() not in {6, 7, 8, 16} for atom in mol.GetAtoms())
    score = (0.2 + 0.3 * rdMolDescriptors.CalcFractionCSP3(mol)
             + 0.25 * min(rdMolDescriptors.CalcNumRings(mol) / 4., 1.)
             + 0.25 * min(oxygens / max(carbons, 1) / .5, 1.)
             - .3 * unusual / heavy)
    return float(np.clip(score, 0., 1.))


def _neutral_loss_support(spec, observed_neutral_losses, tolerance_da):
    if not spec.diagnostic_losses or not len(observed_neutral_losses):
        return 0.
    observed = np.asarray(observed_neutral_losses, dtype=float)
    observed = observed[np.isfinite(observed) & (observed > 0)]
    return float(any(np.any(abs(observed - expected) <= tolerance_da)
                     for expected in spec.diagnostic_losses))


def _query_neutral_losses(query_spectra):
    """Observed precursor-minus-fragment differences for singly charged scans.

    Multicharged scans are omitted because a fragment's charge is not known
    from the precursor annotation alone. No molecular labels are consulted.
    """
    losses = []
    for spectrum in query_spectra or ():
        try:
            if abs(parse_adduct(spectrum["adduct"]).charge) != 1:
                continue
            precursor = float(spectrum["precursor_mz"])
            peaks = np.asarray(spectrum["ms2_mzs"], dtype=float)
            if math.isfinite(precursor) and peaks.ndim == 1:
                values = precursor - peaks[np.isfinite(peaks) & (peaks > 0)]
                losses.extend(values[values > 0].tolist())
        except (KeyError, TypeError, ValueError):
            continue
    return losses


def enumerate_analog_candidates(
    parent_smiles: str,
    target_neutral_mass: float,
    *, transforms=None, ppm_tolerance: float = 12.,
    max_products_per_transform: int = 32, max_intermediates: int = 32,
    max_candidates: int = 128, max_heavy_atoms: int = 256,
    parent_score: float = 0., observed_neutral_losses: Sequence[float] = (),
    query_spectra: Sequence[dict] | None = None,
    neutral_loss_tolerance_da: float = .02,
    natural_product_reference_keys: Iterable[str] = (),
) -> list[dict]:
    """Propose regioisomers and enforce actual neutral mass within <=12 ppm.

    A delta-mass match alone is insufficient: every product is sanitized,
    checked against its declared atom-balanced delta, then normalized with the
    project's official identity. Bounds apply to reaction products, intermediate
    structures, final candidates, and molecule size. No query labels are inputs.
    """
    target = _target_mass(target_neutral_mass)
    if not math.isfinite(ppm_tolerance) or not 0 < ppm_tolerance <= 12:
        raise ValueError("ppm_tolerance must lie in (0, 12]")
    if not math.isfinite(parent_score):
        raise ValueError("parent_score must be finite")
    if not math.isfinite(neutral_loss_tolerance_da) or neutral_loss_tolerance_da <= 0:
        raise ValueError("neutral_loss_tolerance_da must be finite and positive")
    for name, value in (("max_products_per_transform", max_products_per_transform),
                        ("max_intermediates", max_intermediates),
                        ("max_candidates", max_candidates), ("max_heavy_atoms", max_heavy_atoms)):
        _bounded_positive_integer(value, name)
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(parent_smiles) if isinstance(parent_smiles, str) else None
    if (mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1
            or mol.GetNumHeavyAtoms() > max_heavy_atoms):
        return []
    parent_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
    references = set(natural_product_reference_keys)
    by_id = {spec.id: spec for spec in transformation_specs()}
    selected = _resolve_transforms(transforms)
    observed_losses = list(observed_neutral_losses) + _query_neutral_losses(query_spectra)
    candidates = {}
    for spec in selected:
        # Select mass-compatible transforms before any expensive chemistry.
        if abs(parent_mass + spec.delta_mass - target) / target * 1e6 > ppm_tolerance:
            continue
        for product, smiles in _apply_transform(mol, spec, by_id, max_products_per_transform,
                                                max_intermediates, max_heavy_atoms):
            exact_mass = float(rdMolDescriptors.CalcExactMolWt(product))
            if abs((exact_mass - parent_mass) - spec.delta_mass) > 1e-5:
                continue
            ppm_error = (exact_mass - target) / target * 1e6
            if abs(ppm_error) > ppm_tolerance:
                continue
            record = normalize_smiles(smiles)
            if (record.normalization_status != "ok" or record.exact_neutral_mass is None
                    or record.tautomer_inchikey14 is None):
                continue
            # Check again against the reported normalized record's actual mass.
            ppm_error = (record.exact_neutral_mass - target) / target * 1e6
            if abs(ppm_error) > ppm_tolerance:
                continue
            canonical = record.canonical_smiles or smiles
            np_heuristic = natural_product_heuristic_score(canonical)
            loss_support = _neutral_loss_support(spec, observed_losses, neutral_loss_tolerance_da)
            reference_prior = float(record.tautomer_inchikey14 in references)
            score = (parent_score + .05 * loss_support + .02 * np_heuristic
                     + .02 * reference_prior - .01 * max(len(spec.steps), 1)
                     - .005 * abs(ppm_error) / ppm_tolerance)
            candidate = {
                "smiles": canonical, "key": record.tautomer_inchikey14,
                "tautomer_inchikey14": record.tautomer_inchikey14,
                "exact_mass": record.exact_neutral_mass,
                "exact_neutral_mass": record.exact_neutral_mass,
                "transform_id": spec.id, "transform": spec.name,
                "transform_steps": list(spec.steps or (spec.id,)),
                "delta_mass": spec.delta_mass, "parent_smiles": parent_smiles,
                "delta": spec.delta_mass,
                "mass_error_ppm": float(ppm_error), "parent_score": float(parent_score),
                "neutral_loss_support": loss_support, "reference_np_prior": reference_prior,
                "neutral_loss_evidence": loss_support, "prior": reference_prior,
                "np_heuristic_score": np_heuristic,
                "np_score_method": "untrained_structure_only_heuristic_v1",
                "score": float(score),
            }
            key = record.tautomer_inchikey14
            old = candidates.get(key)
            if old is None or (-score, spec.id) < (-old["score"], old["transform_id"]):
                candidates[key] = candidate
    return sorted(candidates.values(), key=lambda row: (-row["score"], abs(row["mass_error_ppm"]),
                                                       row["key"], row["transform_id"]))[:max_candidates]


def propagate_analog_candidates(parents: Sequence[dict], target_neutral_mass: float,
                                *, max_parents: int = 16, max_candidates: int = 128, **options):
    """Bounded multi-parent wrapper; parents must be allowed reference hits."""
    _bounded_positive_integer(max_parents, "max_parents")
    _bounded_positive_integer(max_candidates, "max_candidates")
    unique = {}
    ordered = sorted(parents, key=lambda row: (-float(row.get("score", 0.)), str(row.get("smiles", ""))))
    used_parents = set()
    for parent in ordered:
        smiles = parent.get("smiles", parent.get("normalized_smiles"))
        if not isinstance(smiles, str) or smiles in used_parents:
            continue
        used_parents.add(smiles)
        if len(used_parents) > max_parents:
            break
        for candidate in enumerate_analog_candidates(smiles, target_neutral_mass,
                                                     parent_score=float(parent.get("score", 0.)),
                                                     max_candidates=max_candidates, **options):
            key = candidate["key"]
            if key not in unique or candidate["score"] > unique[key]["score"]:
                unique[key] = candidate
    return sorted(unique.values(), key=lambda row: (-row["score"], abs(row["mass_error_ppm"]), row["key"]))[:max_candidates]


def shifted_cosine_similarity(query_mzs, query_intensities, parent_mzs, parent_intensities,
                              precursor_delta: float, *, fragment_tolerance_da: float = .02) -> float:
    """Sqrt-intensity cosine with direct and shifted one-to-one peak matches.

    ``precursor_delta`` is query minus parent in *fragment m/z units*. A caller
    comparing multiply charged precursors must supply the appropriate shift;
    the neutral molecular mass difference must not silently be used as m/z.
    Direct and shifted edges compete for the same peaks using a deterministic
    largest-product greedy assignment, so a peak cannot contribute twice.
    """
    if (not math.isfinite(precursor_delta) or not math.isfinite(fragment_tolerance_da)
            or fragment_tolerance_da <= 0):
        raise ValueError("Shift must be finite and fragment tolerance positive and finite")
    arrays = []
    for mzs, intensities in ((query_mzs, query_intensities), (parent_mzs, parent_intensities)):
        mzs, intensities = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)
        if mzs.ndim != 1 or intensities.ndim != 1 or len(mzs) != len(intensities):
            raise ValueError("Peak arrays must be aligned and one dimensional")
        keep = np.isfinite(mzs) & np.isfinite(intensities) & (mzs > 0) & (intensities > 0)
        order = np.argsort(mzs[keep], kind="stable")
        arrays.append((mzs[keep][order], np.sqrt(intensities[keep][order])))
    (qm, qi), (pm, pi) = arrays
    norm = float(np.linalg.norm(qi) * np.linalg.norm(pi))
    if not norm:
        return 0.
    edges = {}
    for qindex, mz in enumerate(qm):
        for shift in (0., precursor_delta):
            center = mz - shift
            lo = np.searchsorted(pm, center - fragment_tolerance_da)
            hi = np.searchsorted(pm, center + fragment_tolerance_da, side="right")
            for pindex in range(lo, hi):
                error = abs(pm[pindex] - center)
                key = (qindex, pindex)
                edges[key] = min(edges.get(key, float("inf")), float(error))
    ranked = sorted(((-qi[q] * pi[p], error, q, p) for (q, p), error in edges.items()))
    used_q, used_p, dot = set(), set(), 0.
    for negative_weight, _, qindex, pindex in ranked:
        if qindex not in used_q and pindex not in used_p:
            used_q.add(qindex); used_p.add(pindex)
            dot -= negative_weight
    return float(np.clip(dot / norm, 0., 1.))
