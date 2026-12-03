"""Mass-constrained exact retrieval and bounded, rule-generated analogs.

Library candidates obey fold candidate/reference restrictions. Generated
structures are predictions from allowed parents and fixed chemistry rules,
never retrieved from the held-out truth or a Class 3 structure database.
"""
from __future__ import annotations

from copy import deepcopy
import math

from src.chemistry.mass_triangulation import triangulate_mass

DEFAULT_CONFIG = {
    "variant": "entropy_multi_analog",
    "weights": {"entropy": .6, "neutral_loss_entropy": .25, "sqrt_cosine": .15,
                "instrument_match": .05, "adduct_match": .05, "energy_match": .03,
                "max_aggregation_weight": .35, "top3_aggregation_weight": .15},
    "mass_ppm": 15., "analog_ppm": 12., "max_mass_hypotheses": 3,
    "max_analog_parents": 6, "max_products_per_transform": 16,
    "max_analog_candidates": 64, "max_query_spectra_analog": 2,
    "analog_weight": .7, "analog_parent_min_score": .15, "top_k": 25,
}
OBSERVED_COLUMNS = (
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
    "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
    "precursor_mz", "collision_energy_ev", "collision_energy_orig",
    "collision_energy_orig_units",
)


def configuration(config=None):
    result = deepcopy(DEFAULT_CONFIG)
    if config:
        result.update({k: v for k, v in config.items() if k != "weights"})
        result["weights"].update(config.get("weights", {}))
    return result


def observed_spectra(spectra):
    if hasattr(spectra, "to_dicts"):
        spectra = spectra.to_dicts()
    elif hasattr(spectra, "to_dict") and hasattr(spectra, "columns"):
        spectra = spectra.to_dict(orient="records")
    return [{k: row[k] for k in OBSERVED_COLUMNS if k in row} for row in spectra]


def _quality(row):
    try:
        value = float(row.get("base_peak_intensity") or 0)
        return value if math.isfinite(value) and value > 0 else 0
    except (ValueError, TypeError):
        return 0


def candidate_score(candidate, weights=None, variant="entropy_multi"):
    c = candidate.get("components", {})
    if variant == "cosine_single":
        return float(c.get("sqrt_cosine", 0))
    if variant == "entropy_single":
        return float(c.get("entropy", 0))
    w = weights or DEFAULT_CONFIG["weights"]
    def score(row):
        spectral = sum(float(w.get(k, 0)) * float(row.get(k, 0)) for k in
                       ("entropy", "neutral_loss_entropy", "sqrt_cosine"))
        boosts = sum(float(w.get(k, 0)) * float(row.get(k, 0)) for k in
                     ("instrument_match", "adduct_match", "energy_match"))
        return spectral * (1 + boosts)
    rows = candidate.get("query_components", [])
    if not rows:
        return score(c)
    values = [score(row) for row in rows]
    quality = candidate.get("query_quality_weights", [1/len(rows)]*len(rows))
    mean = sum(value*weight for value, weight in zip(values, quality))
    best_weight = float(w.get("max_aggregation_weight", .35))
    top_weight = float(w.get("top3_aggregation_weight", .15))
    top = sorted(values, reverse=True)[:3]
    return (1-best_weight-top_weight)*mean + best_weight*max(values) + top_weight*sum(top)/len(top)


def collect_molecule_features(spectra, library, allowed_reference_ids, *,
                              candidate_keys=None, config=None, enable_analog=True):
    """Compute spectral evidence once; label-free components can be reranked."""
    config = configuration(config)
    observed = observed_spectra(spectra)
    if not observed:
        raise ValueError("A query molecule must have at least one observed spectrum")
    ordered = sorted(observed, key=_quality, reverse=True)
    mass = triangulate_mass(observed, ppm_tolerance=config["mass_ppm"])
    hypotheses = mass["mass_hypotheses"][:config["max_mass_hypotheses"]]
    single_mass = triangulate_mass(ordered[:1], ppm_tolerance=config["mass_ppm"])
    single = library.search(ordered[:1], allowed_reference_ids, candidate_keys=candidate_keys,
        params=config, mass_hypotheses=single_mass["mass_hypotheses"][:config["max_mass_hypotheses"]], top_k=None)
    multi = library.search(observed, allowed_reference_ids, candidate_keys=candidate_keys,
        params=config, mass_hypotheses=hypotheses, top_k=None)
    generated = []
    parents = []
    if enable_analog and config["max_analog_parents"] > 0:
        from src.analog.analog_propagation import transformation_specs, enumerate_analog_candidates
        specs = transformation_specs()
        by_id = {s.id: s for s in specs}
        analog_queries = ordered[:config["max_query_spectra_analog"]]
        parents = library.search_analog_parents(analog_queries, allowed_reference_ids, specs,
            mass_hypotheses=hypotheses, params=config, top_k=config["max_analog_parents"],
            candidate_keys=candidate_keys)
        for parent in parents:
            component = parent.get("components", {})
            parent_score = float(component.get("modified_entropy", component.get("shifted_cosine", parent.get("score", 0))))
            if parent_score < config["analog_parent_min_score"]:
                continue
            transform_id = parent.get("transform_id", parent.get("transformation_id"))
            selected = [by_id[transform_id]] if transform_id in by_id else specs
            parent_smiles = parent.get("normalized_smiles", parent.get("smiles"))
            for hypothesis in hypotheses:
                products = enumerate_analog_candidates(parent_smiles, hypothesis["neutral_mass"],
                    transforms=selected, ppm_tolerance=config["analog_ppm"],
                    max_products_per_transform=config["max_products_per_transform"],
                    max_candidates=config["max_analog_candidates"], query_spectra=observed)
                for product in products:
                    item = dict(product)
                    item["parent_score"] = parent_score
                    item["known_structure_prior"] = float(item.get("tautomer_inchikey14", item.get("key")) in candidate_keys) if candidate_keys is not None else 0.
                    item["candidate_origin"] = "generated_from_allowed_reference_parent"
                    generated.append(item)
    fallback = []
    if (not multi or not single) and hasattr(library, "nearest_mass_candidates"):
        fallback = library.nearest_mass_candidates(observed, allowed_reference_ids,
            mass_hypotheses=hypotheses, candidate_keys=candidate_keys, top_k=1)
    return {"single": single, "multi": multi, "generated": generated,
            "fallback": fallback, "mass": mass, "analog_parents_considered": len(parents)}


def _smiles(candidate):
    return candidate.get("normalized_smiles", candidate.get("smiles", candidate.get("canonical_smiles")))


def _key(candidate):
    return candidate.get("tautomer_inchikey14", candidate.get("key", candidate.get("inchikey14")))


def rank_feature_candidates(features, *, config=None, variant=None):
    config = configuration(config)
    variant = variant or config["variant"]
    exact = features["single"] if variant in {"cosine_single", "entropy_single"} else features["multi"]
    scored = [(candidate_score(c, config["weights"], variant), c) for c in exact]
    if variant == "entropy_multi_analog":
        for c in features["generated"]:
            # Priors are bounded chemistry evidence; no query label is used.
            loss = float(c.get("neutral_loss_evidence", 0))
            prior = float(c.get("np_heuristic_score", 0))
            known = float(c.get("known_structure_prior", 0))
            score = config["analog_weight"] * float(c["parent_score"]) + .03 * loss + .01 * max(-1, min(1, prior)) + .01*known
            scored.append((score, c))
    scored.sort(key=lambda item: (-item[0], str(_key(item[1]) or _smiles(item[1]))))
    result, seen = [], set()
    for score, candidate in scored:
        smiles, key = _smiles(candidate), _key(candidate)
        if not smiles:
            continue
        if not key:
            from src.chemistry.mol_utils import smiles_to_tautomer_inchikey14
            key = smiles_to_tautomer_inchikey14(smiles)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append({**candidate, "smiles": smiles, "tautomer_inchikey14": key, "fused_score": score})
        if len(result) == config["top_k"]:
            break
    if not result:
        for candidate in features.get("fallback", []):
            if _smiles(candidate):
                result = [{**candidate, "smiles": _smiles(candidate), "fused_score": 0,
                           "candidate_origin": "nearest_mass_fallback_outside_window"}]
                break
    if not result:
        result = [{"smiles": "CCO", "tautomer_inchikey14": "LFQSCWFLJHTTHZ", "fused_score": 0,
                   "candidate_origin": "constant_last_resort_fallback"}]
    return result


def predict_molecule(spectra, library, allowed_reference_ids, *, candidate_keys=None,
                     config=None, enable_analog=True):
    features = collect_molecule_features(spectra, library, allowed_reference_ids,
        candidate_keys=candidate_keys, config=config, enable_analog=enable_analog)
    return [c["smiles"] for c in rank_feature_candidates(features, config=config)]
