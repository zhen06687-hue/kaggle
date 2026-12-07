"""Executable outer-fold Stage4 features, NP counterfactuals and ranking.

Truth is confined to masks, ranker supervision and scoring. Candidate generation
receives only observed spectra and explicit exclusion sets. The base NN/CF are
held out by molecule fold; ordinary five-outer-model meta fitting is explicitly
exploratory level-2 crossfit, not strict nested validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import time

import numpy as np

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.evaluation.stage4_np_views import NaturalProductQuery, NaturalProductMask, build_np_masks, summarize_np_views
from src.pipeline.stage2 import observed_spectra
from src.pipeline.stage4_features import (build_query_features, collect_continuous_stage2_evidence,
    dataset_feature_contract, source_membership_policy)
from src.reranker.lgbm_ranker import training_query, fit_fold_ranker, fit_production_ranker, CROSSFIT_CAVEAT

EXPANDED = "EXPANDED"
FULL_POOL_ABLATIONS = ("fingerprint_only_full_pool", "cosine_only_full_pool",
    "fingerprint_only_catalog_mass_pool", "cosine_only_catalog_mass_pool")
ABLATIONS = ("stage2_continuous", "cosine_only", "fingerprint_only", "fp_logodds_only",
             "formula_only", "metfrag_only", "fixed_untrained_prior", *FULL_POOL_ABLATIONS, "lgbm_exploratory")
SCORING_CONTEXT_LABELS = frozenset({"np_view", "NP_view", "view", "is_np", "is_natural_product",
    "is_natural_product_example", "natural_product", "novelty_class", "class_label", "query_class"})
TRAIN_MEMBERSHIP_POLICY = "official_key_in_audited_nn_training_or_current_view_permitted_reference_v1"
PUBLIC_MEMBERSHIP_FORMAT = "casmi26-stage4-public-training-membership-v2"
MASS_OVERLAY_POLICY = "serialized_structure_properties_overlay_v1"
SOURCE11_COMPATIBILITY_FORMAT = "casmi26-stage4-source11-mass-overlay-cache-compatibility-v1"
SOURCE11_IMPLEMENTATIONS_SHA256 = "a102cac4f93c01f47521c1048503e7aa8841144b061dd108a4c801475d26186b"
# These are the actual, immutable Source11 files which produced the retained
# contexts. Compatibility is deliberately limited to this one mass-only repair.
SOURCE11_REPAIR_PINS = {
    "pipeline/stage4_evaluation.py":"473748963f57949447640e43ff8612ae7026c70dd9d0706c1ea34e03b2c831af",
    "pipeline/stage4_parallel.py":"dbb709622ce929f914b472aca7039fcb97de8675ce7c389340921a3e7e5ec886",
    "retrieval/stage4_catalog.py":"bcdf526055a66b6b7c824c0aad875b7e6c1ff0f33320e1e5d422ff2e67d8ed5f"}
SOURCE11_CF_DEPENDENCY_PINS = {
    "inference/stage3_ensemble.py":"b9696677743676dcd47b814fa32040e948257225dfbe01f278108e3595ef7580",
    "models/formula_enum_accel.py":"423b120449942a130a7ef29e3f0ffcacb918e6bff0c69466c662b2733d90ef9f",
    "models/formula_features.py":"a1871e7665dc0e9e91638d55df7da92f50e564d1c68ccddda193fdb20a86aa73",
    "models/formula_net.py":"6e34aafc6a67da6ec068355b0ae4f882aac44ab10ec818ea29299dfe9a812c84",
    "pipeline/stage3.py":"f7d2f0b54eef0d385e79690932ae3c45a6386454f7bc6e66d7319e30b93ea313",
    "pipeline/stage3_evaluation.py":"2a201e0f501d57e46041a04a5ce956e9c769ef734e52bbe2c22d2c9e562fb45f"}


def inference_implementation_binding():
    root = Path(__file__).resolve().parents[1]
    names = ("pipeline/stage4_evaluation.py", "pipeline/stage4_features.py", "pipeline/stage2.py",
        "pipeline/stage3_formula.py", "pipeline/stage3_batched_formula.py", "inference/stage4_runtime.py",
        "retrieval/stage4_catalog.py", "retrieval/spectral_library.py", "reranker/metfrag_shield.py",
        "denovo/virtual_np_expansion.py", "denovo/test_network_overlay.py", "analog/transformations.py",
        "analog/analog_propagation.py", "chemistry/adducts.py", "chemistry/mass_triangulation.py",
        "chemistry/official_identity.py", "chemistry/mol_utils.py", "data/spectra.py",
        "pipeline/stage4_parallel.py", "inference/stage4_mechanical_cache.py",
        "models/jestr_mist_retriever.py")
    return {name: sha256(root / name) for name in names}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    temporary.chmod(0o600); temporary.replace(path)


def _mass_overlay_spec(specification):
    """Accept the CV flat layout and the deployment catalogue submapping."""
    nested = specification.get("candidate_catalog", {})
    if not isinstance(nested, dict):
        raise ValueError("Candidate catalogue configuration must be a mapping")
    result = {}
    for name in ("mass_overlay", "mass_overlay_sha256"):
        values = [row[name] for row in (specification, nested) if row.get(name) is not None]
        if len(values) == 2 and values[0] != values[1]:
            raise ValueError("Conflicting catalogue mass overlay configuration")
        result[name] = values[0] if values else None
    if (result["mass_overlay"] is None) != (result["mass_overlay_sha256"] is None):
        raise ValueError("Catalogue mass overlay needs both its file and SHA-256")
    return result


def _validate_source11_binding(sources, current):
    repair_sources = set(SOURCE11_REPAIR_PINS) | {"inference/stage4_runtime.py",
        "inference/stage4_mechanical_cache.py", "denovo/virtual_np_expansion.py"}
    if (not isinstance(sources, dict) or _digest(sources) != SOURCE11_IMPLEMENTATIONS_SHA256
            or set(sources) != set(current)
            or any(sources.get(name) != digest for name,digest in SOURCE11_REPAIR_PINS.items())
            or any(sources[name] != current[name] for name in current if name not in repair_sources)):
        raise ValueError("Cache compatibility is restricted to the exact Source11 catalogue properties repair")
    root = Path(__file__).resolve().parents[1]
    if any(sha256(root/name) != digest for name,digest in SOURCE11_CF_DEPENDENCY_PINS.items()):
        raise ValueError("A Source11 FormulaNet inference or generation dependency changed")
    return sources


def _load_cache_compatibility(execution_options, *, base_directory):
    path = execution_options.get("cache_compatibility_manifest")
    expected = execution_options.get("cache_compatibility_manifest_sha256")
    if path is None and expected is None:
        return None
    if path is None or re.fullmatch(r"[0-9a-f]{64}", str(expected)) is None:
        raise ValueError("Cache compatibility needs a pinned manifest")
    path = Path(path)
    path = path if path.is_absolute() else Path(base_directory) / path
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError("Cache compatibility manifest bytes changed")
    value = json.loads(path.read_text())
    if value.get("format") != SOURCE11_COMPATIBILITY_FORMAT:
        raise ValueError("Unsupported cache compatibility protocol")
    _validate_source11_binding(value.get("source_binding"), inference_implementation_binding())
    for field in ("catalog_manifest_sha256", "embedding_manifest_sha256", "mass_overlay_sha256"):
        if re.fullmatch(r"[0-9a-f]{64}", str(value.get(field))) is None:
            raise ValueError("Cache compatibility lacks exact asset provenance")
    contexts = value.get("contexts", {})
    if not isinstance(contexts, dict) or any(
            re.fullmatch(r"fold_[0-4]/(?:EXPANDED|NP_CLASS_[123])/context\.json", str(name)) is None
            or re.fullmatch(r"[0-9a-f]{64}", str(digest)) is None for name,digest in contexts.items()):
        raise ValueError("Cache compatibility context inventory is invalid")
    if contexts and not isinstance(value.get("context_root"), str):
        raise ValueError("Cache compatibility context inventory lacks its root")
    if contexts:
        if not isinstance(value.get("source_root"),str):
            raise ValueError("Cache compatibility contexts require their actual original source root")
        source_root = Path(value["source_root"])
        source_root = (source_root if source_root.is_absolute() else path.parent/source_root).resolve()
        if any(not (source_root/"src"/name).is_file() or sha256(source_root/"src"/name) != digest
                for name,digest in value["source_binding"].items()):
            raise ValueError("Original Source11 source bytes differ from the exact producer")
        value["source_root"] = str(source_root)
    if value.get("context_root"):
        root = Path(value["context_root"])
        value["context_root"] = str((root if root.is_absolute() else path.parent / root).resolve())
    return {**value,"manifest_sha256":expected}


def _without_mass_overlay_binding(binding):
    """Reconstruct the prior scientific input, never remove model/mask inputs."""
    result = json.loads(json.dumps(binding))
    feature = result.get("feature_specification") if isinstance(result,dict) else None
    if isinstance(feature,dict):
        feature.pop("mass_overlay",None); feature.pop("mass_overlay_sha256",None)
        if isinstance(feature.get("candidate_catalog"),dict):
            feature["candidate_catalog"].pop("mass_overlay",None)
            feature["candidate_catalog"].pop("mass_overlay_sha256",None)
            if not feature["candidate_catalog"]:
                feature.pop("candidate_catalog")
    return result


def _mass_observation_projection(groups):
    from src.chemistry.mass_triangulation import OBSERVED_FIELDS
    def plain(value):
        if isinstance(value,np.generic):
            value = value.item()
        return str(value) if isinstance(value,float) and not math.isfinite(value) else value
    return {query:[{key:plain(row[key]) for key in OBSERVED_FIELDS if key in row}
        for row in observed_spectra(rows)] for query,rows in groups.items()}


def _recompute_overlay_impact(inputs):
    """Pure CPU closure: only observed precursor evidence and pinned mechanics."""
    from src.chemistry.mass_triangulation import triangulate_mass, OBSERVED_FIELDS
    from src.denovo.virtual_np_expansion import NP_SOURCES
    if inputs.get("format") != "casmi26-stage4-properties-overlay-impact-inputs-v1":
        raise ValueError("Unsupported properties-overlay impact closure")
    if any(not isinstance(rows,list) or any(not isinstance(row,dict) or set(row)-set(OBSERVED_FIELDS)
            for row in rows) for rows in inputs["observed_mass_rows"].values()):
        raise ValueError("Impact closure accepts only the minimal observed precursor projection")
    rows = inputs["overlay"]["rows"]
    ids = [row["catalog_row_id"] for row in rows]
    if ids != sorted(set(ids)):
        raise ValueError("Impact closure must cover distinct ordered correction rows")
    old = np.asarray([row["old_mass"] for row in rows],dtype=np.float64)
    new = np.asarray([row["new_mass"] for row in rows],dtype=np.float64)
    if not np.isfinite(old).all() or not np.isfinite(new).all() or np.any(old <= 0) or np.any(new <= 0):
        raise ValueError("Impact closure has invalid corrected masses")
    mask = inputs["mask"]
    permitted = np.asarray([row["key"] not in mask["denied_catalog_keys"] for row in rows],dtype=bool)
    mapping = inputs["source_flags"]
    np_mask = 0
    for name in NP_SOURCES:
        value = mapping.get(name,0)
        if type(value) is not int or value < 0 or value and value & (value-1):
            raise ValueError("Impact closure NP source mapping is invalid")
        np_mask |= value
    flags = [row["source_flags"] for row in rows]
    if any(type(value) is not int or not 0 <= value < 2**32 for value in flags):
        raise ValueError("Impact closure catalogue source flags are invalid")
    seeds = np.asarray([bool(flag & np_mask) and row["key"] not in mask["denied_seed_keys"]
        and inputs["virtual_enabled"] for flag,row in zip(flags,rows)],dtype=bool)
    settings = inputs["mass_config"]
    hypotheses = {query:triangulate_mass(observed,ppm_tolerance=settings["ppm"])["mass_hypotheses"][
        :settings["max_mass_hypotheses"]] for query,observed in inputs["observed_mass_rows"].items()}
    catalogue_affected,seed_affected = False,False
    seed_ppm = inputs["virtual_parent_ppm"]
    for query_hypotheses in hypotheses.values():
        for h in query_hypotheses:
            target = float(h["neutral_mass"])
            delta = target * 15. * 1.e-6
            lo,hi = target-delta,target+delta
            catalogue_affected |= bool(np.any(permitted & (
                ((lo <= old) & (old <= hi)) | ((lo <= new) & (new <= hi)))))
            for spec in inputs["virtual_specs"]:
                center = target-float(spec["delta_mass"])
                if center <= 0:
                    continue
                delta = center * seed_ppm * 1.e-6
                lo,hi = center-delta,center+delta
                seed_affected |= bool(np.any(seeds & (
                    ((lo <= old) & (old <= hi)) | ((lo <= new) & (new <= hi)))))
    return {"format":"casmi26-stage4-properties-overlay-context-impact-v1",
        "mass_overlay_sha256":inputs["overlay"]["sha256"],"query_count":len(hypotheses),
        "observations_sha256":_digest(inputs["full_observation_digests"]),
        "mass_observations_sha256":_digest(inputs["observed_mass_rows"]),
        "mass_hypotheses_sha256":_digest(hypotheses),"catalogue_windows_ppm":15.,
        "virtual_parent_windows_ppm":seed_ppm,"eligible_corrected_seed_rows":int(seeds.sum()),
        "seed_rule_binding_sha256":_digest({"virtual_enabled":inputs["virtual_enabled"],
            "source_flags":mapping,"corrected_row_source_flags":list(zip(ids,flags)),
            "mask":mask,"virtual_specs":inputs["virtual_specs"]}),
        "catalogue_windows_affected":catalogue_affected,"virtual_seed_windows_affected":seed_affected,
        "complete_context_unaffected":not (catalogue_affected or seed_affected),
        "checks_cover_complete_pools_and_all_virtual_parent_rules":True}


def validate_context_adoption_closure(proof, current_binding, expected_overlay_report,
        actual_observations=None, actual_mask=None):
    """Validate the small private closure without loading models or CUDA.

    A remote archiver supplies actual observations and source flags. A receiving
    controller can then repeat the complete window calculation from this same
    SHA-bound closure, without transferring spectra or a structural library.
    """
    if (proof.get("format") != "casmi26-stage4-origin-preserving-context-adoption-v1"
            or proof.get("original_bytes_modified") is not False or proof.get("new_inference_claimed") is not False):
        raise ValueError("Context adoption closure lacks its original-producer contract")
    body,inputs = proof["current_context_input"],proof["overlay_impact_inputs"]
    _validate_source11_binding(proof.get("original_source_binding"),body["implementations"])
    previous = json.loads(json.dumps(body))
    previous["input_binding"] = _without_mass_overlay_binding(previous["input_binding"])
    previous["implementations"] = proof["original_source_binding"]
    for key in ("catalogue_mass_overlay_sha256","catalogue_mass_overlay_policy"):
        previous["feature_algorithm_config"].pop(key,None)
    if _digest(previous) != proof.get("original_context_binding"):
        raise ValueError("Context adoption closure changed the original scientific input binding")
    if (proof.get("current_context_binding") != current_binding or _digest(body) != current_binding
            or proof.get("current_source_binding") != body.get("implementations")
            or inputs.get("full_observation_digests") != body.get("observations")
            or set(inputs.get("observed_mass_rows",{})) != set(body.get("queries",[]))
            or inputs.get("mask") != body.get("mask")):
        raise ValueError("Context adoption closure differs from its actual input binding")
    expected = expected_overlay_report
    if (inputs["overlay"]["sha256"] != expected.get("sha256")
            or inputs["overlay"]["base_catalog_manifest_sha256"] != expected.get("base_catalog_manifest_sha256")
            or inputs["source_flags"] != expected.get("source_flags")):
        raise ValueError("Context impact closure belongs to another catalogue properties overlay")
    if (expected.get("source_flags_asset_sha256") is not None
            and expected["source_flags_asset_sha256"] != inputs.get("source_flags_asset_sha256")):
        raise ValueError("Context impact seed eligibility uses another catalogue source array")
    fields = ("catalog_row_id","key","old_mass","new_mass")
    if ([{key:row[key] for key in fields} for row in inputs["overlay"]["rows"]]
            != [{key:row[key] for key in fields} for row in expected["rows"]]):
        raise ValueError("Context impact closure omits or changes an actual correction")
    actual_flags = expected.get("source_flags_by_row")
    if actual_flags is None and all("source_flags" in row for row in expected["rows"]):
        actual_flags = {row["catalog_row_id"]:row["source_flags"] for row in expected["rows"]}
    if actual_flags is not None:
        if any(row["source_flags"] != actual_flags.get(str(row["catalog_row_id"]),
                actual_flags.get(row["catalog_row_id"])) for row in inputs["overlay"]["rows"]):
            raise ValueError("Context impact NP eligibility differs from actual catalogue rows")
    algorithm = body["feature_algorithm_config"]
    from src.pipeline.stage2 import configuration
    settings = configuration(algorithm.get("stage2_config"))
    options = algorithm.get("engine_options",{})
    if (inputs["mass_config"] != {"ppm":settings["mass_ppm"],"max_mass_hypotheses":int(options.get("max_mass_hypotheses",3))}
            or inputs["virtual_enabled"] != algorithm["virtual_np"]["enabled"]
            or _digest(inputs["virtual_specs"]) != algorithm["virtual_np"]["rulebank_sha256"]
            or inputs["virtual_parent_ppm"] != float(options.get("virtual_options",{}).get("parent_ppm",12.))):
        raise ValueError("Context impact mass or virtual-rule semantics differ from the actual algorithm")
    if actual_observations is not None:
        from src.pipeline.stage3_formula import _observed_formula_digest
        if (_mass_observation_projection(actual_observations) != inputs["observed_mass_rows"]
                or {query:_observed_formula_digest(rows) for query,rows in actual_observations.items()}
                != inputs["full_observation_digests"]):
            raise ValueError("Context impact projection differs from actual observed query spectra")
    if actual_mask is not None:
        actual = {name:sorted(getattr(actual_mask,name) if hasattr(actual_mask,name) else actual_mask[name])
            for name in ("denied_reference_keys","denied_catalog_keys","denied_seed_keys")}
        if actual != inputs["mask"]:
            raise ValueError("Context impact projection differs from the actual reference/catalogue/seed mask")
    impact = _recompute_overlay_impact(inputs)
    if impact != proof.get("overlay_impact"):
        raise ValueError("Context adoption window proof failed independent CPU replay")
    if proof.get("adopted") is not impact["complete_context_unaffected"]:
        raise ValueError("Affected Source11 contexts cannot be adopted unchanged")
    if proof.get("adopted") and proof.get("current_features_sha256") != proof.get("original_features_sha256"):
        raise ValueError("Unchanged context adoption changed its complete feature table")
    return impact


def _source11_context_candidate(engine, relative, body, selected, mask):
    compatibility = getattr(engine,"cache_compatibility",None)
    if compatibility is None or relative not in compatibility.get("contexts",{}):
        return None,None
    original = Path(compatibility["context_root"]) / relative
    if (original.is_symlink() or not original.is_file()
            or sha256(original) != compatibility["contexts"][relative]):
        raise ValueError("Original Source11 context bytes changed")
    saved = json.loads(original.read_text())
    previous = json.loads(json.dumps(body))
    previous["input_binding"] = _without_mass_overlay_binding(previous["input_binding"])
    previous["implementations"] = compatibility["source_binding"]
    for key in ("catalogue_mass_overlay_sha256","catalogue_mass_overlay_policy"):
        previous["feature_algorithm_config"].pop(key,None)
    if saved.get("binding") != _digest(previous):
        raise ValueError("Source11 context has different observations, masks, models or scientific configuration")
    if (saved.get("features_sha256") != _digest(saved.get("features"))
            or saved.get("parallel_execution_source_binding") != compatibility["source_binding"]):
        raise ValueError("Original Source11 feature or producer evidence changed")
    impact,impact_inputs = engine.context_overlay_impact(selected,mask,include_inputs=True)
    proof = {"format":"casmi26-stage4-origin-preserving-context-adoption-v1",
        "compatibility_manifest_sha256":compatibility["manifest_sha256"],
        "original_context_sha256":compatibility["contexts"][relative],
        "original_context_binding":saved["binding"],"original_relative_path":relative,
        "original_source_binding":compatibility["source_binding"],
        "original_features_sha256":saved["features_sha256"],"overlay_impact":impact,
        "overlay_impact_inputs":impact_inputs,
        "original_bytes_modified":False,"new_inference_claimed":False,
        "adopted":impact["complete_context_unaffected"],
        "current_features_sha256":saved["features_sha256"] if impact["complete_context_unaffected"] else None,
        "current_context_binding":_digest(body),"current_source_binding":body["implementations"],
        "current_context_input":body,"current_relative_path":relative}
    engine._cache_adoptions[_digest(proof)] = proof
    if not impact["complete_context_unaffected"]:
        return None,None
    return saved,proof


@dataclass(frozen=True)
class EvaluationQuery:
    query_id: str
    fold: int
    spectra: tuple
    truth_key: str
    novelty_class: int
    natural_product: bool = False
    alias_keys: tuple = ()

    def __post_init__(self):
        if (not isinstance(self.query_id, str) or not self.query_id or type(self.fold) is not int
                or self.fold not in range(5) or self.novelty_class not in (1, 2, 3)
                or not isinstance(self.truth_key, str) or len(self.truth_key) != 14 or not self.spectra):
            raise ValueError("Invalid existing-fold evaluation query")


class _SeedCatalogueAdapter:
    """Expose already mmap'd mechanical arrays to the immutable seed module."""
    def __init__(self, catalog):
        self.catalog, self.directory, self.manifest = catalog, catalog.root, catalog.manifest
        self.mass_overlay = getattr(catalog,"mass_overlay",None)
        for name in ("masses", "source_flags", "np_likeness", "keys"):
            setattr(self, name, catalog.arrays[name])
    def __len__(self): return len(self.catalog)
    def smiles(self, row): return self.catalog.smiles(row)
    def seed_index(self):
        from src.denovo.virtual_np_expansion import NaturalProductSeedIndex
        return NaturalProductSeedIndex.from_catalog(self)


def _official_keys(values):
    result = frozenset(value.decode("ascii") if isinstance(value,(bytes,np.bytes_)) else str(value) for value in values)
    if any(re.fullmatch(r"[A-Z]{14}",value) is None for value in result):
        raise ValueError("Training membership requires verified official structural keys")
    return result


class TrainingMembershipContext:
    """Available labels, built from audited rows; no query truth is accepted.

    CV retains a reference-row-aligned mechanical key array. Production uses
    the actual five-NN training union plus full indexed reference identities;
    production contexts cannot be reused with a held-out reference mask.
    """
    def __init__(self,training_keys,reference_keys_by_row,*,provenance,reference_rows=None):
        self.training_keys=_official_keys(training_keys);self.provenance=dict(provenance)
        self.training_keys_sha256=_digest(sorted(self.training_keys))
        self.reference_keys_by_row=None
        if reference_keys_by_row is not None:
            array=np.asarray(reference_keys_by_row)
            if array.ndim!=1 or array.dtype.kind not in {"S","U"}:
                raise ValueError("Reference membership keys must align one-to-one with actual index rows")
            _official_keys(np.unique(array))
            self.reference_keys_by_row=array.astype("S14",copy=True)
            self.reference_keys_by_row.setflags(write=False)
            self.reference_rows=len(array)
            self.reference_keys_sha256=hashlib.sha256(self.reference_keys_by_row.tobytes()).hexdigest()
        else:
            if type(reference_rows)is not int or reference_rows<0 or self.provenance.get("scope")!="public_actual_training_and_references":
                raise ValueError("Only an explicitly source-bound public context may omit reference row keys")
            self.reference_rows=reference_rows;self.reference_keys_sha256=None
        self._cache={};self.cache_hits=0

    @classmethod
    def from_public_keys(cls,keys,*,reference_rows,provenance):
        if (provenance.get("format")!=PUBLIC_MEMBERSHIP_FORMAT or provenance.get("query_labels_used")is not False
                or provenance.get("contains_all_public_reference_rows")is not True or provenance.get("reference_rows")!=reference_rows
                or sorted(row.get("fold")for row in provenance.get("nn_training_sources",[]))!=list(range(5))):
            raise ValueError("Public membership lacks its independent clean-data source proof")
        return cls(keys,None,reference_rows=reference_rows,provenance={**provenance,"scope":"public_actual_training_and_references"})

    def available_keys(self,allowed_reference_mask):
        mask=np.asarray(allowed_reference_mask)
        if mask.dtype!=np.bool_ or mask.shape!=(self.reference_rows,):
            raise ValueError("Training membership must use the actual current reference-row mask")
        if self.reference_keys_by_row is None and not mask.all():
            raise ValueError("Full public membership cannot substitute for a CV/view reference mask")
        signature=hashlib.sha256(np.packbits(mask,bitorder="little").tobytes()+len(mask).to_bytes(8,"little")).hexdigest()
        if signature in self._cache:
            self.cache_hits+=1;return self._cache[signature]
        references=_official_keys(np.unique(self.reference_keys_by_row[mask])) if self.reference_keys_by_row is not None else self.training_keys
        result=self.training_keys|references
        self._cache[signature]=(result,{"policy":TRAIN_MEMBERSHIP_POLICY,"reference_mask_sha256":signature,
            "audited_nn_training_molecules":len(self.training_keys) if self.reference_keys_by_row is not None else self.provenance["nn_training_union_molecules"],
            "allowed_reference_rows":int(mask.sum()),
            "allowed_reference_molecules":len(references) if self.reference_keys_by_row is not None else self.provenance["allowed_reference_molecules"],
            "available_training_membership_molecules":len(result),
            "query_truth_or_novelty_used":False})
        return self._cache[signature]

    def apply_reference_denials(self,allowed_reference_mask,denied_keys):
        mask=np.asarray(allowed_reference_mask,dtype=bool).copy()
        if mask.shape!=(self.reference_rows,):raise ValueError("Reference membership row order/count differs")
        if denied_keys:
            if self.reference_keys_by_row is None:
                raise ValueError("Public context cannot stand in for official-key masked CV references")
            mask&=~np.isin(self.reference_keys_by_row,np.asarray(sorted(_official_keys(denied_keys)),dtype="S14"))
        return mask

    def masked_reference_rows(self,allowed_reference_mask,legacy_keys_by_row,denied_keys):
        """Both stored legacy and verified official aliases enforce the mask."""
        mask=self.apply_reference_denials(allowed_reference_mask,denied_keys)
        legacy=np.asarray(legacy_keys_by_row)
        if legacy.shape!=(self.reference_rows,):raise ValueError("Stored reference identities changed row alignment")
        if denied_keys:
            mask&=~np.isin(legacy.astype("U"),np.asarray(sorted(_official_keys(denied_keys)),dtype="U14"))
        return mask

    def source_binding(self):
        return {"policy":TRAIN_MEMBERSHIP_POLICY,"training_keys_sha256":self.training_keys_sha256,
            "reference_row_keys_sha256":self.reference_keys_sha256,"reference_rows":self.reference_rows,
            "provenance":self.provenance,"query_truth_or_novelty_used":False}


def _clean_official_metadata(metadata_path,identity_cache,*,identity_cache_dir=None):
    """Join public rows to an already SHA-validated exact-input identity cache."""
    import polars as pl
    columns=["row_id","is_clean","normalized_smiles"]
    if identity_cache_dir is not None:columns += ["ingest_lib","instrument_type"]
    frame=pl.read_parquet(metadata_path,columns=columns)
    if frame["row_id"].null_count() or frame["row_id"].n_unique()!=frame.height:
        raise ValueError("Membership metadata row IDs must be globally unique")
    frame=frame.filter(pl.col("is_clean").fill_null(False))
    mapping={}
    for smiles in frame["normalized_smiles"].unique().to_list():
        if not isinstance(smiles,str) or smiles not in identity_cache._keys:
            raise ValueError("Clean membership structure is absent from the verified identity cache; no RDKit fallback")
        mapping[smiles]=identity_cache.official_key(smiles)
    _official_keys(mapping.values())
    frame=frame.with_columns(pl.col("normalized_smiles").replace_strict(mapping).alias("official_key"))
    if identity_cache_dir is not None:
        attributes=pl.read_parquet(Path(identity_cache_dir)/"identities.parquet",columns=["normalized_smiles","formula","exact_mass"])
        frame=frame.join(attributes,on="normalized_smiles",how="left",maintain_order="left",validate="m:1")
    return frame


def _audited_training_keys(frame,train_indices_path,report,*,expected_fold):
    """Reproduce the trained molecule-pool digest using mechanical joins only."""
    import polars as pl
    path=Path(train_indices_path);binding=report.get("training_provenance",{})
    if (sha256(path)!=binding.get("train_indices_sha256") or binding.get("excluded_training_folds")!=[expected_fold]
            or report.get("formal_training_completed")is not True):
        raise ValueError("Membership training rowset is not the completed audited NN fold")
    ids=pl.read_parquet(path,columns=["row_id"])
    if ids["row_id"].null_count() or ids["row_id"].n_unique()!=ids.height:
        raise ValueError("Training membership row IDs are not exact unique observations")
    selected=frame.join(ids,on="row_id",how="semi",maintain_order="left")
    if selected.height!=ids.height:raise ValueError("Training membership rowset contains missing/unclean metadata rows")
    lib=pl.col("ingest_lib").cast(pl.String).fill_null("").str.to_lowercase()
    domain=lib.str.starts_with("enveda")&pl.col("instrument_type").cast(pl.String).fill_null("").str.contains(r"(?i)tims[\s_-]*tof")
    grouped=selected.group_by("official_key",maintain_order=True).agg(
        pl.col("normalized_smiles").first().alias("smiles"),pl.col("row_id").sort().alias("row_ids"),
        pl.col("row_id").filter(domain).sort().alias("domain_row_ids"),
        pl.col("row_id").filter(lib.is_in(["riken","gnps"])).sort().alias("natural_row_ids"),
        pl.col("formula").first(),pl.col("exact_mass").first()).sort("official_key")
    digest=hashlib.sha256()
    for value in grouped.iter_rows(named=True):
        value["key"]=value.pop("official_key")
        digest.update(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode());digest.update(b"\n")
    pool_sha=digest.hexdigest()
    verification=report.get("training_pool_verification",{})
    if (pool_sha!=report.get("molecule_pool_sha256") or grouped.height!=report.get("training_molecules")
            or verification.get("audited_spectra")!=ids.height or verification.get("provided_spectra")!=ids.height
            or verification.get("formal_full_pool_verified")is not True):
        raise ValueError("Membership molecule keys/rows differ from the actual trained NN pool digest")
    return _official_keys(grouped["official_key"].to_list()),{"fold":expected_fold,"train_indices_sha256":binding["train_indices_sha256"],
        "molecule_pool_sha256":pool_sha,"training_molecules":grouped.height,"training_spectra":ids.height}


def export_public_training_membership(metadata_path,identity_cache_dir,output_dir,*,nn_training_sources,stage2_index,
        expected_identity_cache_manifest_sha256=None,verifier=None):
    """Export actual five-NN training union plus indexed references, never GT.

    The bundle producer already validates checkpoint bytes; their supplied SHA
    is bound again to each report. Pool digests below are independently rebuilt
    from audited row IDs and the exact verified mechanical identity attributes.
    """
    import polars as pl
    from src.pipeline.stage3_evaluation import VerifiedEvaluationIdentityCache
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    directory=Path(output_dir);manifest_path=directory/"manifest.json";verifier=verifier or OnceSHA256Verifier()
    cache=VerifiedEvaluationIdentityCache(identity_cache_dir,metadata_path);proof=cache.report()
    if expected_identity_cache_manifest_sha256 is not None and proof["identity_cache_manifest_sha256"]!=expected_identity_cache_manifest_sha256:
        raise ValueError("Public training membership identity-cache manifest pin differs")
    metadata_sha=sha256(metadata_path)
    if sorted(row.get("fold")for row in nn_training_sources)!=list(range(5)):
        raise ValueError("Production membership needs all five actual NN training sources")
    sources=[];source_inputs=[]
    for source in sorted(nn_training_sources,key=lambda row:row["fold"]):
        report_path,audit_path=Path(source["report"]),Path(source["audit"])
        report,audit=json.loads(report_path.read_text()),json.loads(audit_path.read_text())
        binding=report.get("training_provenance",{});indices=Path(source.get("train_indices")or audit.get("training_indices_path",""))
        if (binding.get("metadata_sha256")!=metadata_sha or report.get("checkpoint_sha256")!=source.get("checkpoint_sha256")
                or binding.get("training_audit_sha256")!=sha256(audit_path) or not indices.is_file()
                or binding.get("train_indices_sha256")!=sha256(indices) or audit.get("train_indices_sha256")!=binding.get("train_indices_sha256")
                or audit.get("excluded_training_folds")!=[source["fold"]]
                or any(audit.get(key)!=0 for key in ("official_identity_overlap","legacy_identity_overlap","exact_spectrum_overlap"))):
            raise ValueError("Production membership source is not an actual audited model rowset")
        item={"fold":source["fold"],"checkpoint_sha256":source["checkpoint_sha256"],
            "training_report_sha256":sha256(report_path),"training_audit_sha256":sha256(audit_path),
            "train_indices_sha256":binding["train_indices_sha256"]}
        source_inputs.append(item);sources.append((source["fold"],indices,report,item))
    index_root=Path(stage2_index);index,index_sha=verifier.manifest(index_root/"manifest.json")
    if index.get("inputs",{}).get("clean_meta",{}).get("sha256")!=metadata_sha:
        raise ValueError("Production reference index came from different clean metadata")
    entries=index["files"]
    entry=entries["metadata.parquet"] if isinstance(entries,dict) else next(row for row in entries if row.get("name")=="metadata.parquet")
    reference_meta=index_root/"metadata.parquet"
    verifier.verify(reference_meta,entry["sha256"],expected_bytes=entry.get("size_bytes",entry.get("bytes")))
    input_binding=_digest({"metadata_sha256":metadata_sha,"identity_cache_manifest_sha256":proof["identity_cache_manifest_sha256"],
        "nn_sources":source_inputs,"reference_index_manifest_sha256":index_sha,"reference_metadata_sha256":entry["sha256"]})
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest.get("source_inputs_sha256")!=input_binding:
            raise ValueError("Existing public membership belongs to another actual model/reference release")
        load_public_training_membership(directory,reference_rows=manifest["reference_rows"],expected_metadata_sha256=metadata_sha,verifier=verifier)
        return manifest
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):raise ValueError("Public membership export requires an empty directory")
    frame=_clean_official_metadata(metadata_path,cache,identity_cache_dir=identity_cache_dir)
    training_union=set();source_proofs=[]
    for fold,indices,report,item in sources:
        keys,actual=_audited_training_keys(frame,indices,report,expected_fold=fold)
        training_union.update(keys);source_proofs.append({**item,**actual,"actual_pool_digest_recomputed":True})
    references=pl.read_parquet(reference_meta,columns=["row_id","normalized_smiles"])
    if references["row_id"].n_unique()!=references.height:raise ValueError("Production reference rows repeat")
    joined=references.join(frame.select("row_id","normalized_smiles","official_key"),on="row_id",how="left",maintain_order="left",suffix="_source",validate="1:1")
    if joined["official_key"].null_count() or joined.filter(pl.col("normalized_smiles")!=pl.col("normalized_smiles_source")).height:
        raise ValueError("Indexed reference identities do not match their actual source row IDs/strings")
    reference_keys=_official_keys(joined["official_key"].to_list());union=frozenset(training_union)|reference_keys
    clean_keys=_official_keys(frame["official_key"].unique().to_list())
    keys=np.asarray(sorted(union),dtype="S14")
    key_path=directory/"keys.npy";np.save(key_path,keys,allow_pickle=False);key_path.chmod(0o600)
    manifest={"format":PUBLIC_MEMBERSHIP_FORMAT,"policy":TRAIN_MEMBERSHIP_POLICY,"source_inputs_sha256":input_binding,
        "metadata_sha256":metadata_sha,"identity_cache_manifest_sha256":proof["identity_cache_manifest_sha256"],
        "identity_records_sha256":proof["identities_sha256"],"keys_sha256":sha256(key_path),
        "keys_size_bytes":key_path.stat().st_size,"key_count":len(keys),"clean_rows":frame.height,
        "clean_molecules":len(clean_keys),"clean_keys_equals_actual_union":clean_keys==union,
        "clean_keys_outside_actual_union":len(clean_keys-union),"nn_training_union_molecules":len(training_union),
        "reference_rows":references.height,"allowed_reference_molecules":len(reference_keys),
        "reference_index_manifest_sha256":index_sha,"reference_metadata_sha256":entry["sha256"],
        "nn_training_sources":source_proofs,"contains_all_public_reference_rows":reference_keys.issubset(union),
        "query_labels_used":False,"learned_features":False}
    _write(manifest_path,manifest);return manifest


def load_public_training_membership(directory,*,reference_rows,expected_metadata_sha256=None,expected_keys_sha256=None,
        expected_manifest_sha256=None,verifier=None):
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    directory=Path(directory);verifier=verifier or OnceSHA256Verifier()
    manifest,digest=verifier.manifest(directory/"manifest.json",expected_manifest_sha256)
    if manifest.get("format")!=PUBLIC_MEMBERSHIP_FORMAT or manifest.get("policy")!=TRAIN_MEMBERSHIP_POLICY or manifest.get("query_labels_used")is not False:
        raise ValueError("Unsupported public training membership protocol")
    count=manifest.get("key_count");nn_count=manifest.get("nn_training_union_molecules");ref_count=manifest.get("allowed_reference_molecules")
    if (any(type(value)is not int or value<0 for value in (count,nn_count,ref_count,manifest.get("reference_rows")))
            or not max(nn_count,ref_count)<=count<=nn_count+ref_count or ref_count>manifest["reference_rows"]
            or any(row.get("actual_pool_digest_recomputed")is not True for row in manifest.get("nn_training_sources",[]))):
        raise ValueError("Public membership actual union/reference accounting is inconsistent")
    if expected_metadata_sha256 is not None and manifest.get("metadata_sha256")!=expected_metadata_sha256:
        raise ValueError("Public training membership uses another metadata source")
    if expected_keys_sha256 is not None and manifest.get("keys_sha256")!=expected_keys_sha256:
        raise ValueError("Public training membership key asset differs")
    verifier.verify(directory/"keys.npy",manifest["keys_sha256"],expected_bytes=manifest["keys_size_bytes"])
    keys=np.load(directory/"keys.npy",mmap_mode="r",allow_pickle=False)
    if keys.dtype!=np.dtype("S14") or keys.shape!=(manifest.get("key_count"),) or len(np.unique(keys))!=len(keys) or not np.array_equal(keys,np.sort(keys)):
        raise ValueError("Public training membership keys are not exact sorted unique S14 rows")
    context=TrainingMembershipContext.from_public_keys(keys,reference_rows=reference_rows,
        provenance={**manifest,"membership_manifest_sha256":digest})
    return context


class DynamicCandidateChemistry:
    """Validate each new serialized string once; known row IDs never enter here."""
    def __init__(self):
        self.cache, self.calls = {}, 0

    def candidate(self, row, *, origin, denied_seed_keys=()):
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdMolDescriptors
        smiles = row.get("smiles", row.get("normalized_smiles", row.get("canonical_smiles")))
        if not isinstance(smiles, str) or not smiles:
            raise ValueError("External structure lacks serialized SMILES")
        if smiles not in self.cache:
            self.calls += 1
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
            key = canonicalize_smiles_to_ik14(smiles)
            if molecule is None or not key or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
                raise ValueError("External structure is not a valid neutral connected molecule")
            self.cache[smiles] = {"key": key, "smiles": smiles,
                "exact_mass": float(rdMolDescriptors.CalcExactMolWt(molecule)),
                "formula": rdMolDescriptors.CalcMolFormula(molecule), "np_likeness": 0., "source_flags": 0}
        result = {**row, **self.cache[smiles], "origin": origin, "catalog_row_id": None}
        parent = result.get("parent_key", result.get("network_parent_key"))
        if not parent and result.get("parent_smiles"):
            parent = canonicalize_smiles_to_ik14(result["parent_smiles"])
            result["parent_key"] = parent
        if parent and parent in denied_seed_keys:
            return None
        return result


def _within_mass(candidate, hypotheses, ppm=15.):
    return any(abs(candidate["exact_mass"] - h["neutral_mass"]) / h["neutral_mass"] * 1e6 <= ppm for h in hypotheses)


def _merge_pool(pool, extra):
    """Prefer a real allowed row; generated masked keys remain dynamic."""
    for row in extra:
        key = row["key"]
        old = pool.get(key)
        if old is None:
            pool[key] = dict(row)
        else:
            winner = old if old.get("catalog_row_id") is not None else row if row.get("catalog_row_id") is not None else old
            winner = dict(winner)
            for feature in ("virtual_route_prior", "test_network_score"):
                if feature in old or feature in row:
                    winner[feature] = max(float(old.get(feature, 0)), float(row.get(feature, 0)))
            pool[key] = winner


def _full_pool_diagnostics(pool, channels):
    """Observe existing neural scores before shortlist selection; never use truth."""
    output = {"format":"casmi26-stage4-full-pool-diagnostics-v1",
        "full_pool_candidates":len(pool),
        "catalog_mass_pool_candidates":sum(row.get("catalog_row_id") is not None for row in pool),
        "neural_or_fingerprint_reencoding":False,
        "full_pool_scope":"all mass-window catalogue plus independently generated candidates before shared top150; generation may use other channels",
        "catalog_mass_pool_scope":"all allowed catalogue row IDs from observed neutral mass hypotheses +/-15ppm; no generated-only structures",
        "rankings":{}}
    for method in FULL_POOL_ABLATIONS:
        channel = "fp_soft_tanimoto" if method.startswith("fingerprint") else "cosine"
        selected = [row for row in pool if "catalog_mass" not in method or row.get("catalog_row_id") is not None]
        ranked = sorted(selected,key=lambda row:(-float(channels[row["key"]][channel]),row["key"],row["smiles"]))[:25]
        output["rankings"][method] = [{"key":row["key"],"smiles":row["smiles"],
            "catalog_row_id":row.get("catalog_row_id"),"channel_score":float(channels[row["key"]][channel])} for row in ranked]
    return output


class Stage4FeatureEngine:
    """Shared inference algorithm: one CV pair or a production 5-pair runtime."""
    def __init__(self, *, catalog, retriever, formula, library, reference_mask,
            base_model_provenance, fold=None, virtual_expander=None, shield=None, ppm_model=None,
            stage2_config=None, options=None, training_membership_context=None,
            chemistry_pool=None, execution_options=None, cache_directory=None, score_cache_directory=None,
            cache_compatibility=None):
        self.catalog, self.retriever, self.formula, self.library = catalog, retriever, formula, library
        self.reference_mask = np.asarray(reference_mask, dtype=bool)
        self.fold, self.provenance = fold, dict(base_model_provenance)
        self.virtual, self.shield, self.ppm = virtual_expander, shield, ppm_model
        self.stage2_config, self.options = stage2_config, dict(options or {})
        self.execution_options = dict(execution_options or {})
        for key in ("chemistry_workers", "chemistry_parallel_backend"):
            if key in self.options:
                self.execution_options.setdefault(key, self.options.pop(key))
        self.cache_directory = Path(cache_directory).resolve() if cache_directory is not None else None
        self.learned_cache_directory = (Path(score_cache_directory).resolve() if score_cache_directory is not None
            else self.cache_directory / "learned" if self.cache_directory is not None else None)
        if self.cache_directory is not None and hasattr(catalog,"root") and hasattr(library,"index_dir"):
            self.options["virtual_options"] = {k:v for k,v in self.options.get("virtual_options",{}).items() if k != "max_seconds"}
            self.options["virtual_options"].setdefault("max_parent_rows",8)
            self.options["virtual_options"].setdefault("max_reaction_calls",64)
            self.options["virtual_execution_policy"] = "deterministic_bounded_work_v1"
            self.options["network_options"] = {**self.options.get("network_options",{}),"max_seconds":None}
            self.options["network_propagation_options"] = {**self.options.get("network_propagation_options",{}),"max_seconds":None}
        self.chemistry_pool = chemistry_pool
        self._owns_chemistry_pool = False
        self._neural_channels = {}
        self._cached_chemistry_execution_reports = {}
        self._cache_adoptions = {}
        self.cache_compatibility = cache_compatibility
        if cache_compatibility is not None:
            _validate_source11_binding(cache_compatibility.get("source_binding"),self._implementation_sources())
            if (cache_compatibility.get("format") != SOURCE11_COMPATIBILITY_FORMAT
                    or cache_compatibility.get("catalog_manifest_sha256") != getattr(catalog,"manifest_sha256",None)
                    or cache_compatibility.get("embedding_manifest_sha256") != getattr(catalog,"embedding_manifest_sha256",None)
                    or cache_compatibility.get("mass_overlay_sha256") != getattr(getattr(catalog,"mass_overlay",None),"sha256",None)):
                raise ValueError("Cache compatibility belongs to another catalogue, index or properties overlay")
        self._parent_reaction_cache = None
        self._cache_statistics = {"formula_hits": 0, "formula_misses": 0,
            "neural_hits": 0, "neural_misses": 0, "superset_views": 0}
        if self.cache_directory is not None:
            self.cache_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if hasattr(retriever, "set_caches"):
                from src.inference.stage4_mechanical_cache import MechanicalGraphCache, QueryCandidateScoreCache
                retriever.set_caches(mechanical_cache=MechanicalGraphCache(self.cache_directory / "graphs"),
                    score_cache=QueryCandidateScoreCache(self.learned_cache_directory / "scores"))
                if cache_compatibility is not None:
                    if not hasattr(retriever,"configure_source11_cache_compatibility"):
                        raise ValueError("Retriever lacks the audited Source11 score-cache compatibility adapter")
                    retriever.configure_source11_cache_compatibility(cache_compatibility)
        self.chemistry, self.formula_cache, self.profiles = DynamicCandidateChemistry(), {}, []
        self.formula_results_by_query = {}
        self.runtime_cuda_verified = False
        self.training_membership_context=training_membership_context
        if training_membership_context is not None:
            if not isinstance(training_membership_context,TrainingMembershipContext):
                raise TypeError("Expected source-bound TrainingMembershipContext")
            if fold is not None and (training_membership_context.provenance.get("scope")!="cv_fold" or training_membership_context.provenance.get("fold")!=fold):
                raise ValueError("Training-membership context belongs to another held-out fold")
            if fold is not None:
                for field in ("train_indices_sha256","metadata_sha256"):
                    expected=self.provenance.get("retriever",{}).get(field)
                    if expected is not None and training_membership_context.provenance.get(field)!=expected:
                        raise ValueError("Training-membership context differs from actual audited NN rows/source")
            if fold is None and training_membership_context.provenance.get("scope")!="public_actual_training_and_references":
                raise ValueError("Production needs the actual public training/reference context")
        if fold is not None:
            if catalog.usage != "cv" or catalog.query_fold != fold:
                raise ValueError("CV requires the actual single held-out fold catalogue")
            for name, proof in self.provenance.items():
                excluded = proof.get("excluded_training_folds", proof.get("excluded_folds", []))
                if fold not in excluded or proof.get("purpose") == "production_all_clean":
                    raise ValueError("Learned base model used reporting-fold labels: " + name)
            if set(retriever.predictors) != {fold}:
                raise ValueError("Deployment ensemble is prohibited in outer-fold evaluation")
        elif set(retriever.predictors) != set(range(5)) or len(getattr(formula,"predictors",())) != 5:
            raise ValueError("Production inference requires the five independent NN and CF fold pairs")

    def feature_algorithm_config(self):
        """Bind CV and deployment semantics independently of their fold weights.

        Model-dependent PPM estimates have their own training provenance; the
        invariant here is their audited-training-only estimation policy.
        """
        from src.pipeline.stage2 import configuration
        specs = [spec.as_dict() for spec in self.virtual.specs] if self.virtual is not None else []
        config = {"format":"casmi26-stage4-feature-algorithm-config-v2",
            "catalogue_mass_overlay_sha256":getattr(getattr(self.catalog,"mass_overlay",None),"sha256",None),
            "catalogue_mass_overlay_policy":MASS_OVERLAY_POLICY,
            "engine_options":self.options, "stage2_config":configuration(self.stage2_config),
            "source_membership_policy":source_membership_policy(),
            "reference_mask_policy":"actual_fold_reference_rows_minus_existing_class3_and_current_view_denials_in_legacy_and_verified_official_namespaces",
            "virtual_np":{"enabled":self.virtual is not None,"rule_ids":[spec["id"] for spec in specs],
                "rulebank_sha256":_digest(specs), "policy":"deterministic_bounded_work_v1",
                "max_parent_rows":int(self.options.get("virtual_options",{}).get("max_parent_rows",8)),
                "max_reaction_calls":int(self.options.get("virtual_options",{}).get("max_reaction_calls",64)),
                "round_robin_rules":True},
            "network":{"enabled":bool(self.options.get("enable_network",True)),
                "policy":"deterministic_bounded_work_v1", "max_seconds":None,
                "context_scope":"entire_actual_query_observation_set_and_view_mask",
                "max_pair_evaluations":int(self.options.get("network_options",{}).get("max_pair_evaluations",10000)),
                "max_neighbors":int(self.options.get("network_options",{}).get("max_neighbors",8)),
                "max_anchor_parents":int(self.options.get("network_propagation_options",{}).get("max_anchor_parents",3)),
                "max_candidates_per_query":int(self.options.get("network_propagation_options",{}).get("max_candidates_per_query",128))},
            "metfrag":{"enabled":self.shield is not None,
                "config":asdict(self.shield.config) if self.shield is not None else None},
            "fingerprint_calibration":{"pos_weight":float(self.retriever.pos_weight),
                "temperature":float(self.retriever.temperature)},
            "fixed_pipeline_limits":{"catalogue_mass_ppm":15.,"shortlist_candidates":150,
                "metfrag_candidates":80,"output_candidates":25,"network_maximum_hops":1},
            "execution_reuse_policy":{"query_formula":"observed_digest_once",
                "neural_scores":"query_observation_and_candidate_representation_once",
                "view_sensitive_evidence":"recomputed_under_actual_reference_mask",
                "metfrag":"unique_union_of_each_view_top80"},
            "ppm_calibration_policy":"audited_training_np_only_with_fold_exclusion_or_explicit_unavailable"}
        return json.loads(json.dumps(config,sort_keys=True,allow_nan=False))

    def _formulas(self, query_ids, groups):
        from src.pipeline.stage3_formula import _observed_formula_digest
        identities = [(query, _observed_formula_digest(group)) for query,group in zip(query_ids,groups)]
        disk = {}
        if self.learned_cache_directory is not None:
            for identity in identities:
                binding = _digest({"query":identity[0],"observations":identity[1],
                    "formula_model_provenance":self.provenance.get("formula"),
                    "implementations":self._implementation_sources()})
                path = self.learned_cache_directory / "formula" / (binding + ".json")
                disk[identity] = (path,binding)
                producer_binding,producer_path = binding,path
                legacy = getattr(self,"cache_compatibility",None)
                if identity not in self.formula_cache and not path.exists() and legacy is not None:
                    producer_binding = _digest({"query":identity[0],"observations":identity[1],
                        "formula_model_provenance":self.provenance.get("formula"),
                        "implementations":legacy["source_binding"]})
                    producer_path = path.with_name(producer_binding + ".json")
                if identity not in self.formula_cache and producer_path.exists():
                    if producer_path.is_symlink():
                        raise ValueError("Persistent formula evidence cannot be a symlink")
                    saved = json.loads(producer_path.read_text())
                    if (saved.get("format") != "casmi26-stage4-query-formula-cache-v1"
                            or saved.get("binding") != producer_binding or saved.get("result_sha256") != _digest(saved.get("result"))):
                        raise ValueError("Persistent formula query evidence belongs to different observations/models/source")
                    self.formula_cache[identity] = saved["result"]
                    if producer_binding != binding:
                        proof = {"kind":"query_formula","compatibility_manifest_sha256":legacy["manifest_sha256"],
                            "original_path":str(producer_path),"original_sha256":sha256(producer_path),
                            "original_binding":producer_binding,"requested_binding":binding,
                            "original_source_binding":legacy["source_binding"],
                            "result_sha256":saved["result_sha256"],"original_bytes_modified":False,
                            "reason":"identical_observations_CF_models_and_all_formula_dependencies"}
                        self._cache_adoptions[_digest(proof)] = proof
        missing = [(identity, group) for identity, group in zip(identities, groups) if identity not in self.formula_cache]
        self._cache_statistics["formula_hits"] += len(identities)-len(missing)
        self._cache_statistics["formula_misses"] += len(missing)
        if missing:
            observations = [group for _, group in missing]
            if hasattr(self.formula, "predict_many"):
                predictions = self.formula.predict_many(observations)
            else:
                from src.pipeline.stage3_batched_formula import predict_formula_many
                predictions = predict_formula_many(self.formula, observations,
                    batch_size=int(self.options.get("formula_batch_size", 16)),
                    workers=int(self.options.get("formula_workers", 1)))
            if len(predictions) != len(missing):
                raise ValueError("Formula batch changed current query alignment")
            self.formula_cache.update({query: result for (query, _), result in zip(missing, predictions)})
            for (identity,_),result in zip(missing,predictions):
                if identity in disk:
                    path,binding = disk[identity]
                    _write(path,{"format":"casmi26-stage4-query-formula-cache-v1","binding":binding,
                        "result":result,"result_sha256":_digest(result),"observed_spectra_only":True})
        self.formula_results_by_query.update({query:self.formula_cache[identity] for query,identity in zip(query_ids,identities)})
        return [self.formula_cache[identity] for identity in identities]

    def _scores(self, groups, pools, mask):
        from src.inference.stage4_runtime import CHANNELS
        result = self.retriever.score_many(groups, pools, denied_catalog_keys=mask.denied_catalog_keys)
        if len(result) != len(pools):
            raise ValueError("Retriever changed query coverage")
        profile = dict(self.retriever.last_profile)
        for pool, matrix in zip(pools, result):
            if np.asarray(matrix).shape != (len(pool), len(CHANNELS)) or not np.isfinite(matrix).all():
                raise ValueError("Retriever did not score every candidate/channel exactly once")
        if self.fold is not None and profile.get("folds") != [self.fold]:
            raise ValueError("A reporting fold was scored with another fold or deployment ensemble")
        self.runtime_cuda_verified |= profile.get("actual_cuda") is True or profile.get("cached_cuda_scoring_origin_verified") is True
        self.profiles.append(profile)
        return [{row["key"]: {name: float(value) for name, value in zip(CHANNELS, scores)}
                 for row, scores in zip(pool, matrix)} for pool, matrix in zip(pools, result)]

    @staticmethod
    def _candidate_token(row):
        # The same official key can be a permitted catalogue row in Expanded
        # and an independently reconstructed dynamic graph in NP3.
        value = row.get("catalog_row_id")
        return (("catalog", str(int(value))) if value is not None else ("dynamic", "")) + (
            str(row["key"]), str(row["smiles"]))

    def _implementation_sources(self):
        if not hasattr(self, "_implementation_sources_cache"):
            self._implementation_sources_cache = inference_implementation_binding()
        return self._implementation_sources_cache

    def _parallel(self):
        if self.chemistry_pool is not None:
            return self.chemistry_pool
        if self.cache_directory is None or not hasattr(self.catalog, "root") or not hasattr(self.library, "index_dir"):
            return None  # Explicit small development fixtures only.
        from src.pipeline.stage4_parallel import CPUWorkerDescriptor, ParallelChemistry
        options = dict(self.options)
        options["virtual_execution_policy"] = "deterministic_bounded_work_v1"
        options["virtual_options"] = {k:v for k,v in options.get("virtual_options", {}).items() if k != "max_seconds"}
        options["virtual_options"].setdefault("max_parent_rows", 8)
        options["virtual_options"].setdefault("max_reaction_calls", 64)
        descriptor = CPUWorkerDescriptor(catalog_root=str(self.catalog.root), library_root=str(self.library.index_dir.resolve()),
            cache_root=str(self.cache_directory / "chemistry"),
            catalog_manifest_sha256=self.catalog.manifest_sha256,
            library_manifest_sha256=sha256(self.library.index_dir / "manifest.json"),
            stage2_config=self.stage2_config or {}, options=options,
            graph_cache_root=str(self.cache_directory / "graphs"), source_binding=self._implementation_sources(),
            mass_overlay=str(self.catalog.mass_overlay.path) if getattr(self.catalog,"mass_overlay",None) is not None else None,
            mass_overlay_sha256=getattr(getattr(self.catalog,"mass_overlay",None),"sha256",None),
            compatible_source_binding=(self.cache_compatibility or {}).get("source_binding",{}))
        workers = int(self.execution_options.get("chemistry_workers", 20 if self.fold is not None else 4))
        self.chemistry_pool = ParallelChemistry(descriptor, max_workers=workers,
            start_method=self.execution_options.get("chemistry_parallel_backend", "spawn"))
        self._owns_chemistry_pool = True
        return self.chemistry_pool

    def execution_report(self):
        pool = self.chemistry_pool
        return {"chemistry_pool": pool.report() if pool is not None else {
                "backend":"serial_development_fixture", "requested_workers":0, "initialized_workers":0},
            "execution_options":dict(self.execution_options),
            "query_cache_statistics":dict(self._cache_statistics), "neural_profiles":list(self.profiles),
            "origin_preserving_cache_adoptions":json.loads(json.dumps(list(getattr(self,"_cache_adoptions",{}).values()))),
            "cache_compatibility_manifest_sha256":(getattr(self,"cache_compatibility",None) or {}).get("manifest_sha256"),
            "parent_mechanical_cache_evidence":({"reaction_results":self._parent_reaction_cache.cache.report(),
                "primitive_chemistry":self._parent_reaction_cache.primitives.report()}
                if getattr(self,"_parent_reaction_cache",None) is not None else None),
            "cached_chemistry_execution_reports":json.loads(json.dumps(list(self._cached_chemistry_execution_reports.values()))),
            "cached_producer_proofs_are_current_process_execution":False}

    def restore_cached_chemistry_execution(self, report, *, source_binding, expected_sha256):
        """Retain original producers; never manufacture new worker PIDs/tasks."""
        accepted = [self._implementation_sources()]
        legacy = getattr(self,"cache_compatibility",None)
        if legacy is not None:
            accepted.append(legacy["source_binding"])
        if source_binding not in accepted or _digest(report) != expected_sha256:
            raise ValueError("Cached chemistry execution proof source or payload was changed")
        sources = source_binding
        def add(producer):
            body = {k:v for k,v in producer.items() if k != "producer_id"}
            producer_sources = producer.get("source_binding")
            if (producer.get("format") != "casmi26-stage4-cached-chemistry-producer-v1"
                    or producer_sources not in accepted or producer.get("producer_id") != _digest(body)):
                raise ValueError("Cached chemistry producer identity/source binding differs")
            pool = producer.get("chemistry_pool",{})
            tasks,completed = pool.get("tasks_submitted"),pool.get("tasks_completed")
            workers = pool.get("requested_workers")
            if (type(workers) is not int or not 1 <= workers <= 20 or pool.get("start_method") not in {"spawn","forkserver"}
                    or type(tasks) is not int or tasks < 0 or completed != tasks or pool.get("failures") != 0
                    or pool.get("implementation_binding",{}).get("sources",{}).get("pipeline/stage4_parallel.py") != producer_sources["pipeline/stage4_parallel.py"]):
                raise ValueError("Cached chemistry producer lacks complete actual source-bound tasks")
            profiles = pool.get("worker_initializations",[])
            original_source_root = (legacy or {}).get("source_root") if producer_sources != self._implementation_sources() else None
            original_module = str(Path(original_source_root)/"src/pipeline/stage4_parallel.py") if original_source_root else None
            if (pool.get("actual_initialized_worker_count") != len(profiles)
                    or tasks and not profiles or any(p.get("cuda_initialized") is not False
                    or p.get("readonly_mmap") is not True or p.get("python_ip_network_blocked") is not True
                    or p.get("module_source_sha256") != producer_sources["pipeline/stage4_parallel.py"]
                    or original_module is not None and p.get("module_origin") != original_module for p in profiles)):
                raise ValueError("Cached chemistry worker origin/device/mmap/network proof differs")
            self._cached_chemistry_execution_reports.setdefault(producer["producer_id"],json.loads(json.dumps(producer)))
        current = report.get("chemistry_pool",{})
        if current.get("backend") != "serial_development_fixture":
            body = {"format":"casmi26-stage4-cached-chemistry-producer-v1",
                "source_binding":sources,"chemistry_pool":current}
            add({**body,"producer_id":_digest(body)})
        for producer in report.get("cached_chemistry_execution_reports",[]):
            add(producer)

    def context_overlay_impact(self, selected, mask, *, include_inputs=False):
        """Export and replay a small precursor-only, complete-window closure."""
        overlay = getattr(self.catalog,"mass_overlay",None)
        if overlay is None:
            raise ValueError("Source11 context adoption requires the actual properties overlay")
        from src.pipeline.stage2 import configuration
        from src.pipeline.stage3_formula import _observed_formula_digest
        settings = configuration(self.stage2_config)
        groups = {case.query_id:observed_spectra(case.spectra) for case in selected}
        flags = self.catalog.arrays["source_flags"][overlay.row_ids]
        inputs = {"format":"casmi26-stage4-properties-overlay-impact-inputs-v1",
            "observed_mass_rows":_mass_observation_projection(groups),
            "full_observation_digests":{query:_observed_formula_digest(rows) for query,rows in groups.items()},
            "mass_config":{"ppm":settings["mass_ppm"],"max_mass_hypotheses":int(self.options.get("max_mass_hypotheses",3))},
            "mask":{name:sorted(getattr(mask,name)) for name in
                ("denied_reference_keys","denied_catalog_keys","denied_seed_keys")},
            "overlay":{"sha256":overlay.sha256,"base_catalog_manifest_sha256":self.catalog.manifest_sha256,
                "rows":[{"catalog_row_id":int(row),"key":str(key),"old_mass":float(old),"new_mass":float(new),
                    "source_flags":int(flag)} for row,key,old,new,flag in zip(overlay.row_ids,overlay.keys,
                        overlay.old_masses,overlay.new_masses,flags)]},
            "source_flags":self.catalog.manifest["source_flags"],
            "source_flags_asset_sha256":self.catalog.manifest.get("files",{}).get("source_flags.npy",{}).get("sha256"),
            "virtual_enabled":self.virtual is not None,
            "virtual_specs":[spec.as_dict() if hasattr(spec,"as_dict") else vars(spec)
                for spec in self.virtual.specs] if self.virtual is not None else [],
            "virtual_parent_ppm":float(self.options.get("virtual_options",{}).get("parent_ppm",12.))}
        impact = _recompute_overlay_impact(inputs)
        return (impact,inputs) if include_inputs else impact

    def close(self):
        try:
            if self.chemistry_pool is not None and self._owns_chemistry_pool:
                self.chemistry_pool.close()
        finally:
            if self._parent_reaction_cache is not None:
                self._parent_reaction_cache.uninstall()
            for name in ("mechanical_cache","score_cache"):
                cache = getattr(self.retriever,name,None)
                if cache is not None:
                    cache.close()

    def _mask_file(self, allowed):
        root = self.cache_directory / "reference_masks"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        signature = hashlib.sha256(np.packbits(allowed, bitorder="little").tobytes() + len(allowed).to_bytes(8,"little")).hexdigest()
        target = root / (signature + ".npy")
        if target.exists():
            saved = np.load(target, mmap_mode="r", allow_pickle=False)
            if saved.dtype != np.bool_ or saved.shape != allowed.shape or not np.array_equal(saved, allowed):
                raise ValueError("Reference-mask mechanical cache was changed")
        else:
            pending = target.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.save(stream, allowed, allow_pickle=False)
                stream.flush(); os.fsync(stream.fileno())
            pending.chmod(0o600); pending.replace(target)
        return str(target), sha256(target)

    def _prepare_serial(self, rows, mask, allowed):
        """Small fixture oracle; file-backed formal runs use spawned workers."""
        raw = collect_continuous_stage2_evidence(rows, self.library, allowed,
            candidate_keys=None, config=self.stage2_config, enable_analog=self.options.get("enable_analog", True),
            denied_reference_keys=mask.denied_reference_keys)
        hs = raw["mass"]["mass_hypotheses"][:int(self.options.get("max_mass_hypotheses", 3))]
        rows_by_key = {}
        for h in hs:
            found = self.catalog.search_mass(h["neutral_mass"], 15., denied_catalog_keys=mask.denied_catalog_keys)
            _merge_pool(rows_by_key, self.catalog.candidate_records(found, denied_catalog_keys=mask.denied_catalog_keys))
        for kind in ("multi", "fallback", "generated"):
            for item in raw.get(kind, []):
                key = item.get("key", item.get("tautomer_inchikey14"))
                if kind != "generated" and key in mask.denied_catalog_keys:
                    continue
                if key in rows_by_key:
                    continue
                dynamic = self.chemistry.candidate(item,
                    origin="stage2_analog" if kind == "generated" else "external_training_structure",
                    denied_seed_keys=mask.denied_seed_keys)
                if dynamic is not None and kind != "generated" and dynamic["key"] in mask.denied_catalog_keys:
                    continue
                if dynamic is not None and _within_mass(dynamic, hs):
                    _merge_pool(rows_by_key, [dynamic])
        audits = []
        if self.virtual is not None:
            for h in hs:
                generated = self.virtual.expand(h["neutral_mass"], excluded_seed_keys=mask.denied_seed_keys,
                    denied_catalog_keys=mask.denied_catalog_keys, query_spectra=rows,
                    **self.options.get("virtual_options", {}))
                prepared = [self.chemistry.candidate(row, origin="virtual_np", denied_seed_keys=mask.denied_seed_keys)
                            for row in generated["candidates"]]
                _merge_pool(rows_by_key, [row for row in prepared if row is not None])
                audits.append(generated["audit"])
        return {"raw":raw, "hypotheses":hs, "pool":list(rows_by_key.values()), "virtual_audits":audits}

    def _score_states(self, states, observations):
        """Score the representation superset, then copy pure channels per view."""
        from src.inference.stage4_runtime import CHANNELS
        from src.pipeline.stage3_formula import _observed_formula_digest
        union = {}
        namespace = _digest({"retriever_provenance":self.provenance.get("retriever"),
            "predictor_folds":sorted(self.retriever.predictors),
            "catalog_manifest_sha256":getattr(self.catalog,"manifest_sha256",None),
            "embedding_manifest_sha256":getattr(self.catalog,"embedding_manifest_sha256",None),
            "pos_weight":getattr(self.retriever,"pos_weight",None),
            "temperature":getattr(self.retriever,"temperature",None),
            "implementations":self._implementation_sources()})
        digests = {query:_observed_formula_digest(rows) for query,rows in observations.items()}
        for state in states.values():
            for query, pool in zip(state["ids"], state["pools"]):
                table = union.setdefault(query, {})
                for row in pool:
                    table.setdefault(self._candidate_token(row), row)
        selected_ids, selected_pools = [], []
        for query in sorted(union):
            missing = []
            for token,row in sorted(union[query].items()):
                cache_key = (namespace, query, digests[query], token)
                if cache_key not in self._neural_channels:
                    missing.append(row)
                else:
                    self._cache_statistics["neural_hits"] += 1
            if missing:
                selected_ids.append(query); selected_pools.append(missing)
        if selected_ids:
            # Each row was admitted by at least one actual masked view. Only
            # common denials apply to the union; view eligibility is never lost.
            denials = set.intersection(*(set(s["mask"].denied_catalog_keys) for s in states.values()))
            matrices = self.retriever.score_many([observations[q] for q in selected_ids], selected_pools,
                denied_catalog_keys=denials)
            if len(matrices) != len(selected_ids):
                raise ValueError("Retriever changed unique-query superset coverage")
            profile = dict(self.retriever.last_profile)
            if self.fold is not None and profile.get("folds") != [self.fold]:
                raise ValueError("A reporting fold was scored with another fold or deployment ensemble")
            self.runtime_cuda_verified |= profile.get("actual_cuda") is True or profile.get("cached_cuda_scoring_origin_verified") is True
            self.profiles.append(profile)
            for query,pool,matrix in zip(selected_ids,selected_pools,matrices):
                if np.asarray(matrix).shape != (len(pool),len(CHANNELS)) or not np.isfinite(matrix).all():
                    raise ValueError("Retriever did not score every candidate/channel exactly once")
                for row,values in zip(pool,matrix):
                    self._neural_channels[(namespace,query,digests[query],self._candidate_token(row))] = {
                        name:float(value) for name,value in zip(CHANNELS,values)}
                    self._cache_statistics["neural_misses"] += 1
        for state in states.values():
            old = state.get("channels", [{} for _ in state["ids"]])
            state["channels"] = []
            for query,pool,existing in zip(state["ids"],state["pools"],old):
                values = {}
                for row in pool:
                    # Never mutate the shared pure neural table with network,
                    # formula, source membership or fragmentation features.
                    channel = dict(self._neural_channels[(namespace,query,digests[query],self._candidate_token(row))])
                    channel.update({k:v for k,v in existing.get(row["key"],{}).items() if k not in CHANNELS})
                    values[row["key"]] = channel
                state["channels"].append(values)

    def _records(self, state):
        output = []
        for query,pool,channel,raw,rows,hs in zip(state["ids"],state["pools"],state["channels"],
                state["evidence"],state["groups"],state["hypotheses"]):
            result = state["formula"][query]
            probabilities = result.get("probabilities", {}) if result.get("status") == "ok" else {}
            ordered = sorted(probabilities,key=lambda f:(-probabilities[f],f))
            ranks = {f:index+1 for index,f in enumerate(ordered)}
            for candidate in pool:
                value = channel.setdefault(candidate["key"],{})
                value["formula_probability"] = float(probabilities.get(candidate.get("formula"),0))
                if candidate.get("formula") in ranks:
                    value["formula_rank"] = ranks[candidate["formula"]]
            output.append(build_query_features(pool,stage2_evidence=raw,aligned_channels=channel,
                query_context=rows,provenance=self.provenance,source_flag_mapping=self.catalog.manifest["source_flags"],
                top_k=150,query_neutral_mass=hs[0]["neutral_mass"] if hs else None,stage2_config=self.stage2_config,
                training_membership_keys=state["membership_keys"]))
        return output

    def _network(self, state, context_name):
        from src.denovo.test_network_overlay import AnchorPrediction, build_test_network, propagate_network_candidates
        if not self.options.get("enable_network",True):
            return None
        context = f"fold_{self.fold}:{context_name}" if self.fold is not None else "production"
        anchors = {}
        for query,record in zip(state["ids"],self._records(state)):
            if not record["candidates"]:
                continue
            strongest = max(record["candidates"],key=lambda c:c["features"]["stage2_best_entropy_sim"])
            f = strongest["features"]
            if f["stage2_best_entropy_sim"] >= .85 and f["stage2_top1_margin"] >= .15:
                anchors[query] = AnchorPrediction(strongest["smiles"],f["stage2_best_entropy_sim"],
                    min(1.,f["stage2_top1_margin"]),context,
                    "heldout_reference_match" if self.fold is not None else "production_reference_match")
        network_options = {**self.options.get("network_options",{}), "max_seconds":None}
        propagation_options = {**self.options.get("network_propagation_options",{}), "max_seconds":None}
        network = build_test_network(dict(zip(state["ids"],state["groups"])),
            {q:hs[0]["neutral_mass"] for q,hs in zip(state["ids"],state["hypotheses"]) if hs},
            context_id=context,context_kind="heldout" if self.fold is not None else "production",**network_options)
        mask = state["mask"]
        propagated = propagate_network_candidates(network,anchors,
            excluded_seed_keys_by_query={q:mask.denied_seed_keys for q in state["ids"]},
            denied_catalog_keys_by_query={q:mask.denied_catalog_keys for q in state["ids"]},**propagation_options)
        for index,query in enumerate(state["ids"]):
            existing = {row["key"]:dict(row) for row in state["pools"][index]}
            previous = {self._candidate_token(row) for row in existing.values()}
            extra = [self.chemistry.candidate(row,origin="test_network",denied_seed_keys=mask.denied_seed_keys)
                     for row in propagated["candidates_by_query"].get(query,[])]
            extra = [row for row in extra if row is not None]
            _merge_pool(existing,extra)
            state["pools"][index] = list(existing.values())
            state.setdefault("network_new_graphs",{}).setdefault(query,set()).update(row["smiles"] for row in existing.values()
                if row.get("catalog_row_id") is None and self._candidate_token(row) not in previous)
            for row in extra:
                state["channels"][index].setdefault(row["key"],{})["test_network_score"] = row["test_network_score"]
        return {"network":network["audit"],"propagation":propagated["audit"],
            "anchor_confidence_scope":"fixed observed entropy/margin thresholds; not a fitted probability calibration"}

    def _prepare_network_graphs(self, states, pool):
        if getattr(self.retriever,"mechanical_cache",None) is None:
            return
        by_query = {}
        for state in states.values():
            for query,smiles in state.get("network_new_graphs",{}).items():
                by_query.setdefault(query,set()).update(smiles)
        tasks = [{"query_id":query,"smiles":sorted(smiles)} for query,smiles in sorted(by_query.items()) if smiles]
        if tasks:
            if pool is None or not hasattr(pool,"prepare_graphs"):
                raise ValueError("New network graphs require the source-bound CPU worker pool")
            results = pool.prepare_graphs(tasks)
            if len(results) != len(tasks) or any(result.get("query_id") != task["query_id"]
                    or result.get("prepared_graphs") != len(task["smiles"]) for result,task in zip(results,tasks)):
                raise ValueError("Network graph workers changed exact query/string coverage")

    def build_feature_views(self, contexts):
        """Build all view-sensitive pools, score each unique representation once.

        ``contexts`` contains observed spectra and explicit masks only. Parent
        identities, reference permissions and network universes stay view-local;
        only model-independent mechanical work and pure learned channels share.
        """
        from src.denovo.test_network_overlay import FORBIDDEN_OBSERVED_FIELDS
        from src.pipeline.stage4_features import FORBIDDEN_FIELDS
        from src.pipeline.stage3_formula import _observed_formula_digest
        states, observations, observation_digests = {}, {}, {}
        for view,context in contexts.items():
            query_groups,mask = context["query_groups"],context["mask"]
            ids,groups = list(query_groups),[]
            for query,rows in query_groups.items():
                if any((FORBIDDEN_OBSERVED_FIELDS|FORBIDDEN_FIELDS|SCORING_CONTEXT_LABELS).intersection(row) for row in rows):
                    raise ValueError("Feature generation accepts observed spectra only")
                group = observed_spectra(rows); digest = _observed_formula_digest(group)
                if query in observation_digests and observation_digests[query] != digest:
                    raise ValueError("The same query ID has different observations across views")
                observations[query],observation_digests[query] = group,digest
                groups.append(group)
            states[view] = {"ids":ids,"groups":groups,"mask":mask,
                "evidence":[],"hypotheses":[],"pools":[],"virtual_audits":[]}
        if not observations:
            return {view:{} for view in states}
        if not isinstance(self.training_membership_context,TrainingMembershipContext):
            raise ValueError("Explicit actual training/reference membership context is required before feature calculation")
        for state in states.values():
            allowed = self.training_membership_context.masked_reference_rows(self.reference_mask,
                self.library.metadata["tautomer_inchikey14"].to_numpy(),state["mask"].denied_reference_keys)
            membership_keys,membership_audit = self.training_membership_context.available_keys(allowed)
            state.update(allowed=allowed,membership_keys=membership_keys,membership_audit=membership_audit)
        pool = self._parallel()
        prepared, task_index, tasks, references = {}, {}, [], {}
        for view,state in states.items():
            mask = state["mask"]
            mask_binding = {name:sorted(getattr(mask,name)) for name in
                ("denied_reference_keys","denied_catalog_keys","denied_seed_keys")}
            mask_key = _digest({"allowed":hashlib.sha256(state["allowed"].tobytes()).hexdigest(),**mask_binding})
            if pool is not None:
                path,digest = self._mask_file(state["allowed"])
            for query,rows in zip(state["ids"],state["groups"]):
                identity = (query,observation_digests[query],mask_key)
                references[(view,query)] = identity
                if identity in task_index:
                    continue
                task_index[identity] = len(tasks)
                if pool is None:
                    prepared[identity] = self._prepare_serial(rows,mask,state["allowed"])
                else:
                    tasks.append({"query_id":query,"observed_spectra":rows,"reference_mask_path":path,
                        "reference_mask_sha256":digest,**mask_binding})
        if pool is not None:
            from src.pipeline.stage4_parallel import load_prepared_result
            print(json.dumps({"event":"stage4_parallel_preparation","fold":self.fold,
                "unique_queries":len(observations),"masked_tasks":len(tasks),"views":len(states)}),flush=True)
            descriptors = pool.prepare_queries(tasks)
            if len(descriptors) != len(tasks):
                raise ValueError("CPU preparation changed unique masked-query coverage")
            for identity,index in task_index.items():
                prepared[identity] = load_prepared_result(descriptors[index])
        for view,state in states.items():
            for query in state["ids"]:
                value = prepared[references[(view,query)]]
                state["evidence"].append(value["raw"])
                state["hypotheses"].append(value["hypotheses"])
                state["pools"].append([dict(row) for row in value["pool"]])
                state["virtual_audits"].append(value["virtual_audits"])
        ids = sorted(observations)
        formulas = dict(zip(ids,self._formulas(ids,[observations[q] for q in ids])))
        for state in states.values():
            state["formula"] = formulas
        self._score_states(states,observations)
        if pool is not None and self._parent_reaction_cache is None and hasattr(pool,"descriptor"):
            from src.pipeline.stage4_parallel import install_reaction_cache, compatible_implementation_binding
            previous = compatible_implementation_binding((self.cache_compatibility or {}).get("source_binding"),
                current=pool.implementation)
            self._parent_reaction_cache = install_reaction_cache(Path(pool.descriptor.cache_root) / "mechanical_reactions",
                pool.implementation,compatible_bindings=[previous] if previous is not None else [])
        for view,state in states.items():
            state["network_audit"] = self._network(state,view)
        self._prepare_network_graphs(states,pool)
        # Network candidates depend on each view's own anchors. Only previously
        # unseen representations need this second, still batched, GPU pass.
        self._score_states(states,observations)
        fragmentation, fragment_selection, fragment_tasks = {}, {}, []
        for view,state in states.items():
            state["diagnostics"] = [_full_pool_diagnostics(p,c) for p,c in zip(state["pools"],state["channels"])]
            for query,prepared_pool,record,rows in zip(state["ids"],state["pools"],self._records(state),state["groups"]):
                by_key = {row["key"]:row for row in prepared_pool}
                chosen = [by_key[row["key"]] for row in record["candidates"][:80]]
                fragment_selection[(view,query)] = [(row["key"],row["smiles"]) for row in chosen]
                for row in chosen:
                    # Fragment chemistry is independent of catalogue embedding
                    # access. Use a dynamic record for the exact same SMILES.
                    fragmentation.setdefault(query,{})[(row["key"],row["smiles"])] = {**row,"catalog_row_id":None}
        fragment_values = {}
        if self.shield is not None:
            for query in sorted(fragmentation):
                chosen = [row for _,row in sorted(fragmentation[query].items())]
                fragment_tasks.append({"query_id":query,"observed_spectra":observations[query],"candidates":chosen,
                    "ppm_model":self.ppm.report() if self.ppm is not None else None,"reporting_fold":self.fold,
                    "catalogue_manifest_sha256":self.catalog.manifest_sha256,"shield_config":asdict(self.shield.config),
                    "selected_by_view":{view:[list(token) for token in values]
                        for (view,q),values in fragment_selection.items() if q == query}})
            if pool is not None:
                from src.pipeline.stage4_parallel import load_fragment_result
                descriptors = pool.metfrag_queries(fragment_tasks)
                if len(descriptors) != len(fragment_tasks):
                    raise ValueError("CPU fragmentation changed unique query coverage")
                results = [load_fragment_result(descriptor)["features"] for descriptor in descriptors]
            else:
                results = []
                for task in fragment_tasks:
                    values = []
                    for start in range(0,len(task["candidates"]),80):
                        selected = task["candidates"][start:start+80]
                        values.extend(self.shield.score_candidates(selected,task["observed_spectra"],limit=80,
                            ppm_model=self.ppm,reporting_fold=self.fold,catalogue_manifest_sha256=self.catalog.manifest_sha256))
                    results.append(values)
            for task,values in zip(fragment_tasks,results):
                if len(values) != len(task["candidates"]):
                    raise ValueError("Fragment features changed candidate coverage")
                fragment_values[task["query_id"]] = {(row["key"],row["smiles"]):values for row,values in zip(task["candidates"],values)}
        output = {}
        for view,state in states.items():
            for query,channels in zip(state["ids"],state["channels"]):
                for token in fragment_selection.get((view,query),[]):
                    values = fragment_values.get(query,{}).get(token,{})
                    channels.setdefault(token[0],{}).update({k:v for k,v in values.items() if k.startswith("metfrag_")})
            records = self._records(state)
            for query,record,audit,diagnostic in zip(state["ids"],records,state["virtual_audits"],state["diagnostics"]):
                record["diagnostic_full_pool"] = diagnostic
                record["execution_audit"] = {"formula_status":formulas[query].get("status"),"virtual_np":audit,
                    "network":state["network_audit"],"dynamic_chemical_strings_validated_so_far":self.chemistry.calls,
                    "view":view,"base_models_held_out_fold":self.fold,"available_training_membership":state["membership_audit"],
                    "view_metfrag_candidates":len(fragment_selection.get((view,query),[])),
                    "unique_query_metfrag_candidates":len(fragmentation.get(query,{})),
                    "truth_candidate_injection":False}
            output[view] = dict(zip(state["ids"],records))
        self._cache_statistics["superset_views"] += len(states)
        return output

    def build_features(self, query_groups, *, mask, context_name="expanded"):
        return self.build_feature_views({context_name:{"query_groups":query_groups,"mask":mask}})[context_name]


def _rank(record, method):
    if method in FULL_POOL_ABLATIONS:
        return record["diagnostic_full_pool"]["rankings"][method]
    def score(row):
        f = row["features"]
        if method == "fixed_untrained_prior":
            return .30*f["stage2_best_entropy_sim"] + .30*(f["cosine"]+1)/2 + .20*f["fp_soft_tanimoto"] + .15*f["formula_probability"] + .05*f["in_natural_product_source"]
        name = {"stage2_continuous": "stage2_raw_score", "cosine_only": "cosine", "fingerprint_only": "fp_soft_tanimoto",
            "fp_logodds_only": "fp_logodds", "formula_only": "formula_probability", "metfrag_only": "metfrag_weighted_explained_intensity"}[method]
        return f[name]
    return sorted(record["candidates"], key=lambda row: (-score(row), row["key"], row["smiles"]))[:25]


def _rank_number(candidates, truth):
    return next((i for i, candidate in enumerate(candidates[:25], 1) if candidate["key"] == truth), None)


def _metrics(rows):
    rows = list(rows); n = len(rows)
    return {"molecules": n, "mrr_at_25": sum(row["rr"] for row in rows)/n if n else None,
        "recall_at_1": sum(row["rank"] == 1 for row in rows)/n if n else None,
        "recall_at_25": sum(row["rank"] is not None for row in rows)/n if n else None}


def summarize_rankings(rows):
    return {method: {**_metrics([r for r in rows if r["method"] == method and r["view"] == EXPANDED]),
        "by_fold": {str(f): _metrics([r for r in rows if r["method"] == method and r["view"] == EXPANDED and r["fold"] == f]) for f in range(5)},
        "by_class": {str(c): _metrics([r for r in rows if r["method"] == method and r["view"] == EXPANDED and r["novelty_class"] == c]) for c in (1, 2, 3)}}
        for method in ABLATIONS if any(r["method"] == method for r in rows)}


def evaluate_cases(cases, engine_factory, output, *, expected_molecules=1250, expected_np=250,
        development=False, features_only=False, ranker_params=None, num_boost_round=300,
        batch_size=32, binding=None, np_mask_queries=None):
    """Run real engines or explicit development fixtures; never infer GPU success."""
    from src.pipeline.stage3_formula import _observed_formula_digest
    cases = list(cases); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if len(cases) != expected_molecules or len({c.query_id for c in cases}) != len(cases):
        raise ValueError("The exact expected query set is required, including misses")
    if len({c.truth_key for c in cases}) != len(cases): raise ValueError("Molecular identities repeat across query groups")
    np_cases = [c for c in cases if c.natural_product]
    if len(np_cases) != expected_np: raise ValueError("Actual NP query count differs from requested view population")
    if not development and (expected_molecules != 1250 or expected_np != 250 or {c.fold for c in cases} != set(range(5))):
        raise ValueError("Partial/synthetic experiments must explicitly use development mode")
    if not development and any(sum(c.fold == fold for c in cases) != 250 for fold in range(5)):
        raise ValueError("Formal evaluation requires the existing 250 molecules in each reporting fold")
    if type(batch_size) is not int or batch_size < 1: raise ValueError("Positive query batch size required")
    private = output / "private_features"; private.mkdir(mode=0o700, exist_ok=True)
    np_queries = [NaturalProductQuery(c.query_id, c.fold, c.truth_key, c.alias_keys) for c in np_cases]
    if np_mask_queries is None:
        mask_queries = np_queries
    else:
        mask_queries = list(np_mask_queries)
        if len(mask_queries) != 250 or any(not isinstance(q,NaturalProductQuery) for q in mask_queries):
            raise ValueError("Explicit global NP masks require the complete 250-query population")
        # Keep the strict global population guard even for a small development
        # scoring subset. Never invent folds to satisfy a summary assertion.
        build_np_masks(mask_queries,expected_molecules=250)
        population = {q.query_id:q for q in mask_queries}
        for selected in np_queries:
            original = population.get(selected.query_id)
            if (original is None or selected.fold != original.fold or selected.truth_key != original.truth_key
                    or frozenset(selected.alias_keys) != frozenset(original.alias_keys)):
                raise ValueError("Scored NP queries must preserve the global population's identity, fold and aliases")
    mask_population_binding = {"molecules":len(mask_queries),"reporting_folds":sorted({q.fold for q in mask_queries}),
        "population_sha256":_digest([asdict(q) for q in sorted(mask_queries,key=lambda q:q.query_id)]),
        "scored_molecules":len(np_queries),"explicit_full_population":np_mask_queries is not None}
    all_features, base_proofs, engine_reports = {}, {}, []
    feature_algorithm_config = None
    started = time.monotonic()
    implementations = inference_implementation_binding()
    for fold in sorted({c.fold for c in cases}):
        engine = engine_factory(fold)
        try:
            base_proofs[fold] = engine.provenance
            current_algorithm = engine.feature_algorithm_config() if hasattr(engine,"feature_algorithm_config") else {"synthetic_fixture_unbound":True}
            if feature_algorithm_config is None:
                feature_algorithm_config = current_algorithm
            elif current_algorithm != feature_algorithm_config:
                raise ValueError("Reporting folds use different feature algorithm configurations")
            base = set(getattr(engine, "base_catalog_denials", ()))
            masks = build_np_masks(mask_queries, expected_molecules=len(mask_queries), existing_catalog_denials=base) if np_cases else {}
            contexts = [(EXPANDED, [c for c in cases if c.fold == fold],
                         NaturalProductMask(EXPANDED, frozenset(), frozenset(base), frozenset(base)))]
            contexts += [(view, [c for c in np_cases if c.fold == fold], mask) for view, mask in masks.items()]
            pending_contexts, entries = {}, []
            for view, selected, mask in contexts:
                context_body = {"input_binding": (binding or {}).get("feature_binding", binding), "fold": fold, "view": view,
                    "queries": [c.query_id for c in selected], "model_provenance": engine.provenance,
                    "observations":{c.query_id:_observed_formula_digest(c.spectra) for c in selected},
                    "global_np_mask_population":mask_population_binding,
                    "feature_algorithm_config": current_algorithm,
                    "training_membership_context":engine.training_membership_context.source_binding() if isinstance(getattr(engine,"training_membership_context",None),TrainingMembershipContext) else {"synthetic_fixture":True},
                    "mask": {k: sorted(getattr(mask, k)) for k in ("denied_reference_keys", "denied_catalog_keys", "denied_seed_keys")},
                    "feature_contract": dataset_feature_contract(), "implementations": implementations}
                context_binding = _digest(context_body)
                directory = private / f"fold_{fold}" / view
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / "context.json"
                records,adoption = None,None
                relative = f"fold_{fold}/{view}/context.json"
                original_saved = None
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved.get("binding") != context_binding or saved.get("query_ids") != [c.query_id for c in selected]:
                        raise ValueError("Feature cache belongs to different masks/source/models/query order")
                    if saved.get("source11_context_adoption") is not None:
                        original_saved,adoption = _source11_context_candidate(engine,relative,context_body,selected,mask)
                        if original_saved is None or saved["source11_context_adoption"] != adoption:
                            raise ValueError("Cached context adoption no longer has its original source-bound proof")
                else:
                    saved,adoption = _source11_context_candidate(engine,relative,context_body,selected,mask)
                    original_saved = saved
                if saved is not None:
                    if saved.get("query_ids") != [c.query_id for c in selected]:
                        raise ValueError("Feature cache changed exact query alignment")
                    records = saved["features"]
                    if saved.get("features_sha256") != _digest(records):
                        raise ValueError("Private feature cache was changed")
                    if saved.get("complete_network_context") is not True or set(records) != {c.query_id for c in selected}:
                        raise ValueError("Private feature cache lacks complete actual network/query coverage")
                    engine.runtime_cuda_verified |= saved.get("actual_cuda_evidence") is True
                    for profile in saved.get("execution_profiles", []):
                        if profile not in engine.profiles:
                            engine.profiles.append(profile)
                    if hasattr(engine,"restore_cached_chemistry_execution"):
                        engine.restore_cached_chemistry_execution(saved.get("parallel_execution",{}),
                            source_binding=saved.get("parallel_execution_source_binding"),
                            expected_sha256=saved.get("parallel_execution_sha256"))
                if records is None:
                    pending_contexts[view] = {"query_groups":{c.query_id:list(c.spectra) for c in selected}, "mask":mask}
                entries.append((view, selected, path, context_binding, records,adoption,original_saved))
            if pending_contexts:
                if hasattr(engine, "build_feature_views"):
                    computed = engine.build_feature_views(pending_contexts)
                    if set(computed) != set(pending_contexts):
                        raise ValueError("Superset evaluation changed the exact pending view set")
                else:
                    # Deliberate legacy synthetic fixtures, never the formal runner.
                    computed = {view:engine.build_features(value["query_groups"], mask=value["mask"], context_name=view)
                                if value["query_groups"] else {} for view,value in pending_contexts.items()}
            else:
                computed = {}
            # No more CPU work follows this fold's complete multi-view build.
            # Close before publishing producer receipts, including initializer
            # receipts from workers that did not receive an individual task.
            if hasattr(engine,"close"):
                engine.close()
            producer_execution = engine.execution_report() if hasattr(engine,"execution_report") else None
            for view, selected, path, context_binding, records,adoption,original_saved in entries:
                if records is None:
                    records = computed[view]
                    if set(records) != {c.query_id for c in selected}:
                        raise ValueError("Feature generation dropped an actual query")
                    document = {"binding":context_binding,"query_ids":[c.query_id for c in selected],
                        "features":records,"features_sha256":_digest(records),"raw_structural_data_private":True,
                        "actual_cuda_evidence":engine.runtime_cuda_verified,"complete_network_context":True,
                        "execution_profiles":engine.profiles}
                    if producer_execution is not None:
                        document.update(parallel_execution=producer_execution,
                            parallel_execution_source_binding=implementations,
                            parallel_execution_sha256=_digest(producer_execution))
                    _write(path,document)
                elif adoption is not None and not path.exists():
                    # Preserve the original feature/worker source. This wrapper
                    # records a proven unchanged context, not new execution.
                    document = {**original_saved,"binding":context_binding,
                        "feature_producer_source_binding":adoption["original_source_binding"],
                        "source11_context_adoption":adoption}
                    _write(path,document)
                for start in range(0,len(selected),batch_size):
                    batch = selected[start:start+batch_size]
                    for case in batch:
                        all_features[(case.query_id,view)] = records[case.query_id]
                    print(json.dumps({"event":"stage4_evaluation_features","fold":fold,"view":view,
                        "completed_molecules":min(start+len(batch),len(selected)),"context_molecules":len(selected)}),flush=True)
            engine_report = {"fold":fold,"actual_cuda":engine.runtime_cuda_verified,
                "profiles":engine.profiles,"catalog":engine.catalog.report(),
                "training_membership_context":engine.training_membership_context.source_binding() if isinstance(getattr(engine,"training_membership_context",None),TrainingMembershipContext) else {"synthetic_fixture":True}}
        finally:
            if hasattr(engine,"close"):
                engine.close()
        if hasattr(engine,"execution_report"):
            engine_report["parallel_execution"] = engine.execution_report()
        engine_reports.append(engine_report)
    rankers, expanded_training = {}, []
    if not features_only:
        for case in cases:
            record = all_features[(case.query_id, EXPANDED)]
            if record["candidates"]:
                expanded_training.append(training_query(record, truth_key=case.truth_key, query_id=case.query_id,
                    molecule_key=case.truth_key, fold=case.fold, base_model_provenance=base_proofs[case.fold]))
        if {row["fold"] for row in expanded_training} != set(range(5)):
            raise ValueError("Reranker crossfit requires nonempty training groups from all five folds")
        for fold in range(5):
            model = fit_fold_ranker(expanded_training, fold, evaluation_mode="exploratory_level2_crossfit",
                params=ranker_params, num_boost_round=num_boost_round)
            model.save(private / "rankers" / f"fold_{fold}"); rankers[fold] = model
        production = fit_production_ranker(expanded_training, params=ranker_params, num_boost_round=num_boost_round)
        production.save(output / "production_ranker")
    full_pool_available = all("diagnostic_full_pool" in record and all(method in record["diagnostic_full_pool"].get("rankings",{})
        for method in FULL_POOL_ABLATIONS) for record in all_features.values())
    methods = tuple(method for method in ABLATIONS if (method != "lgbm_exploratory" or not features_only)
        and (method not in FULL_POOL_ABLATIONS or full_pool_available))
    rows = []
    for case in cases:
        for view in [EXPANDED] + (list(masks) if case.natural_product else []):
            record = all_features[(case.query_id, view)]
            for method in methods:
                ranked = rankers[case.fold].rank(record) if method == "lgbm_exploratory" else _rank(record, method)
                rank = _rank_number(ranked, case.truth_key)
                rows.append({"query_id": case.query_id, "fold": case.fold, "view": view, "method": method,
                    "novelty_class": case.novelty_class, "is_natural_product_example": case.natural_product,
                    "rank": rank, "rr": 1./rank if rank else 0.})
    _write(private / "rankings.json", rows)
    key_path = private / "oof_hmac_key"
    if not key_path.exists(): key_path.write_bytes(secrets.token_bytes(32)); key_path.chmod(0o600)
    key = key_path.read_bytes()
    columns = ["query_id_hash", "fold", "view", "method", "novelty_class", "is_natural_product_example", "rank", "rr"]
    with (output / "anonymous_oof.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n"); writer.writeheader()
        for row in rows:
            writer.writerow({"query_id_hash": hmac.new(key, row["query_id"].encode(), hashlib.sha256).hexdigest(),
                **{k:v for k,v in row.items() if k != "query_id"}})
    full = not development and all(r["actual_cuda"] for r in engine_reports) and not features_only
    summary = {"status": "STAGE4_OUTER_OOF_EVALUATED" if full else "STAGE4_DEVELOPMENT_OR_FEATURES_ONLY_EVALUATION",
        "full_five_fold_cv_completed": full, "strict_base_model_fold_exclusions_required": True,
        "strict_nested_fusion_completed": False, "level2_crossfit_unbiased": False,
        "lgbm_evaluation_mode": "exploratory_level2_crossfit" if rankers else None, "caveat": CROSSFIT_CAVEAT,
        "truth_candidate_injection": False, "validation_molecules": len(cases), "natural_product_molecules": len(np_cases),
        "np_mask_population":mask_population_binding,
        "feature_contract": dataset_feature_contract(), "candidate_scope": "expanded catalogue and independently generated structures",
        "ablation_pool_scope":{method:("full catalogue mass pool before top150" if "catalog_mass_pool" in method else
            "full augmented pool before top150; generation may use other channels" if method in FULL_POOL_ABLATIONS else
            "shared multichannel top150 shortlist") for method in methods},
        "full_pool_diagnostics_available":full_pool_available,
        "historical_baseline_comparability":"Requires identical query IDs/folds, truth identity, candidate release, mass hypotheses/ppm, masks and fingerprint score definition; shared-top150 fingerprint scores are not full-pool fingerprint validation",
        "ranker_training_population": "expanded OOF only; NP masked views are evaluation, not duplicate training groups",
        "expanded": summarize_rankings(rows), "np_views": {}, "execution": engine_reports,
        "elapsed_seconds": time.monotonic()-started, "input_binding": binding,
        "inference_implementations": implementations,
        "feature_algorithm_config": feature_algorithm_config,
        "feature_algorithm_config_sha256": _digest(feature_algorithm_config),
        "feature_caches_private": True, "feature_cache_mode": "atomic_complete_contexts_global_network",
        "ranker_production_fitted": bool(rankers)}
    if np_cases:
        for method in methods:
            values = [r for r in rows if r["view"] != EXPANDED and r["method"] == method]
            summary["np_views"][method] = summarize_np_views(values,
                expected_queries=[c.query_id for c in np_cases], expected_molecules=expected_np,
                require_all_folds=not development)
    _write(output / "evaluation_summary.json", summary)
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("method", "view", "stratum", "molecules", "mrr_at_25", "recall_at_1", "recall_at_25"), lineterminator="\n")
        writer.writeheader()
        for method, values in summary["expanded"].items():
            writer.writerow({"method": method, "view": EXPANDED, "stratum": "all", **{k:v for k,v in values.items() if k not in {"by_fold","by_class"}}})
            for category in ("by_fold", "by_class"):
                for label, metrics in values[category].items():
                    writer.writerow({"method":method,"view":EXPANDED,"stratum":category+":"+label,**metrics})
        for method, values in summary["np_views"].items():
            for view, metrics in values["views"].items():
                writer.writerow({"method":method,"view":view,"stratum":"all",**{k:v for k,v in metrics.items() if k!="by_fold"}})
            writer.writerow({"method":method,"view":"NP_WEIGHTED_USER_HYPOTHESIS","stratum":"all",
                "molecules":len(np_cases),"mrr_at_25":values["realistic_np_mrr_at_25"],
                "recall_at_1":values["realistic_np_recall_at_1"],"recall_at_25":values["realistic_np_recall_at_25"]})
    if full:
        ranker_manifest = json.loads((output / "production_ranker/manifest.json").read_text())
        np_result = summary["np_views"]["lgbm_exploratory"]
        overall = summary["expanded"]["lgbm_exploratory"]
        catalogue_hashes = {r["catalog"]["catalog_manifest_sha256"] for r in engine_reports}
        embedding_hashes = {r["catalog"]["embedding_manifest_sha256"] for r in engine_reports}
        if len(catalogue_hashes) != 1 or len(embedding_hashes) != 1:
            raise ValueError("CV folds used different candidate/embedding catalogue releases")
        evidence = {"format": "casmi26-stage4-release-evidence-v1", "status": "STAGE4_FIVE_FOLD_EVALUATED",
            "full_five_fold_cv_completed": True, "synthetic": False,
            "candidate_db_manifest_sha256": next(iter(catalogue_hashes)),
            "embedding_manifest_sha256": next(iter(embedding_hashes)),
            "nn_checkpoint_sha256_by_fold": {str(f): base_proofs[f]["retriever"]["checkpoint_sha256"] for f in range(5)},
            "formula_checkpoint_sha256_by_fold": {str(f): base_proofs[f]["formula"]["checkpoint_sha256"] for f in range(5)},
            "expanded_cv": {"overall": {k:v for k,v in overall.items() if k not in {"by_fold", "by_class"}},
                "by_fold": overall["by_fold"], "by_class": overall["by_class"]},
            "np_views": {"np_class1": np_result["views"]["NP_CLASS_1"], "np_class2": np_result["views"]["NP_CLASS_2"],
                "np_class3": np_result["views"]["NP_CLASS_3"], "realistic_np_mrr_at_25": np_result["realistic_np_mrr_at_25"],
                "weights": np_result["weights"], "weights_origin": np_result["weights_origin"]},
            "ranker": {name: ranker_manifest[name] for name in ("model_sha256", "metadata_sha256", "feature_schema_sha256")},
            "evaluation_mode": "exploratory_level2_crossfit", "strict_nested": False, "level2_crossfit_unbiased": False,
            "feature_algorithm_config": feature_algorithm_config,
            "feature_algorithm_config_sha256": _digest(feature_algorithm_config),
            "source_evaluation_summary_sha256": sha256(output / "evaluation_summary.json")}
        _write(output / "release_evidence.json", evidence)
    return summary


class ManifestEvaluationRunner:
    """Actual file-backed fold models and one-pass observed-query loading."""
    def __init__(self, specification, base_directory, *, output, device="cuda", development=False,
                 allow_smoke_checkpoints=False):
        from src.retrieval.spectral_library import SpectrumLibrary
        from src.retrieval.stage4_catalog import OnceSHA256Verifier
        self.spec, self.base, self.output = dict(specification), Path(base_directory), Path(output)
        self.device, self.development, self.verifier = device, development, OnceSHA256Verifier()
        self.allow_smoke_checkpoints = bool(allow_smoke_checkpoints)
        if self.allow_smoke_checkpoints and not development:
            raise ValueError("Smoke checkpoints are permitted only for explicit development features")
        if not self.spec.get("identity_cache") or re.fullmatch(r"[0-9a-f]{64}",str(self.spec.get("identity_cache_manifest_sha256","")))is None:
            raise ValueError("Evaluation membership requires identity_cache and its actual manifest SHA-256 pin")
        self.raw, self.metadata, self.cv = (self.path(self.spec[k]) for k in ("raw_train", "metadata", "cv_root"))
        self.raw_sha, self.metadata_sha = sha256(self.raw), sha256(self.metadata)
        self.library = SpectrumLibrary(self.path(self.spec["stage2_index"]))
        self.fold_rows = {int(row["fold"]): row for row in self.spec["folds"]}
        if len(self.fold_rows) != len(self.spec["folds"]) or not set(self.fold_rows) <= set(range(5)):
            raise ValueError("Distinct declared folds 0..4 are required")
        from src.pipeline.stage3_evaluation import VerifiedEvaluationIdentityCache
        self.identity_cache=VerifiedEvaluationIdentityCache(self.path(self.spec["identity_cache"]),self.metadata)
        identity_proof=self.identity_cache.report()
        if (identity_proof["identity_cache_manifest_sha256"]!=self.spec["identity_cache_manifest_sha256"]
                or identity_proof["metadata_sha256"]!=self.metadata_sha
                or self.library.manifest.get("inputs",{}).get("clean_meta",{}).get("sha256")!=self.metadata_sha):
            raise ValueError("Training membership identity/index sources differ from actual clean metadata")
        self._membership_frame,self._reference_official_keys,self._model_reports=None,None,{}
        self._cases, self.base_masks = None, {}

    def training_membership_context(self,fold,nn_proof):
        import polars as pl
        if self._membership_frame is None:
            self._membership_frame=_clean_official_metadata(self.metadata,self.identity_cache,identity_cache_dir=self.path(self.spec["identity_cache"]))
            references=self.library.metadata.select("row_id","normalized_smiles").with_row_index("_reference_order")
            joined=references.join(self._membership_frame.select("row_id","normalized_smiles","official_key"),on="row_id",how="left",
                maintain_order="left",suffix="_source",validate="1:1").sort("_reference_order")
            if joined["official_key"].null_count() or joined.filter(pl.col("normalized_smiles")!=pl.col("normalized_smiles_source")).height:
                raise ValueError("Actual index row IDs/serialized structures differ from verified source metadata")
            self._reference_official_keys=np.asarray(joined["official_key"].to_list(),dtype="S14")
        path=self.cv/f"fold_{fold}/train_indices.parquet"
        if sha256(path)!=nn_proof["train_indices_sha256"]:
            raise ValueError("Membership rows differ from the actual audited NN checkpoint")
        keys,pool_binding=_audited_training_keys(self._membership_frame,path,self._model_reports[(fold,"retriever")],expected_fold=fold)
        proof=self.identity_cache.report()
        return TrainingMembershipContext(keys,self._reference_official_keys,provenance={"scope":"cv_fold","fold":fold,
            "metadata_sha256":self.metadata_sha,"identity_cache_manifest_sha256":proof["identity_cache_manifest_sha256"],
            "identity_records_sha256":proof["identities_sha256"],"nn_checkpoint_sha256":nn_proof["checkpoint_sha256"],
            "training_audit_sha256":nn_proof["training_audit_sha256"],
            "reference_indices_sha256":sha256(self.cv/f"fold_{fold}/reference_indices.parquet"),**pool_binding})

    def path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.base / path

    def _identity(self, smiles):
        key = self.identity_cache.official_key(smiles) if self.identity_cache else canonicalize_smiles_to_ik14(smiles)
        if not key: raise ValueError("Scoring truth/alias has no official identity")
        return key

    def queries(self):
        import polars as pl
        from src.pipeline.stage3_evaluation import load_query_groups, query_np_flags
        if self._cases is not None: return self._cases
        manifests, truths, mappings = [], {}, {}
        for fold in sorted(self.fold_rows):
            path = self.cv / f"fold_{fold}"
            manifest = pl.read_parquet(path / "query_indices.parquet")
            truth = pl.read_parquet(path / "ground_truth.parquet").to_dicts()
            by_id = {row["molecule_id"]: row for row in truth}
            if len(by_id) != len(truth) or set(by_id) != set(manifest["molecule_id"]):
                raise ValueError("Actual query and scoring molecule sets differ")
            mapping = {query: f"{fold}:{query}" for query in by_id}
            manifests.append(manifest.with_columns(pl.col("molecule_id").replace_strict(mapping).alias("molecule_id")))
            truths[fold], mappings[fold] = truth, mapping
        combined = pl.concat(manifests, how="vertical_relaxed")
        groups, np_flags = load_query_groups(self.raw, combined), query_np_flags(self.metadata, combined)
        legacy = {row["tautomer_inchikey14"] for rows in truths.values() for row in rows}
        aliases = {key: {key} for key in legacy}
        schema = pl.read_parquet_schema(self.metadata)
        if {"tautomer_inchikey14", "normalized_smiles"} <= set(schema):
            frame = pl.scan_parquet(self.metadata).filter(pl.col("tautomer_inchikey14").is_in(list(legacy))).select(
                "tautomer_inchikey14", "normalized_smiles").unique().collect()
            for row in frame.iter_rows(named=True): aliases[row["tautomer_inchikey14"]].add(self._identity(row["normalized_smiles"]))
        cases = []
        for fold, rows in truths.items():
            for row in rows:
                query = row["molecule_id"]; token = mappings[fold][query]
                key = self._identity(row.get("normalized_smiles", row.get("smiles")))
                accepted_aliases = tuple(sorted(aliases[row["tautomer_inchikey14"]] | {key}))
                cases.append(EvaluationQuery(token, fold, tuple(groups[token]), key,
                    int(row["novelty_class"]), bool(np_flags[token]), accepted_aliases))
            forbidden = pl.read_parquet(self.cv / f"fold_{fold}/forbidden_candidate_keys.parquet")["tautomer_inchikey14"].to_list()
            self.base_masks[fold] = {value for key in forbidden for value in aliases.get(key, {key})}
        self._cases = cases
        return cases

    def _model_proof(self, fold, kind):
        from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
        row = self.fold_rows[fold]
        checkpoint = self.path(row[kind + "_checkpoint"])
        report = json.loads(self.path(row[kind + "_report"]).read_text())
        if report.get("checkpoint_sha256") != sha256(checkpoint):
            raise ValueError("Model report bytes differ from the actual checkpoint")
        if self.allow_smoke_checkpoints:
            if report.get("optimizer_steps", 0) < 1 or not str(report.get("kind", "")).startswith("stage4_"):
                raise ValueError("Development requires an actual bound Stage4 training step, not untrained weights")
        elif report.get("formal_training_completed") is not True:
            raise ValueError("Model report does not prove a completed matching checkpoint")
        if not self.allow_smoke_checkpoints and kind == "retriever":
            epochs = report.get("complete_molecule_epochs", {})
            if report.get("kind") != "stage4_retriever_training_completed" or not 6 <= epochs.get("pretrain", 0) <= 8 or epochs.get("domain_finetune", 0) < 3:
                raise ValueError("Stage4 retrieval evaluation requires actual complete molecular epochs")
        elif not self.allow_smoke_checkpoints and kind == "formula" and (report.get("stage4_training_version") != "casmi26-stage4-formula-complete-epochs-v1" or report.get("completed_molecular_epochs", 0) < 5):
            raise ValueError("Stage4 FormulaNet evaluation requires five actual complete molecular epochs")
        audit = row.get(kind + "_audit", row.get("training_audit") if kind == "retriever" else row.get("formula_training_audit"))
        if audit is None: raise ValueError("Every evaluated model needs its actual training-audit file")
        cache = self.spec.get("observed_cache_manifest")
        proof = validate_checkpoint_provenance(checkpoint, self.path(audit), cv_root=self.cv, excluded_folds=[fold],
            metadata_path=self.metadata, raw_train_path=self.raw, known_metadata_sha256=self.metadata_sha,
            known_raw_sha256=self.raw_sha, observed_cache_manifest_path=self.path(cache) if cache else None)
        binding = report.get("training_provenance")
        if not isinstance(binding, dict) or not binding or any(k in proof and proof[k] != v for k,v in binding.items()):
            raise ValueError("Epoch report training provenance differs from validated checkpoint")
        self._model_reports[(fold,kind)]=report
        return checkpoint, {**binding, **proof}

    def engine(self, fold):
        from src.pipeline.stage3_evaluation import RetrieverPredictor
        from src.pipeline.stage3_formula import FormulaPredictor
        from src.retrieval.stage4_catalog import Stage4Catalog
        from src.inference.stage4_runtime import BatchedStage4Retriever
        from src.denovo.virtual_np_expansion import NaturalProductSeedIndex, VirtualNPExpander
        from src.pipeline.stage4_parallel import DeterministicVirtualNPExpander
        from src.reranker.metfrag_shield import MetFragShield, AsymmetricPPMModel
        if self._cases is None: self.queries()
        checkpoint, nn = self._model_proof(fold, "retriever")
        formula_path, cf = self._model_proof(fold, "formula")
        overlay = _mass_overlay_spec(self.spec)
        catalog = Stage4Catalog(self.path(self.spec["catalog_root"]), self.path(self.spec["embedding_root"]),
            {fold: nn["checkpoint_sha256"]}, usage="cv", query_fold=fold, verifier=self.verifier,
            denied_catalog_keys=self.base_masks[fold],
            mass_overlay=self.path(overlay["mass_overlay"]) if overlay["mass_overlay"] is not None else None,
            mass_overlay_sha256=overlay["mass_overlay_sha256"])
        if self.allow_smoke_checkpoints:
            import torch
            from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, MolecularGraphEncoder, GRAPH_FEATURE_SCHEMA_VERSION
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if payload.get("graph_feature_schema") != GRAPH_FEATURE_SCHEMA_VERSION or payload.get("training_provenance") != {k:nn[k] for k in payload.get("training_provenance", {})}:
                raise ValueError("Development checkpoint architecture/source binding differs")
            config = payload["config"]
            spectrum = HierarchicalSpectrumEncoder(d_model=config.get("d_model",512),num_layers=config.get("spectrum_layers",6))
            molecular = MolecularGraphEncoder()
            spectrum.load_state_dict(payload["spectrum"],strict=True); molecular.load_state_dict(payload["molecular"],strict=True)
            predictor = RetrieverPredictor(spectrum.to(self.device).float(),molecular.to(self.device).float(),device=self.device,provenance=nn)
        else:
            predictor = RetrieverPredictor.from_checkpoint(checkpoint, provenance=nn, device=self.device)
        formula = FormulaPredictor.from_checkpoint(formula_path, provenance=cf, device=self.device,
            require_formal=not self.allow_smoke_checkpoints)
        options = self.spec.get("options", {})
        retriever = BatchedStage4Retriever(catalog, {fold: predictor}, device=self.device,
            query_batch_size=int(options.get("query_batch_size", 32)),
            candidate_batch_size=int(options.get("candidate_batch_size", 4096)),
            pos_weight=20., temperature=float(options.get("fingerprint_temperature", 1.)))
        adapter = _SeedCatalogueAdapter(catalog)
        virtual = DeterministicVirtualNPExpander(VirtualNPExpander(adapter.seed_index(), adapter,
            include_composed=bool(options.get("virtual_include_composed", False)))) if options.get("enable_virtual_np", True) else None
        reference_ids = __import__('polars').read_parquet(self.cv / f"fold_{fold}/reference_indices.parquet")["row_id"].to_numpy()
        proofs = {"retriever": nn, "formula": cf}
        ppm = None
        if self.fold_rows[fold].get("ppm_model"):
            ppm = AsymmetricPPMModel.from_report(json.loads(self.path(self.fold_rows[fold]["ppm_model"]).read_text()),
                expected_training_manifest_sha256=nn["train_indices_sha256"], required_excluded_folds=[fold])
            proofs["ppm_calibrator"] = {**ppm.report(), "excluded_training_folds": list(ppm.excluded_folds)}
        stage2_config = self.spec.get("fixed_stage2_config")
        membership_context=self.training_membership_context(fold,nn)
        actual_reference_mask=membership_context.masked_reference_rows(self.library.prepare_reference_mask(reference_ids),
            self.library.metadata["tautomer_inchikey14"].to_numpy(),self.base_masks[fold])
        membership_context.provenance.update(base_class3_reference_denials_sha256=_digest(sorted(self.base_masks[fold])),
            baseline_actual_reference_rows=int(actual_reference_mask.sum()),
            baseline_reference_protocol="original fold row mask plus existing Class3 legacy/verified official alias exclusions")
        execution_options = self.spec.get("execution_options",{"chemistry_workers":20,"chemistry_parallel_backend":"spawn"})
        compatibility = _load_cache_compatibility(execution_options,base_directory=self.base)
        cache_root = self.path(execution_options["cache_directory"]) if execution_options.get("cache_directory") else self.output / "private_query_cache"
        learned_root = self.path(execution_options["score_cache_directory"]) if execution_options.get("score_cache_directory") else cache_root / "learned"
        engine = Stage4FeatureEngine(catalog=catalog, retriever=retriever, formula=formula, library=self.library,
            reference_mask=actual_reference_mask, base_model_provenance=proofs,
            fold=fold, virtual_expander=virtual, shield=MetFragShield() if options.get("enable_metfrag", True) else None,
            ppm_model=ppm, stage2_config=stage2_config, options=options,training_membership_context=membership_context,
            execution_options=execution_options,cache_directory=cache_root,
            score_cache_directory=learned_root / f"fold_{fold}",cache_compatibility=compatibility)
        engine.base_catalog_denials = self.base_masks[fold]
        return engine

    def run(self, *, folds=None, limit_per_fold=None, features_only=False):
        if self.allow_smoke_checkpoints and not features_only:
            raise ValueError("Smoke checkpoints cannot train/export rankers or formal CV")
        cases = self.queries()
        selected_folds = set(self.fold_rows) if folds is None else set(folds)
        if not selected_folds <= set(self.fold_rows): raise ValueError("A requested fold lacks model declarations")
        if (selected_folds != set(range(5)) or limit_per_fold is not None) and not self.development:
            raise ValueError("Partial evaluation requires explicit --development")
        selected = []
        for fold in sorted(selected_folds):
            items = [c for c in cases if c.fold == fold]
            selected.extend(items if limit_per_fold is None else items[:limit_per_fold])
        binding = {"manifest": _digest(self.spec), "raw_train_sha256": self.raw_sha,
            "metadata_sha256": self.metadata_sha, "driver_source_sha256": sha256(__file__),
            "query_count": len(selected), "original_folds_unchanged": True}
        feature_specification = {k:v for k,v in self.spec.items() if k not in {"ranker_params","ranker_rounds","execution_options"}}
        overlay = _mass_overlay_spec(feature_specification)
        if overlay["mass_overlay"] is not None:
            feature_specification.pop("mass_overlay",None)
            feature_specification["mass_overlay_sha256"] = overlay["mass_overlay_sha256"]
            if isinstance(feature_specification.get("candidate_catalog"),dict):
                feature_specification["candidate_catalog"] = {k:v for k,v in feature_specification["candidate_catalog"].items()
                    if k not in {"mass_overlay","mass_overlay_sha256"}}
                if not feature_specification["candidate_catalog"]:
                    feature_specification.pop("candidate_catalog")
        if "options" in feature_specification:
            feature_specification["options"] = {k:v for k,v in feature_specification["options"].items()
                if k not in {"chemistry_workers","chemistry_parallel_backend","cache_directory","score_cache_directory"}}
        binding["feature_binding"] = {"raw_train_sha256":self.raw_sha,"metadata_sha256":self.metadata_sha,
            "feature_specification":feature_specification}
        return evaluate_cases(selected, self.engine, self.output, development=self.development,
            expected_molecules=len(selected) if self.development else 1250,
            expected_np=sum(c.natural_product for c in selected) if self.development else 250,
            features_only=features_only, batch_size=int(self.spec.get("options", {}).get("query_batch_size", 32)),
            ranker_params=self.spec.get("ranker_params"), num_boost_round=int(self.spec.get("ranker_rounds", 300)), binding=binding,
            np_mask_queries=[NaturalProductQuery(c.query_id,c.fold,c.truth_key,c.alias_keys) for c in cases if c.natural_product])


def predict_stage4(test_path, output_path, *, engine, ranker, expected_molecules=None, require_cuda=True):
    """Production callable for the offline bundle; every current molecule runs.

    The bundle constructs the source-bound five-fold engine/ranker and supplies
    its fresh-process/Python/module-origin proof separately. There is no public
    placeholder shortcut, sample CSV, truth mask, or fixed 400-ID assumption.
    """
    import polars as pl
    import pyarrow.parquet as pq
    from src.pipeline.stage2 import OBSERVED_COLUMNS
    from src.inference.submission import write_submission
    if engine.fold is not None or set(engine.retriever.predictors) != set(range(5)):
        raise ValueError("Production prediction requires the full five-fold engine")
    started = time.monotonic()
    columns = [name for name in OBSERVED_COLUMNS if name in pq.read_schema(test_path).names]
    frame = pl.read_parquet(test_path, columns=columns)
    if frame.is_empty() or frame.schema.get("molecule_id") != pl.String or frame["molecule_id"].null_count():
        raise ValueError("Current test requires nonempty string molecule IDs")
    groups = {key[0]: value.to_dicts() for key, value in frame.partition_by("molecule_id", as_dict=True, maintain_order=True).items()}
    if expected_molecules is not None and len(groups) != expected_molecules:
        raise ValueError("Current test size differs from the requested rehearsal")
    features = engine.build_features(groups, mask=NaturalProductMask("TEST", frozenset(), frozenset(), frozenset()), context_name="TEST")
    predictions = []
    for query in groups:
        candidates = ranker.rank(features[query], top_k=25)
        if not candidates: raise ValueError("Full inference produced no legal candidates; no fallback CSV is substituted")
        predictions.append({"molecule_id": query, "smiles": ";".join(row["smiles"] for row in candidates)})
    validation = write_submission(pl.DataFrame(predictions), list(groups), output_path)
    if require_cuda and not engine.runtime_cuda_verified:
        raise ValueError("No actual CUDA scoring evidence was produced")
    report = {"status": "STAGE4_FULL_INFERENCE_COMPLETED" if require_cuda else "STAGE4_DEVELOPMENT_INFERENCE",
        "model_scope": "5fold_ensemble", "test_molecules": len(groups), "test_spectra": frame.height,
        "actual_inference_molecules": len(groups), "fallback_molecules": 0,
        "all_current_test_molecules_inferred": True, "public_commit_shortcut_used": False,
        "submission_validation": validation, "elapsed_seconds": time.monotonic()-started,
        "actual_cuda_scoring_verified": engine.runtime_cuda_verified,
        "feature_contract": dataset_feature_contract(), "runtime_profiles": engine.profiles,
        "parallel_execution":engine.execution_report() if hasattr(engine,"execution_report") else {"synthetic_fixture":True},
        "feature_algorithm_config": engine.feature_algorithm_config() if hasattr(engine,"feature_algorithm_config") else {"synthetic_fixture_unbound":True},
        "catalogue": engine.catalog.report(), "kaggle_submitted": False}
    if isinstance(getattr(engine,"training_membership_context",None),TrainingMembershipContext):
        report["training_membership_context"]=engine.training_membership_context.source_binding()
    formula_results = getattr(engine,"formula_results_by_query",{})
    if formula_results:
        statuses, successes = {}, {}
        for query in groups:
            value = formula_results[query];status=value.get('status','missing')
            statuses[status]=statuses.get(status,0)+1
            models=value.get('diagnostics',{}).get('model_statuses',[])
            if models: successes[str(sum(s=='ok' for s in models))]=successes.get(str(sum(s=='ok' for s in models)),0)+1
        report.update(formula_status_counts=statuses,formula_ensemble_successful_models_distribution=successes)
    _write(Path(output_path).with_name("stage4_offline_inference_report.json"), report)
    return report
