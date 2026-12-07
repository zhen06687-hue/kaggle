"""Stage4 row-indexed, batched scoring without catalogue chemistry replay.

Library candidates carry an explicit, identity-bound integer row ID. Only new
external structures invoke mechanical graph preparation; each unique serialized
external structure is prepared once per call, then reused by all fold models.
This module does not fit calibration, choose ranking weights, or claim timings
from a small sample establish a full400 wall-time measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import inspect
import math
from pathlib import Path
import time
from collections.abc import Mapping

import numpy as np

from src.retrieval.stage4_catalog import EMBEDDING_DIM, FINGERPRINT_BITS, FINGERPRINT_BYTES

CHANNELS = ("cosine", "fp_logodds", "fp_loglikelihood", "fp_soft_tanimoto", "fp_soft_cosine")
DYNAMIC_ORIGINS = frozenset({"external", "virtual_np", "stage2_analog", "test_network",
    "generated_from_allowed_reference_parent", "external_training_structure"})


@dataclass(frozen=True)
class IndexedCandidate:
    key: str
    catalog_row_id: int | None = None
    smiles: str | None = None
    exact_mass: float | None = None
    origin: str = "catalog"
    parent_key: str | None = None


def _get(candidate, field, default=None):
    return candidate.get(field, default) if isinstance(candidate, Mapping) else getattr(candidate, field, default)


def _default_graphs(smiles):
    # Lazy import: an all-library request never invokes this molecular helper.
    from src.models.jestr_mist_retriever import _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION
    return [_immutable_molecular_features(text, False, True, GRAPH_FEATURE_SCHEMA_VERSION) for text in smiles]


def _default_collate(groups, device):
    from src.pipeline.stage3_gpu_scoring import collate_retriever_groups
    return collate_retriever_groups(groups, device=device)


def _module_contract(module):
    import torch
    if module.training or any(t.is_floating_point() and t.dtype != torch.float32
                              for t in [*module.parameters(), *module.buffers()]):
        raise ValueError("Stage4 scoring requires eval-mode FP32 model parameters")


def fingerprint_score_matrices(logits, targets, *, pos_weight=20.0, temperature=1.0):
    """Five-fold-compatible calibrated fingerprint channels (all Torch matrices).

    Weighted BCE shifts optimal logits by log(pos_weight). Remove that known
    offset before applying a held-out temperature. Log-odds is a raw dot product;
    Bernoulli loglikelihood is a mean over bits. No calibration is fitted here.
    """
    import torch
    if (not math.isfinite(pos_weight) or pos_weight <= 0
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Fingerprint calibration parameters must be finite positive")
    if logits.ndim != 2 or targets.ndim != 2 or logits.shape[1] != targets.shape[1] or logits.shape[1] < 1:
        raise ValueError("Fingerprint matrices have incompatible bit dimensions")
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all() or not torch.all((targets == 0) | (targets == 1)):
        raise ValueError("Fingerprint logits must be finite and mechanical targets binary")
    calibrated = (logits.float() - math.log(pos_weight)) / temperature
    target = targets.float()
    probability = calibrated.sigmoid()
    overlap = probability @ target.T
    odds = calibrated @ target.T
    likelihood = (odds + torch.nn.functional.logsigmoid(-calibrated).sum(-1, keepdim=True)) / logits.shape[1]
    tanimoto = overlap / (probability.sum(-1, keepdim=True) + target.sum(-1)[None, :] - overlap).clamp_min(1e-12)
    denominator = torch.linalg.vector_norm(probability, dim=-1, keepdim=True) * torch.linalg.vector_norm(target, dim=-1)[None, :]
    cosine = overlap / denominator.clamp_min(1e-12)
    return {"fp_logodds": odds, "fp_loglikelihood": likelihood,
            "fp_soft_tanimoto": tanimoto, "fp_soft_cosine": cosine}


class BatchedStage4Retriever:
    def __init__(self, catalog, predictors_by_fold, *, device="cuda", query_batch_size=32,
                 candidate_batch_size=4096, pos_weight=20.0, temperature=1.0,
                 graph_builder=None, collate=None, mechanical_cache=None, score_cache=None):
        import torch
        for value in (query_batch_size, candidate_batch_size):
            if type(value) is not int or value < 1:
                raise ValueError("Runtime batch limits must be positive integers")
        self.catalog, self.predictors = catalog, dict(predictors_by_fold)
        if set(self.predictors) != set(catalog.checkpoint_sha256_by_fold):
            raise ValueError("Predictors and bound independent fold indices must match exactly")
        # Fix reduction order independently of JSON/dict insertion order.
        self.predictors = {fold: self.predictors[fold] for fold in sorted(self.predictors)}
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("A real CUDA device is required; no silent CPU fallback")
        if (not math.isfinite(pos_weight) or pos_weight <= 0
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("Fingerprint calibration must be finite positive")
        for fold, predictor in self.predictors.items():
            proof = predictor.provenance
            if proof.get("checkpoint_sha256") != catalog.checkpoint_sha256_by_fold[fold]:
                raise ValueError("Predictor/index checkpoint binding mismatch")
            if catalog.usage == "cv" and catalog.query_fold not in proof.get("excluded_training_folds", []):
                raise ValueError("CV scoring predictor did not exclude the actual query fold")
            predictor_device = torch.device(predictor.device)
            if predictor_device.type == "cuda" and predictor_device.index is None:
                predictor_device = torch.device("cuda", torch.cuda.current_device())
            scoring_device = self.device
            if scoring_device.type == "cuda" and scoring_device.index is None:
                scoring_device = torch.device("cuda", torch.cuda.current_device())
            if predictor_device != scoring_device:
                raise ValueError("Predictor device differs from explicit scoring device")
            _module_contract(predictor.spectrum)
            _module_contract(predictor.molecular)
        self.query_batch_size, self.candidate_batch_size = query_batch_size, candidate_batch_size
        self.pos_weight, self.temperature = pos_weight, temperature
        self.graph_builder, self.collate = graph_builder or _default_graphs, collate or _default_collate
        self._custom_graph_builder = graph_builder is not None
        self.mechanical_cache, self.score_cache = None, None
        self._query_state_cache, self._molecular_vector_cache = {}, OrderedDict()
        self._molecular_vector_cache_limit = 163840
        self._seen_external_keys = {}
        self._source11_cache_compatibility = None
        self.set_caches(mechanical_cache=mechanical_cache, score_cache=score_cache)
        self.last_profile = None

    def set_caches(self, *, mechanical_cache=None, score_cache=None):
        """Use working-directory caches; never reinterpret eligibility or rows."""
        if mechanical_cache is not None and self._custom_graph_builder:
            raise ValueError("An explicit graph builder cannot bypass the mechanical cache binding")
        if mechanical_cache is not None and not callable(getattr(mechanical_cache, "get_many", None)):
            raise TypeError("Expected the exact immutable mechanical graph cache")
        if score_cache is not None and not all(callable(getattr(score_cache, name, None)) for name in ("bind", "get", "get_with_origin", "put_many")):
            raise TypeError("Expected a model-bound query/candidate score cache")
        self.mechanical_cache, self.score_cache = mechanical_cache, score_cache
        return self

    def configure_source11_cache_compatibility(self, compatibility):
        """Opt in only to the audited, model-input-preserving Source11 repair."""
        from src.inference.stage4_mechanical_cache import (
            SOURCE11_BINDING_SHA256, SOURCE11_RUNTIME_SHA256,
            SOURCE11_SCORE_CACHE_SHA256, _digest)
        source = compatibility.get("source_binding") if isinstance(compatibility, dict) else None
        overlay = getattr(self.catalog, "mass_overlay", None)
        proof = getattr(overlay, "producer_proof", None)
        if (not isinstance(source, dict) or _digest(source) != SOURCE11_BINDING_SHA256
                or source.get("inference/stage4_runtime.py") != SOURCE11_RUNTIME_SHA256
                or source.get("inference/stage4_mechanical_cache.py") != SOURCE11_SCORE_CACHE_SHA256
                or self.catalog.usage != "cv" or not isinstance(proof, dict)
                or proof.get("fingerprint_policy") != "frozen_model_mechanics_retained_v1"
                or proof.get("all_base_vectors_retained") is not True
                or proof.get("native_fingerprint_equal_index_rows") != len(overlay.row_ids)
                or proof.get("graph_components_equal_original_producer_rows") != len(overlay.row_ids)
                or getattr(overlay, "embedding_patches", None) != {}
                or proof.get("base_embedding_manifest_sha256") != self.catalog.embedding_manifest_sha256
                or compatibility.get("catalog_manifest_sha256") != self.catalog.manifest_sha256
                or compatibility.get("embedding_manifest_sha256") != self.catalog.embedding_manifest_sha256
                or compatibility.get("mass_overlay_sha256") != overlay.sha256):
            raise ValueError("Score compatibility requires exact Source11 provenance and retained native model inputs")
        self._source11_cache_compatibility = dict(compatibility)
        return self

    def _cache_binding(self):
        import torch
        from src.inference.stage4_mechanical_cache import graph_source_binding
        def source(function):
            try:
                value = inspect.getsource(function)
            except (OSError, TypeError):
                raise ValueError("Score cache requires inspectable exact adapter source") from None
            return hashlib.sha256(value.encode()).hexdigest()
        source_root = Path(__file__).resolve().parents[1]
        query_sources = ("models/jestr_mist_retriever.py", "pipeline/stage3_gpu_scoring.py",
            "pipeline/stage3_evaluation.py", "pipeline/stage3.py", "pipeline/stage2.py", "data/spectra.py")
        result = {"format": "casmi26-stage4-paired-fp32-scores-v1", "channels": list(CHANNELS),
            "runtime_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "query_feature_sources_sha256": {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
                                              for name in query_sources},
            "collate_source_sha256": source(self.collate),
            "graph_source": self.mechanical_cache.binding if self.mechanical_cache is not None else graph_source_binding(),
            "custom_graph_builder_source_sha256": source(self.graph_builder) if self._custom_graph_builder else None,
            "catalog_manifest_sha256": self.catalog.manifest_sha256,
            "embedding_manifest_sha256": self.catalog.embedding_manifest_sha256,
            "fold_checkpoints": {str(k): v for k, v in self.catalog.checkpoint_sha256_by_fold.items()},
            "pos_weight": float(self.pos_weight), "temperature": float(self.temperature),
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "device_type": self.device.type,
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "dtype": "float32", "latent_vectors_averaged": False}
        overlay = getattr(self.catalog, "mass_overlay", None)
        if overlay is not None:
            result["catalogue_properties_overlay_sha256"] = overlay.sha256
        return result

    @staticmethod
    def _score_candidate_binding(entry):
        if entry["catalog_row_id"] is not None:
            return {"representation": "catalog_row", "key": entry["key"],
                    "catalog_row_id": entry["catalog_row_id"], "catalog_lookup_permitted": True}
        return {"representation": "dynamic_graph", "key": entry["key"],
                "catalog_row_id": None, "smiles": entry["smiles"], "catalog_lookup_permitted": False}

    def _graphs(self, smiles):
        if self.mechanical_cache is not None:
            return self.mechanical_cache.get_many(smiles)
        return self.graph_builder(smiles)

    def _candidate_table(self, groups, masks):
        unique, lookup, mapped = [], {}, []
        for group in groups:
            query = []
            for candidate in group:
                key = _get(candidate, "key")
                if not isinstance(key, str) or not key:
                    raise ValueError("Every candidate needs its already established identity key")
                row = _get(candidate, "catalog_row_id")
                origin = _get(candidate, "origin", "external" if row is None else "catalog")
                if row is not None:
                    if origin in DYNAMIC_ORIGINS or _get(candidate, "independently_generated", False):
                        raise ValueError("Generated structures must not attach a catalogue row ID")
                    ids = self.catalog.row_ids([row], expected_keys=[key], **masks)
                    row = int(ids[0])
                    supplied_mass = _get(candidate, "exact_mass")
                    if supplied_mass is not None:
                        # Row/key/mask checks above already succeeded. Read only
                        # the corrected mass rather than materializing all
                        # fingerprints/metadata for this identity check.
                        stored = float(self.catalog.arrays["masses"][row])
                        overlay = getattr(self.catalog, "mass_overlay", None)
                        if overlay is not None:
                            stored = float(overlay.values(ids, [stored])[0])
                        if not math.isfinite(supplied_mass) or abs(float(supplied_mass) - stored) > max(1e-8, abs(stored) * 1e-10):
                            raise ValueError("Catalogue row ID/mass binding mismatch")
                    supplied_smiles = _get(candidate, "smiles")
                    if supplied_smiles is not None and supplied_smiles != self.catalog.smiles(row):
                        raise ValueError("Catalogue row ID/serialized SMILES binding mismatch")
                    token = ("catalog", row)
                    entry = {"key": key, "catalog_row_id": row}
                else:
                    text = _get(candidate, "smiles")
                    if origin not in DYNAMIC_ORIGINS or not isinstance(text, str) or not text.strip():
                        raise ValueError("Only explicit external/generated candidates may use dynamic chemistry")
                    masked_keys = self.catalog.denied_catalog_keys | frozenset(masks["denied_catalog_keys"])
                    if key in masked_keys:
                        parent = _get(candidate, "parent_key") or _get(candidate, "network_parent_key")
                        generated_origins = {"virtual_np", "test_network", "stage2_analog",
                                             "generated_from_allowed_reference_parent"}
                        if (origin not in generated_origins or not isinstance(parent, str)
                                or not parent or parent == key or parent in masked_keys):
                            raise ValueError("A masked product needs an independently generated different unmasked parent")
                    token = ("external", text)
                    entry = {"key": key, "catalog_row_id": None, "smiles": text}
                    previous = self._seen_external_keys.setdefault(text, key)
                    if previous != key:
                        raise ValueError("One exact external structure acquired conflicting identities across views")
                if token in lookup and unique[lookup[token]]["key"] != key:
                    raise ValueError("One serialized candidate was assigned conflicting identity keys")
                if token not in lookup:
                    lookup[token] = len(unique)
                    unique.append(entry)
                query.append(lookup[token])
            mapped.append(np.asarray(query, dtype=np.int64))
        return unique, mapped

    def _query_states(self, groups, profile):
        import torch
        states = {}
        for fold, predictor in self.predictors.items():
            embeddings, logits, cursor = [], [], 0
            while cursor < len(groups):
                size = min(self.query_batch_size, len(groups) - cursor)
                try:
                    arguments = self.collate(groups[cursor:cursor + size], self.device)
                    value = predictor.spectrum(**arguments)
                    z, fp = value["embedding"].float(), value["fingerprint_logits"].float()
                    if z.shape != (size, EMBEDDING_DIM) or fp.shape != (size, FINGERPRINT_BITS):
                        raise ValueError("Query tower returned incompatible embedding/fingerprint shapes")
                    norms = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
                    if not torch.isfinite(z).all() or not torch.isfinite(fp).all() or torch.any(norms <= 0):
                        raise ValueError("Query tower returned nonfinite or zero vectors")
                    embeddings.append(z / norms)
                    logits.append(fp)
                    profile["query_forward_batches"] += 1
                    cursor += size
                except torch.cuda.OutOfMemoryError:
                    if size <= 1:
                        raise
                    arguments = value = z = fp = None
                    self.query_batch_size = max(1, size // 2)
                    profile["query_oom_retries"] += 1
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
            states[fold] = (torch.cat(embeddings), torch.cat(logits))
        return states

    def _cached_query_states(self, groups, digests, active, profile):
        """Reuse only exact observed inputs, never a query ID or a view label."""
        import torch
        missing = {}
        for index in active:
            if digests[index] not in self._query_state_cache:
                missing.setdefault(digests[index], index)
        if missing:
            fresh = self._query_states([groups[index] for index in missing.values()], profile)
            for at, digest in enumerate(missing):
                self._query_state_cache[digest] = {fold: (z[at].detach().cpu().clone(), fp[at].detach().cpu().clone())
                    for fold, (z, fp) in fresh.items()}
        profile["query_state_cache_misses"] = len(missing)
        profile["query_state_cache_hits"] = len(active) - len(missing)
        states = {}
        for fold in self.predictors:
            z = torch.stack([self._query_state_cache[digests[q]][fold][0] for q in active]).to(self.device)
            logits = torch.stack([self._query_state_cache[digests[q]][fold][1] for q in active]).to(self.device)
            calibrated = (logits.float() - math.log(self.pos_weight)) / self.temperature
            probability = calibrated.sigmoid()
            states[fold] = (z, calibrated, probability,
                torch.nn.functional.logsigmoid(-calibrated).sum(-1),
                probability.sum(-1), torch.linalg.vector_norm(probability, dim=-1))
        return states

    def _paired_candidate_states(self, block, records, profile, masks):
        import torch
        from src.retrieval.catalog_embeddings import assemble_graph_bytes
        known = [i for i, row in enumerate(block) if row["catalog_row_id"] is not None]
        external = [i for i, row in enumerate(block) if row["catalog_row_id"] is None]
        packed = np.empty((len(block), FINGERPRINT_BYTES), dtype=np.uint8)
        rows = [block[i]["catalog_row_id"] for i in known]
        if known:
            packed[known] = self.catalog.rows(rows, expected_keys=[block[i]["key"] for i in known], **masks)["fingerprints"]
        for at in external:
            record = records[at]
            if not isinstance(record, tuple) or len(record) != 6 or type(record[-1]) is not bytes or len(record[-1]) != FINGERPRINT_BYTES:
                raise ValueError("Dynamic graph preparation returned invalid immutable bytes")
            packed[at] = np.frombuffer(record[-1], dtype=np.uint8)
        targets = torch.as_tensor(np.unpackbits(packed, axis=1, bitorder="little", count=FINGERPRINT_BITS),
                                  dtype=torch.float32, device=self.device)
        vectors = {}
        for fold, predictor in self.predictors.items():
            vector = torch.empty((len(block), EMBEDDING_DIM), dtype=torch.float32, device=self.device)
            if known:
                vector[known] = torch.as_tensor(self.catalog.vectors(fold, rows,
                    expected_keys=[block[i]["key"] for i in known], **masks), device=self.device)
            missing, cache_keys = [], {}
            for at in external:
                record_sha = hashlib.sha256(b"".join((records[at][1], records[at][3], records[at][4], records[at][5]))).hexdigest()
                key = (fold, block[at]["smiles"], record_sha)
                cache_keys[at] = key
                cached = self._molecular_vector_cache.get(key)
                if cached is None:
                    missing.append(at)
                else:
                    self._molecular_vector_cache.move_to_end(key)
                    vector[at] = cached.to(self.device)
                    profile["external_vector_cache_hits"] += 1
            if missing:
                graph = assemble_graph_bytes([records[at] for at in missing], device=self.device)
                encoded = predictor.molecular(**graph).float()
                if encoded.shape != (len(missing), EMBEDDING_DIM) or not torch.isfinite(encoded).all():
                    raise ValueError("External molecular tower returned invalid vectors")
                norm = torch.linalg.vector_norm(encoded, dim=-1, keepdim=True)
                if torch.any(norm <= 0):
                    raise ValueError("External molecular tower returned zero vectors")
                normalized = encoded / norm
                vector[missing] = normalized
                for at, cpu in zip(missing, normalized.detach().cpu()):
                    self._molecular_vector_cache[cache_keys[at]] = cpu.clone()
                    self._molecular_vector_cache.move_to_end(cache_keys[at])
                while len(self._molecular_vector_cache) > self._molecular_vector_cache_limit:
                    self._molecular_vector_cache.popitem(last=False)
                profile["external_graph_tensor_assemblies"] += 1
                profile["external_molecular_forward_batches"] += 1
                profile["external_vector_cache_misses"] += len(missing)
            vectors[fold] = vector
        return targets, targets.sum(-1), torch.linalg.vector_norm(targets, dim=-1), vectors

    def _paired_score_block(self, block, records, states, pairs, profile, masks):
        import torch
        target, target_sum, target_norm, vectors = self._paired_candidate_states(block, records, profile, masks)
        outputs = []
        for start in range(0, len(pairs), self.candidate_batch_size):
            chunk = pairs[start:start + self.candidate_batch_size]
            qi = torch.as_tensor([pair[0] for pair in chunk], dtype=torch.long, device=self.device)
            ci = torch.as_tensor([pair[1] for pair in chunk], dtype=torch.long, device=self.device)
            selected_target = target.index_select(0, ci)
            aggregate = None
            for fold, (z, calibrated, probability, negative_sum, probability_sum, probability_norm) in states.items():
                def dot(left, right):
                    return torch.bmm(left.unsqueeze(1), right.unsqueeze(2)).reshape(-1)
                overlap = dot(probability.index_select(0, qi), selected_target)
                odds = dot(calibrated.index_select(0, qi), selected_target)
                cosine = dot(z.index_select(0, qi), vectors[fold].index_select(0, ci))
                likelihood = (odds + negative_sum.index_select(0, qi)) / FINGERPRINT_BITS
                tanimoto = overlap / (probability_sum.index_select(0, qi) + target_sum.index_select(0, ci) - overlap).clamp_min(1e-12)
                soft_cosine = overlap / (probability_norm.index_select(0, qi) * target_norm.index_select(0, ci)).clamp_min(1e-12)
                value = torch.stack((cosine, odds, likelihood, tanimoto, soft_cosine), dim=-1)
                aggregate = value if aggregate is None else aggregate + value
            outputs.append((aggregate / len(self.predictors)).cpu().numpy())
            profile["candidate_matrix_batches"] += 1
        result = np.concatenate(outputs)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite paired GPU scores")
        profile["candidate_row_evaluations"] += len(block)
        profile["successful_matrix_query_candidate_pairs"] += len(pairs)
        return result

    def _safe_paired_score_block(self, block, records, states, pairs, profile, masks):
        import torch
        try:
            return self._paired_score_block(block, records, states, pairs, profile, masks)
        except torch.cuda.OutOfMemoryError:
            if len(block) <= 1:
                raise
        middle = len(block) // 2
        self.candidate_batch_size = min(self.candidate_batch_size, max(1, middle))
        profile["candidate_oom_retries"] += 1
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        left_ids = [i for i, (_, c) in enumerate(pairs) if c < middle]
        right_ids = [i for i, (_, c) in enumerate(pairs) if c >= middle]
        result = np.empty((len(pairs), len(CHANNELS)), dtype=np.float32)
        if left_ids:
            result[left_ids] = self._safe_paired_score_block(block[:middle],
                {i: value for i, value in records.items() if i < middle}, states,
                [pairs[i] for i in left_ids], profile, masks)
        if right_ids:
            result[right_ids] = self._safe_paired_score_block(block[middle:],
                {i - middle: value for i, value in records.items() if i >= middle}, states,
                [(pairs[i][0], pairs[i][1] - middle) for i in right_ids], profile, masks)
        return result

    def _score_many_cached(self, observed_groups, candidate_groups, masks):
        """Score only missing exact (observations, representation) pairs.

        A paired batched matmul avoids recalculating a cached pair merely
        because another query in the same mass-window block missed the cache.
        It uses FP32 arithmetic and the same channel equations as the dense
        path; reduction-order roundoff is tested explicitly, not hidden.
        """
        import torch
        from src.pipeline.stage3_formula import _observed_formula_digest
        started = time.perf_counter()
        unique, mappings = self._candidate_table(candidate_groups, masks)
        prepared = time.perf_counter()
        digests = [_observed_formula_digest(group) for group in observed_groups]
        binding = self._cache_binding()
        self.score_cache.bind(binding)
        if self._source11_cache_compatibility is not None:
            if not callable(getattr(self.score_cache, "configure_source11_adoption", None)):
                raise ValueError("Explicit Source11 compatibility requires its origin-preserving score adapter")
            self.score_cache.configure_source11_adoption(self._source11_cache_compatibility)
        descriptions = [self._score_candidate_binding(entry) for entry in unique]
        requests, values, missing = {}, {}, {}
        cached_cuda_origins = 0
        for q, mapping in enumerate(mappings):
            for u in dict.fromkeys(map(int, mapping)):
                token = (digests[q], u)
                if token in requests:
                    continue
                requests[token] = q
                value, origin_verified = self.score_cache.get_with_origin(digests[q], descriptions[u])
                if value is None:
                    missing[token] = q
                else:
                    if self.device.type == "cuda" and not origin_verified:
                        raise ValueError("Persisted CUDA scores lack verified actual-scoring origin; use a fresh score namespace")
                    values[token] = value
                    cached_cuda_origins += int(origin_verified)
        profile = {"queries": len(observed_groups), "candidate_occurrences": sum(map(len, candidate_groups)),
            "unique_candidates": len(unique), "known_catalogue_candidates": sum(c["catalog_row_id"] is not None for c in unique),
            "external_candidates": sum(c["catalog_row_id"] is None for c in unique),
            "external_graph_preparations": 0, "catalogue_graph_preparations": 0,
            "external_graph_tensor_assemblies": 0, "query_forward_batches": 0,
            "external_molecular_forward_batches": 0, "candidate_matrix_batches": 0,
            "candidate_row_evaluations": 0, "successful_matrix_query_candidate_pairs": 0,
            "query_oom_retries": 0, "candidate_oom_retries": 0,
            "candidate_identity_validation_seconds": prepared - started, "external_graph_seconds": 0.,
            "actual_cuda": False, "cuda_device_selected": self.device.type == "cuda", "folds": sorted(self.predictors),
            "latent_vectors_averaged": False, "score_cache_enabled": True,
            "score_cache_hits": len(requests) - len(missing), "score_cache_misses": len(missing),
            "requested_distinct_query_candidate_pairs": len(requests), "actual_unique_scored_pairs": 0,
            "query_state_cache_hits": 0, "query_state_cache_misses": 0,
            "external_vector_cache_hits": 0, "external_vector_cache_misses": 0,
            "paired_fp32_matmul": True, "dense_unused_pairs_computed": 0,
            "graph_records_from_persistent_cache": 0, "external_chemistry_recomputed_in_gpu_parent": 0,
            "score_cache_namespace_sha256": self.score_cache.namespace}
        hits = len(requests) - len(missing)
        profile["cached_cuda_scoring_origin_verified"] = bool(hits) and cached_cuda_origins == hits
        profile["source11_score_adoption"] = (self.score_cache.report().get("source11_adoption")
            if self._source11_cache_compatibility is not None else None)
        encoded = prepared
        if missing:
            active = sorted(set(missing.values()))
            q_positions = {q: at for at, q in enumerate(active)}
            missing_candidates = sorted({u for _, u in missing})
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
                states = self._cached_query_states(observed_groups, digests, active, profile)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                encoded = time.perf_counter()
                cursor = 0
                while cursor < len(missing_candidates):
                    indices = missing_candidates[cursor:cursor + self.candidate_batch_size]
                    offsets = {u: at for at, u in enumerate(indices)}
                    block = [unique[u] for u in indices]
                    external = [at for at, entry in enumerate(block) if entry["catalog_row_id"] is None]
                    records = {}
                    if external:
                        at = time.perf_counter()
                        graph_values = self._graphs([block[i]["smiles"] for i in external])
                        if len(graph_values) != len(external):
                            raise ValueError("External graph preparation changed candidate coverage")
                        records = dict(zip(external, graph_values))
                        profile["external_graph_preparations"] += len(graph_values)
                        profile["external_graph_seconds"] += time.perf_counter() - at
                        if self.mechanical_cache is not None:
                            profile["graph_records_from_persistent_cache"] += len(graph_values)
                        else:
                            profile["external_chemistry_recomputed_in_gpu_parent"] += len(graph_values)
                    tokens = [token for token in missing if token[1] in offsets]
                    pairs = [(q_positions[missing[token]], offsets[token[1]]) for token in tokens]
                    scores = self._safe_paired_score_block(block, records, states, pairs, profile, masks)
                    origin = None
                    if self.device.type == "cuda":
                        origin = {"format": "casmi26-actual-cuda-score-origin-v1", "actual_cuda_scoring": True,
                            "runtime_namespace_sha256": self.score_cache.namespace,
                            "gpu_name": binding["gpu_name"], "fold_checkpoints": binding["fold_checkpoints"]}
                    self.score_cache.put_many([(token[0], descriptions[token[1]], score)
                                               for token, score in zip(tokens, scores)], origin=origin)
                    values.update(zip(tokens, scores))
                    profile["actual_unique_scored_pairs"] += len(tokens)
                    cursor += len(indices)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            profile["actual_cuda"] = self.device.type == "cuda"
        if profile["actual_unique_scored_pairs"] != len(missing):
            raise RuntimeError("Missing model score pairs were dropped or scored more than once")
        outputs = [np.asarray([values[(digests[q], int(u))] for u in mapping], dtype=np.float32).reshape(-1, len(CHANNELS))
                   for q, mapping in enumerate(mappings)]
        profile.update(query_encoding_seconds=max(0., encoded - prepared) if missing else 0.,
            scoring_seconds=time.perf_counter() - encoded if missing else 0.,
            elapsed_seconds=time.perf_counter() - started,
            actual_model_inference_this_call=bool(missing),
            all_requested_scores_restored_from_cache=bool(requests) and not missing,
            gpu_name=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
            peak_memory_scope="Torch process since caller most recently reset peak; not isolated to this call",
            effective_query_batch_limit=self.query_batch_size,
            effective_candidate_batch_limit=self.candidate_batch_size)
        self.last_profile = profile
        return outputs

    def _score_block(self, block, records, states, profile, masks, query_indices=None):
        import torch
        known = [i for i, c in enumerate(block) if c["catalog_row_id"] is not None]
        external = [i for i, c in enumerate(block) if c["catalog_row_id"] is None]
        packed = np.empty((len(block), FINGERPRINT_BYTES), dtype=np.uint8)
        rows = [block[i]["catalog_row_id"] for i in known]
        if known:
            metadata = self.catalog.rows(rows, expected_keys=[block[i]["key"] for i in known], **masks)
            packed[known] = metadata["fingerprints"]
        for at in external:
            record = records[at]
            if not isinstance(record, tuple) or len(record) != 6 or type(record[-1]) is not bytes or len(record[-1]) != FINGERPRINT_BYTES:
                raise ValueError("Dynamic graph preparation did not return frozen mechanical bytes")
            packed[at] = np.frombuffer(record[-1], dtype=np.uint8)
        target = torch.as_tensor(np.unpackbits(packed, axis=1, bitorder="little", count=FINGERPRINT_BITS), dtype=torch.float32, device=self.device)
        graph = None
        if external:
            from src.retrieval.catalog_embeddings import assemble_graph_bytes
            graph = assemble_graph_bytes([records[i] for i in external], device=self.device)
            profile["external_graph_tensor_assemblies"] += 1
        selected_queries = (None if query_indices is None else
            torch.as_tensor(query_indices, dtype=torch.long, device=self.device))
        aggregate = None
        for fold, predictor in self.predictors.items():
            vector = torch.empty((len(block), EMBEDDING_DIM), dtype=torch.float32, device=self.device)
            if known:
                vector[known] = torch.as_tensor(self.catalog.vectors(fold, rows,
                    expected_keys=[block[i]["key"] for i in known], **masks), device=self.device)
            if external:
                encoded = predictor.molecular(**graph).float()
                if encoded.shape != (len(external), EMBEDDING_DIM) or not torch.isfinite(encoded).all():
                    raise ValueError("External molecular tower returned invalid vectors")
                norm = torch.linalg.vector_norm(encoded, dim=-1, keepdim=True)
                if torch.any(norm <= 0):
                    raise ValueError("External molecular tower returned zero vectors")
                vector[external] = encoded / norm
                profile["external_molecular_forward_batches"] += 1
            z, logits = states[fold]
            if selected_queries is not None:
                z, logits = z.index_select(0, selected_queries), logits.index_select(0, selected_queries)
            values = fingerprint_score_matrices(logits, target, pos_weight=self.pos_weight, temperature=self.temperature)
            values["cosine"] = z @ vector.T
            score = torch.stack([values[key] for key in CHANNELS], dim=-1)
            aggregate = score if aggregate is None else aggregate + score
        result = (aggregate / len(self.predictors)).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite batched retrieval features")
        profile["candidate_matrix_batches"] += 1
        profile["candidate_row_evaluations"] += len(block)
        profile["successful_matrix_query_candidate_pairs"] += result.shape[0] * len(block)
        return result

    def _safe_score_block(self, block, records, states, profile, masks, query_indices=None):
        import torch
        try:
            return self._score_block(block, records, states, profile, masks, query_indices)
        except torch.cuda.OutOfMemoryError:
            if len(block) <= 1:
                raise
        # Leave the exception handler before recursing: otherwise its traceback
        # retains the failed GPU tensors while the supposedly smaller retry runs.
        middle = len(block) // 2
        self.candidate_batch_size = min(self.candidate_batch_size, max(1, middle))
        profile["candidate_oom_retries"] += 1
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        left = {i: value for i, value in records.items() if i < middle}
        right = {i - middle: value for i, value in records.items() if i >= middle}
        return np.concatenate((self._safe_score_block(block[:middle], left, states, profile, masks, query_indices),
                               self._safe_score_block(block[middle:], right, states, profile, masks, query_indices)), axis=1)

    def score_many(self, observed_groups, candidate_groups, *, denied_catalog_keys=(), denied_row_ids=()):
        import torch
        if not observed_groups or len(observed_groups) != len(candidate_groups):
            raise ValueError("Observed and candidate groups must align and be nonempty")
        started = time.perf_counter()
        masks = {"denied_catalog_keys": tuple(denied_catalog_keys), "denied_row_ids": tuple(denied_row_ids)}
        if self.score_cache is not None:
            return self._score_many_cached(observed_groups, candidate_groups, masks)
        unique, mappings = self._candidate_table(candidate_groups, masks)
        prepared = time.perf_counter()
        profile = {"queries": len(observed_groups), "candidate_occurrences": sum(map(len, candidate_groups)),
            "unique_candidates": len(unique), "known_catalogue_candidates": sum(c["catalog_row_id"] is not None for c in unique),
            "external_candidates": sum(c["catalog_row_id"] is None for c in unique),
            "external_graph_preparations": 0, "catalogue_graph_preparations": 0,
            "external_graph_tensor_assemblies": 0, "query_forward_batches": 0,
            "external_molecular_forward_batches": 0, "candidate_matrix_batches": 0,
            "candidate_row_evaluations": 0, "successful_matrix_query_candidate_pairs": 0, "query_oom_retries": 0, "candidate_oom_retries": 0,
            "candidate_identity_validation_seconds": prepared - started, "external_graph_seconds": 0.,
            "actual_cuda": False, "cuda_device_selected": self.device.type == "cuda",
            "folds": sorted(self.predictors),
            "latent_vectors_averaged": False}
        outputs = [np.empty((len(candidates), len(CHANNELS)), dtype=np.float32) for candidates in candidate_groups]
        if not unique:
            profile.update(query_encoding_seconds=0., scoring_seconds=0., elapsed_seconds=time.perf_counter() - started)
            self.last_profile = profile
            return outputs
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            states = self._query_states(observed_groups, profile)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            encoded = time.perf_counter()
            profile["query_encoding_seconds"] = encoded - prepared
            cursor = 0
            while cursor < len(unique):
                stop = min(len(unique), cursor + self.candidate_batch_size)
                block = unique[cursor:stop]
                external = [i for i, c in enumerate(block) if c["catalog_row_id"] is None]
                records = {}
                if external:
                    at = time.perf_counter()
                    values = self._graphs([block[i]["smiles"] for i in external])
                    if len(values) != len(external):
                        raise ValueError("External graph preparation changed candidate coverage")
                    records = dict(zip(external, values))
                    profile["external_graph_preparations"] += len(values)
                    profile["external_graph_seconds"] += time.perf_counter() - at
                active_queries = [q for q, mapping in enumerate(mappings)
                                  if np.any((mapping >= cursor) & (mapping < stop))]
                values = self._safe_score_block(block, records, states, profile, masks, active_queries)
                for local_query, query in enumerate(active_queries):
                    mapping = mappings[query]
                    selected = np.flatnonzero((mapping >= cursor) & (mapping < stop))
                    outputs[query][selected] = values[local_query, mapping[selected] - cursor]
                cursor = stop
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if profile["candidate_row_evaluations"] != len(unique):
            raise RuntimeError("Batched scoring dropped or duplicated unique candidate coverage")
        profile.update(scoring_seconds=time.perf_counter() - encoded,
            elapsed_seconds=elapsed, actual_cuda=self.device.type == "cuda",
            gpu_name=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
            peak_memory_scope="Torch process since caller most recently reset peak; not isolated to this call",
            effective_query_batch_limit=self.query_batch_size,
            effective_candidate_batch_limit=self.candidate_batch_size)
        self.last_profile = profile
        return outputs


def estimate_full_inference(*, cold_start_seconds, measured_inference_seconds, measured_molecules,
                            expected_molecules=400, one_time_inference_seconds=0.0):
    """Extrapolate only measured warm work, retaining measured fixed costs once.

    ``one_time_inference_seconds`` must be a separately instrumented component
    inside ``measured_inference_seconds``; callers may not invent a warmup cost.
    A linear small-sample estimate is reported as such and is never a full run.
    """
    for value in (cold_start_seconds, measured_inference_seconds, one_time_inference_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Timing components must be finite nonnegative measurements")
    if (type(measured_molecules) is not int or type(expected_molecules) is not int
            or measured_molecules < 1 or expected_molecules < measured_molecules
            or one_time_inference_seconds > measured_inference_seconds):
        raise ValueError("Measured/expected count or instrumented fixed component is invalid")
    warm = measured_inference_seconds - one_time_inference_seconds
    estimate = cold_start_seconds + one_time_inference_seconds + warm / measured_molecules * expected_molecules
    return {"cold_start_seconds": cold_start_seconds,
        "measured_inference_seconds": measured_inference_seconds,
        "instrumented_one_time_inference_seconds": one_time_inference_seconds,
        "measured_molecules": measured_molecules, "expected_molecules": expected_molecules,
        "warm_seconds_per_molecule": warm / measured_molecules,
        "estimated_total_seconds": estimate, "under_30_minutes": estimate < 1800,
        "under_25_minutes": estimate < 1500,
        "is_full_run_measurement": measured_molecules == expected_molecules,
        "estimate_scope": "linear measured warm work plus measured fixed costs; sample mix and cache effects may differ"}
