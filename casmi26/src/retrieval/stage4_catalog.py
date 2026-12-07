"""Read-only, row-aligned Stage 4 catalogue and once-per-entity integrity checks.

No chemical toolkit is imported by this module. Catalogue row identity is never
recovered by canonicalizing a candidate, and lookup does not perform a hidden
key-to-row fallback. Learned vectors remain in each fold's independent space.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import time

import numpy as np

FINGERPRINT_BITS = 4263
FINGERPRINT_BYTES = (FINGERPRINT_BITS + 7) // 8
EMBEDDING_DIM = 256
STAGE4_EMBEDDING_FORMAT = "casmi26-stage4-fold-catalogue-v1"


def _sha_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _entity(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _asset(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str):
        raise ValueError("Catalogue asset must be a safe relative path")
    value = PurePosixPath(relative)
    if (not relative or value.is_absolute()
            or any(part in {".", ".."} for part in value.parts) or "\\" in relative):
        raise ValueError("Catalogue asset must be a safe relative path")
    path = root.joinpath(*value.parts)
    cursor = root
    for part in value.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("Catalogue assets must not be symlinks")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Catalogue asset escapes its root or is missing")
    return path


class OnceSHA256Verifier:
    """A full SHA proof may be reused only inside this object's live process.

    A JSON receipt on disk is never sufficient to bypass hashing. File identity,
    size, mtime AND ctime are checked on every reuse and around the actual read.
    The returned cached proof says explicitly that bytes were not re-read.
    """
    def __init__(self):
        self._proofs = {}
        self.hash_reads = self.cache_hits = self.bytes_hashed = 0
        self.hash_seconds = 0.0

    def verify(self, path, expected_sha256, *, expected_bytes=None):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or not _sha_string(expected_sha256):
            raise ValueError("A regular asset and lowercase SHA-256 are required")
        identity = _entity(path)
        if expected_bytes is not None and identity[2] != expected_bytes:
            raise ValueError("Asset size mismatch")
        cache_key = (str(path.resolve()), expected_sha256)
        previous = self._proofs.get(cache_key)
        if previous is not None and previous["entity"] == identity:
            self.cache_hits += 1
            return {**previous, "hash_read_this_call": False, "same_process_proof_reused": True}
        started = time.perf_counter()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if _entity(path) != identity:
            raise ValueError("Asset changed during SHA-256 verification")
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Asset SHA-256 mismatch")
        elapsed = time.perf_counter() - started
        proof = {"path": str(path.resolve()), "sha256": expected_sha256,
            "size_bytes": identity[2], "entity": identity, "verified": True,
            "hash_read_this_call": True, "same_process_proof_reused": False}
        self._proofs[cache_key] = proof
        self.hash_reads += 1
        self.bytes_hashed += identity[2]
        self.hash_seconds += elapsed
        return dict(proof)

    def manifest(self, path, expected_sha256=None):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("A regular manifest is required")
        before = _entity(path)
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError("Manifest SHA-256 mismatch")
        if _entity(path) != before:
            raise ValueError("Manifest changed during loading")
        # Small manifests are deliberately fully read, including repeated calls.
        return json.loads(data), actual

    def report(self):
        return {"policy": "full_sha256_once_per_unchanged_file_entity_in_this_process",
            "hash_reads": self.hash_reads, "same_process_cache_hits": self.cache_hits,
            "bytes_hashed": self.bytes_hashed, "hash_seconds": self.hash_seconds,
            "persistent_receipt_used_to_skip_hashes": False, "asset_bytes_copied": 0}


def _ids(values, count):
    raw = np.asarray(values)
    if raw.ndim != 1 or (raw.size and raw.dtype.kind not in "iu") or raw.dtype.kind == "b":
        raise ValueError("Catalogue row IDs must be a one-dimensional integer array")
    if raw.size and (np.any(raw < 0) or np.any(raw >= count)):
        raise IndexError("Catalogue row ID outside the frozen table")
    return raw.astype(np.int64, copy=False)


class CanonicalMassOverlay:
    """SHA-bound corrections of properties of unchanged serialized structures.

    The historical name is retained for the execution API.  The correction
    covers mass, fingerprints and NP scores, without changing row identities
    or the immutable base assets.  Learned-vector patches, when necessary,
    are separately bound in the runtime wrapper.
    """
    POLICY = "serialized_structure_properties_overlay_v1"
    FORMAT = "casmi26-canonical-catalogue-properties-overlay-v1"
    RUNTIME_FORMAT = "casmi26-canonical-catalogue-runtime-properties-v1"

    def __init__(self, path, expected_sha256, *, base_manifest_sha256, masses,
                 keys, smiles_reader=None, verifier=None, fingerprints=None,
                 np_likeness=None):
        if not _sha_string(expected_sha256):
            raise ValueError("A canonical-property overlay requires its explicit SHA-256")
        self.path = Path(path).absolute()
        self.verifier = verifier or OnceSHA256Verifier()
        wrapper, self.sha256 = self.verifier.manifest(self.path, expected_sha256)
        self.wrapper = wrapper
        self.embedding_patches = {}
        self.retain_model_fingerprints = False
        if wrapper.get("format") == self.RUNTIME_FORMAT:
            source = wrapper.get("properties", {})
            document, self.properties_sha256 = self.verifier.manifest(
                _asset(self.path.parent, source.get("path")), source.get("sha256"))
            if not _sha_string(source.get("sha256")):
                raise ValueError("Runtime overlay must bind its original property audit")
            self.embedding_patches = wrapper.get("embedding_patches", {})
            proof = wrapper.get("producer_proof", {})
            if not isinstance(self.embedding_patches, dict) or not _sha_string(proof.get("sha256")):
                raise ValueError("Runtime overlay requires vector corrections and their producer proof")
            self.producer_proof, _ = self.verifier.manifest(
                _asset(self.path.parent, proof.get("path")), proof["sha256"])
            self.retain_model_fingerprints = wrapper.get("fingerprint_policy") == "frozen_model_mechanics_retained_v1"
        else:
            document, self.properties_sha256 = wrapper, self.sha256
            self.producer_proof = None
        self.manifest = document
        self.base_masses, self.base_keys = masses, keys
        count = len(masses)
        records = document.get("rows")
        if (document.get("format") != self.FORMAT
                or document.get("base_catalog_manifest_sha256") != base_manifest_sha256
                or document.get("candidate_count") != count or len(keys) != count
                or document.get("rdkit_version") != "2026.03.3"
                or not isinstance(records, list)
                or document.get("correction_count") != len(records)
                or document.get("fingerprint_bytes_per_row") != FINGERPRINT_BYTES
                or document.get("fingerprint_bitorder") != "little"
                or not _sha_string(document.get("audit_summary_sha256"))):
            raise ValueError("Canonical-property overlay differs from the actual base catalogue")
        native_checks = {}
        if self.retain_model_fingerprints:
            proof = self.producer_proof
            if (proof.get("format") != "casmi26-canonical-model-native-mechanics-proof-v1"
                    or proof.get("fingerprint_policy") != "frozen_model_mechanics_retained_v1"
                    or proof.get("base_catalog_manifest_sha256") != base_manifest_sha256
                    or proof.get("property_audit_overlay_sha256") != self.properties_sha256
                    or any(proof.get(name) != len(records) for name in
                        ("actual_checked_rows", "native_fingerprint_equal_index_rows", "graph_components_equal_original_producer_rows"))
                    or any(proof.get(name) is not True for name in
                        ("index_mechanical_fingerprints_full_sha_verified_this_run", "all_base_vectors_retained", "all_base_index_files_unmodified", "trained_weights_unmodified"))
                    or any(proof.get(name) is not False for name in
                        ("molecular_forward_executed", "cuda_inference_executed", "vector_patch_required"))
                    or self.embedding_patches):
                raise ValueError("Retaining model mechanics requires the actual unchanged-input producer proof")
            required_sources = {"src/chemistry/official_identity.py",
                "src/models/jestr_mist_retriever.py", "src/pipeline/stage3.py",
                "src/pipeline/stage3_evaluation.py", "src/pipeline/stage3_gpu_scoring.py",
                "src/retrieval/catalog_embeddings.py", "src/retrieval/stage4_embeddings.py"}
            sources = proof.get("sources", {})
            project = Path(__file__).resolve().parents[2]
            if (not isinstance(sources, dict) or not required_sources.issubset(sources)
                    or not _sha_string(proof.get("producer_source_sha256"))):
                raise ValueError("Model-native proof must bind the actual unchanged encoder dependencies")
            for name in required_sources:
                path = _asset(project, name)
                self.verifier.verify(path, sources[name])
            checks = proof.get("row_checks")
            if not isinstance(checks, list) or len(checks) != len(records):
                raise ValueError("Model-native proof must cover every audited correction row")
            for check in checks:
                index = check.get("catalog_row_id")
                if type(index) is not int or index in native_checks:
                    raise ValueError("Model-native proof has duplicate or invalid row identities")
                native_checks[index] = check
        ids, old, new, corrected_keys, fps, old_np, new_np, formulas = [], [], [], [], [], [], [], []
        for row in records:
            i = row.get("catalog_row_id")
            if type(i) is not int or not 0 <= i < count or (ids and i <= ids[-1]):
                raise ValueError("Property correction row IDs must be unique, sorted and in range")
            key = bytes(keys[i]).decode("ascii") if isinstance(keys[i], (bytes, np.bytes_)) else str(keys[i])
            a, b = row.get("old_mass"), row.get("new_mass")
            if (row.get("key") != key or type(a) not in (int, float)
                    or type(b) not in (int, float) or not math.isfinite(a)
                    or not math.isfinite(b) or b <= 0
                    or not math.isclose(a, float(masses[i]), rel_tol=0., abs_tol=1e-10)
                    or not _sha_string(row.get("smiles_sha256"))):
                raise ValueError("Property correction does not describe the original row and mass")
            if smiles_reader is not None and hashlib.sha256(smiles_reader(i).encode()).hexdigest() != row["smiles_sha256"]:
                raise ValueError("Property correction refers to a different serialized structure")
            try:
                packed = bytes.fromhex(row["new_fingerprint_hex"])
            except (ValueError, TypeError, KeyError):
                raise ValueError("Malformed corrected mechanical fingerprint") from None
            if (len(packed) != FINGERPRINT_BYTES
                    or hashlib.sha256(packed).hexdigest() != row.get("new_fingerprint_sha256")
                    or not _sha_string(row.get("old_fingerprint_sha256"))):
                raise ValueError("Corrected mechanical fingerprint SHA/size differs")
            if fingerprints is not None:
                original_fp = np.asarray(fingerprints[i], dtype=np.uint8).tobytes()
                expected_fp = row["old_fingerprint_sha256"]
                if self.retain_model_fingerprints:
                    check = native_checks.get(i, {})
                    expected_fp = check.get("index_fingerprint_sha256")
                    if (not _sha_string(expected_fp)
                            or check.get("native_fingerprint_sha256") != expected_fp
                            or check.get("smiles_sha256") != row["smiles_sha256"]
                            or not _sha_string(check.get("native_graph_sha256"))
                            or check.get("native_fp_equals_original_index") is not True
                            or check.get("graph_components_equal_original_producer") is not True):
                        raise ValueError("Model-native fingerprint/graph proof differs from this serialized row")
                if hashlib.sha256(original_fp).hexdigest() != expected_fp:
                    raise ValueError("Property audit used another mechanical fingerprint row")
            elif self.retain_model_fingerprints:
                check = native_checks.get(i, {})
                if (check.get("smiles_sha256") != row["smiles_sha256"]
                        or not _sha_string(check.get("index_fingerprint_sha256"))
                        or check.get("native_fingerprint_sha256") != check["index_fingerprint_sha256"]
                        or check.get("native_fp_equals_original_index") is not True
                        or check.get("graph_components_equal_original_producer") is not True):
                    raise ValueError("Mechanical worker received an incomplete model-native row proof")
            x, y = row.get("old_np_likeness"), row.get("new_np_likeness")
            if (type(x) not in (int, float) or type(y) not in (int, float)
                    or not math.isfinite(x) or not math.isfinite(y)
                    or float(np.float16(x)) != x or float(np.float16(y)) != y
                    or (np_likeness is not None and float(np_likeness[i]) != x)):
                raise ValueError("Canonical NP-score correction differs from its original FP16 row")
            if (not isinstance(row.get("new_formula"), str)
                    or row.get("old_formula") != row["new_formula"]):
                raise ValueError("This property-audit version requires unchanged actual formulas")
            ids.append(i); old.append(a); new.append(b); corrected_keys.append(key)
            fps.append(np.frombuffer(packed, dtype=np.uint8)); old_np.append(x); new_np.append(y)
            formulas.append(row["new_formula"])
        self.row_ids = np.asarray(ids, dtype=np.int64)
        self.old_masses, self.new_masses = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
        self.keys = np.asarray(corrected_keys, dtype="U14")
        self.new_fingerprints = np.asarray(fps, dtype=np.uint8).reshape(-1, FINGERPRINT_BYTES)
        self.old_np_likeness, self.new_np_likeness = np.asarray(old_np, dtype=np.float16), np.asarray(new_np, dtype=np.float16)
        self.new_formulas = tuple(formulas)
        self._new_mass_order = np.lexsort((self.row_ids, self.new_masses))
        self._vectors = {}
        for value in (self.row_ids, self.old_masses, self.new_masses, self.keys,
                      self.new_fingerprints, self.old_np_likeness, self.new_np_likeness):
            value.setflags(write=False)

    def _positions(self, ids):
        ids = _ids(ids, len(self.base_masses))
        positions = np.searchsorted(self.row_ids, ids)
        hits = np.flatnonzero(positions < len(self.row_ids))
        hits = hits[self.row_ids[positions[hits]] == ids[hits]]
        return ids, hits, positions[hits]

    def values(self, ids, original=None):
        ids, hits, positions = self._positions(ids)
        result = np.asarray(self.base_masses[ids] if original is None else original, dtype=np.float64).copy()
        if result.shape != (len(ids),):
            raise ValueError("Mass overlay requires row-aligned values")
        result[hits] = self.new_masses[positions]
        return result

    def fingerprints(self, ids, original):
        ids, hits, positions = self._positions(ids)
        result = np.asarray(original, dtype=np.uint8).copy()
        if result.shape != (len(ids), FINGERPRINT_BYTES):
            raise ValueError("Fingerprint overlay requires packed row-aligned values")
        if not self.retain_model_fingerprints:
            result[hits] = self.new_fingerprints[positions]
        return result

    def np_likeness(self, ids, original):
        ids, hits, positions = self._positions(ids)
        result = np.asarray(original).copy()
        if result.shape != (len(ids),):
            raise ValueError("NP-score overlay requires row-aligned values")
        result[hits] = self.new_np_likeness[positions]
        return result

    def formulas(self, ids, original):
        ids, hits, positions = self._positions(ids)
        result = list(original)
        if len(result) != len(ids):
            raise ValueError("Formula overlay requires row-aligned strings")
        for at, pos in zip(hits, positions):
            if result[int(at)] != self.new_formulas[int(pos)]:
                raise ValueError("Property correction formula differs from the actual metadata row")
        return result

    def search_mass(self, base_sorted_masses, neutral_mass, ppm=15.):
        if not math.isfinite(neutral_mass) or neutral_mass <= 0 or not math.isfinite(ppm) or ppm < 0:
            raise ValueError("Mass search needs positive mass and nonnegative finite ppm")
        delta = neutral_mass * ppm * 1e-6
        lo, hi = neutral_mass - delta, neutral_mass + delta
        start = np.searchsorted(base_sorted_masses, lo, side="left")
        stop = np.searchsorted(base_sorted_masses, hi, side="right")
        ids = np.arange(start, stop, dtype=np.int64)
        if len(self.row_ids):
            ids = ids[~np.isin(ids, self.row_ids)]
            ordered = self._new_mass_order
            mass = self.new_masses[ordered]
            begin, end = np.searchsorted(mass, lo, side="left"), np.searchsorted(mass, hi, side="right")
            ids = np.concatenate((ids, self.row_ids[ordered[begin:end]]))
        values = self.values(ids)
        return ids[np.lexsort((ids, values))]

    def affects_windows(self, hypotheses, ppm=15., *, denied_keys=()):
        allowed = ~np.isin(self.keys, list(denied_keys))
        masses = np.concatenate((self.old_masses[allowed], self.new_masses[allowed]))
        for hypothesis in hypotheses:
            value = hypothesis["neutral_mass"] if isinstance(hypothesis, dict) else hypothesis
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Overlay window proof requires actual positive observed masses")
            delta = value * ppm * 1e-6
            if np.any((masses >= value - delta) & (masses <= value + delta)):
                return True
        return False

    def load_embedding_patches(self, embedding_manifest_sha256, embedding_entries, required_folds,
                               fingerprint_file_sha256=None):
        if self.retain_model_fingerprints:
            proof = self.producer_proof
            if (proof.get("base_embedding_manifest_sha256") != embedding_manifest_sha256
                    or proof.get("index_mechanical_fingerprints_sha256") != fingerprint_file_sha256):
                raise ValueError("Model-native proof refers to another original vector/fingerprint release")
            return
        changed = any(row["old_fingerprint_sha256"] != row["new_fingerprint_sha256"] for row in self.manifest["rows"])
        if not self.embedding_patches:
            if changed:
                raise ValueError("Fingerprint corrections require actual matching fold-vector corrections")
            return
        by_fold = {int(entry["fold"]):entry for entry in embedding_entries}
        for fold in required_folds:
            entry = self.embedding_patches.get(str(fold), {})
            if (entry.get("checkpoint_sha256") != by_fold[fold]["checkpoint_sha256"]
                    or entry.get("base_embedding_manifest_sha256") != embedding_manifest_sha256):
                raise ValueError("Canonical vector patch differs from the original fold/checkpoint")
            path = _asset(self.path.parent, entry.get("path"))
            self.verifier.verify(path, entry.get("sha256"),
                expected_bytes=entry.get("size_bytes", entry.get("bytes")))
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if (values.dtype != np.float16 or values.shape != (len(self.row_ids), EMBEDDING_DIM)
                    or not np.isfinite(values).all()
                    or np.any(np.abs(np.linalg.norm(values.astype(np.float32), axis=1) - 1.) > .01)):
                raise ValueError("Canonical vector corrections must be normalized row-aligned FP16 vectors")
            self._vectors[fold] = values

    def fold_vectors(self, fold, ids, original):
        ids, hits, positions = self._positions(ids)
        result = np.asarray(original, dtype=np.float32).copy()
        if result.shape != (len(ids), EMBEDDING_DIM):
            raise ValueError("Vector correction requires row-aligned learned vectors")
        if len(hits):
            if fold not in self._vectors:
                if not self.retain_model_fingerprints and any(row["old_fingerprint_sha256"] != row["new_fingerprint_sha256"] for row in self.manifest["rows"]):
                    raise ValueError("Missing actual fold-vector corrections")
            else:
                result[hits] = self._vectors[fold][positions]
        return result

    def report(self):
        return {"policy":self.POLICY,"sha256":self.sha256,"properties_sha256":self.properties_sha256,
            "corrected_rows":len(self.row_ids),"base_catalog_unchanged":True,
            "fingerprint_policy":"frozen_model_mechanics_retained_v1" if self.retain_model_fingerprints else "audited_serialized_structure_fingerprint",
            "corrected_fingerprint_rows":0 if self.retain_model_fingerprints else sum(r["old_fingerprint_sha256"] != r["new_fingerprint_sha256"] for r in self.manifest["rows"]),
            "audited_base_fingerprint_discrepancies":sum(r["old_fingerprint_sha256"] != r["new_fingerprint_sha256"] for r in self.manifest["rows"]),
            "retained_rows_below_legacy_140_da_cutoff":int(np.count_nonzero(self.new_masses < 140.)),
            "bound_vector_folds":sorted(self._vectors)}


class Stage4Catalog:
    """Direct integer lookup of mechanical metadata and independent fold indices.

    ``usage='cv'`` accepts only an explicitly CV-enabled Stage4 manifest, the
    requested fold's matching checkpoint, and a training proof excluding that
    fold. Old deployment-only Stage3 index manifests cannot be relabelled by a
    caller. Masks forbid direct rows but do not forbid a separately generated
    external structure with the same product key.
    """
    def __init__(self, catalog_root, embedding_root, checkpoint_sha256_by_fold, *,
                 verifier=None, usage="test_deployment_only", query_fold=None,
                 denied_catalog_keys=(), denied_row_ids=(),
                 expected_catalog_manifest_sha256=None, expected_embedding_manifest_sha256=None,
                 mass_overlay=None, mass_overlay_sha256=None):
        self.root = Path(catalog_root).resolve()
        self.embedding_root = Path(embedding_root).resolve()
        self.verifier = verifier or OnceSHA256Verifier()
        self.manifest, self.manifest_sha256 = self.verifier.manifest(
            self.root / "manifest.json", expected_catalog_manifest_sha256)
        self.embedding_manifest, self.embedding_manifest_sha256 = self.verifier.manifest(
            self.embedding_root / "fold_embeddings_manifest.json", expected_embedding_manifest_sha256)
        metadata, embedded = self.manifest, self.embedding_manifest
        count = metadata.get("rows")
        if metadata.get("format_version") != 1 or type(count) is not int or count < 1:
            raise ValueError("Unsupported catalogue manifest or row count")
        if usage not in {"test_deployment_only", "cv"}:
            raise ValueError("Unsupported catalogue usage")
        # The actual Stage3 producer records shape=[N,256], not dimension=256.
        # Accept that exact declared layout, never infer/relax fold usage scope.
        dimension, shape = embedded.get("dimension"), embedded.get("shape")
        if (dimension is None and shape is None
                or dimension is not None and (type(dimension) is not int or dimension != EMBEDDING_DIM)
                or shape is not None and (not isinstance(shape, (list, tuple))
                    or list(shape) != [count, EMBEDDING_DIM] or any(type(v) is not int for v in shape))):
            raise ValueError("Embedding dimension/shape declaration mismatch")
        if (embedded.get("format") not in {STAGE4_EMBEDDING_FORMAT, "casmi26-fold-ensemble-catalogue-embeddings-v1"}
                or embedded.get("purpose") not in {"test_deployment_only", "fold_bound_cv_and_deployment"}
                or embedded.get("rows") != count
                or embedded.get("latent_vectors_averaged") is not False
                or embedded.get("candidate_db_cv_manifest_sha256") != self.manifest_sha256):
            raise ValueError("Embedding catalogue/row/independent-space provenance mismatch")
        self.count, self.usage, self.query_fold = count, usage, query_fold
        checkpoints = dict(checkpoint_sha256_by_fold)
        if not checkpoints or any(type(f) is not int or not 0 <= f < 5 or not _sha_string(h)
                                  for f, h in checkpoints.items()):
            raise ValueError("Explicit fold checkpoint SHA-256 bindings are required")
        if usage == "cv":
            if (type(query_fold) is not int or set(checkpoints) != {query_fold}
                    or embedded.get("format") != STAGE4_EMBEDDING_FORMAT
                    or embedded.get("purpose") != "fold_bound_cv_and_deployment"
                    or embedded.get("cv_use_allowed") is not True):
                raise ValueError("Deployment-only or other-fold embeddings are prohibited in CV")
        elif set(checkpoints) != set(range(5)):
            raise ValueError("Deployment requires all five independent fold spaces")
        entries = embedded.get("folds", [])
        listed_folds = [e.get("fold") for e in entries]
        if (any(type(f) is not int or not 0 <= f < 5 for f in listed_folds)
                or len(set(listed_folds)) != len(listed_folds)
                or not set(checkpoints).issubset(listed_folds)
                or (usage != "cv" and sorted(listed_folds) != list(range(5)))):
            raise ValueError("Embedding manifest lacks distinct required fold records")
        self.checkpoint_sha256_by_fold = checkpoints
        self.source_flags = dict(metadata.get("source_flags", {}))
        bits = list(self.source_flags.values())
        if (not self.source_flags or any(type(v) is not int or v < 1 or v >= 2**32 or v & (v - 1) for v in bits)
                or len(set(bits)) != len(bits)):
            raise ValueError("Source flags require distinct declared uint32 bits")
        self.arrays = {}
        for name, dtype, shape in (("masses", "<f8", (count,)), ("keys", "S14", (count,)),
                ("source_flags", "<u4", (count,)), ("np_likeness", "<f2", (count,)),
                ("formula_hashes", "<u8", (count,)), ("smiles_offsets", "<u8", (count + 1,))):
            relative = name + ".npy"
            path = self._verified_file(self.root, relative, metadata["files"][relative])
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.dtype != np.dtype(dtype) or values.shape != shape:
                raise ValueError("Catalogue array shape/dtype mismatch: " + name)
            self.arrays[name] = values
        self.smiles_path = self._verified_file(self.root, "smiles.utf8", metadata["files"]["smiles.utf8"])
        self.smiles_bytes = np.memmap(self.smiles_path, mode="r", dtype=np.uint8)
        offsets = self.arrays["smiles_offsets"]
        if offsets[0] != 0 or offsets[-1] != len(self.smiles_bytes):
            raise ValueError("Invalid catalogue UTF-8 offsets")
        mass = self.arrays["masses"]
        for start in range(0, count, 65536):
            values = mass[max(0, start - 1):start + 65536]
            if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
                raise ValueError("Catalogue masses must be finite and sorted")
        key_details = metadata["files"]["keys.npy"]
        if embedded.get("row_keys_sha256") != key_details["sha256"]:
            raise ValueError("Embedding row-key order SHA differs from the catalogue")
        self.embeddings = {}
        for fold, checkpoint in checkpoints.items():
            entry = next(e for e in entries if e["fold"] == fold)
            if entry.get("checkpoint_sha256") != checkpoint or entry.get("normalized") is not True:
                raise ValueError("Embedding checkpoint or normalization provenance mismatch")
            if usage == "cv":
                excluded = entry.get("training_provenance", {}).get("excluded_training_folds", [])
                if query_fold not in excluded:
                    raise ValueError("CV checkpoint did not exclude the current query fold")
            path = self._verified_file(self.embedding_root, entry["path"], entry)
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.dtype != np.float16 or values.shape != (count, EMBEDDING_DIM):
                raise ValueError("Fold index must be row-aligned FP16 N x 256")
            self.embeddings[fold] = values
        fp = embedded["mechanical_fingerprints"]
        path = self._verified_file(self.embedding_root, fp["path"], fp)
        self.packed_fingerprints = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.packed_fingerprints.dtype != np.uint8 or self.packed_fingerprints.shape != (count, FINGERPRINT_BYTES):
            raise ValueError("Mechanical fingerprints must be row-aligned packed4263 bits")
        self.denied_catalog_keys = frozenset(str(k) for k in denied_catalog_keys)
        self.denied_row_ids = frozenset(int(v) for v in _ids(list(denied_row_ids), count))
        self._formula_groups = OrderedDict()
        self._parquet = None
        self.mass_overlay = None
        if mass_overlay is not None:
            self.mass_overlay = CanonicalMassOverlay(mass_overlay, mass_overlay_sha256,
                base_manifest_sha256=self.manifest_sha256, masses=self.arrays["masses"],
                keys=self.arrays["keys"], smiles_reader=self._serialized_smiles,
                verifier=self.verifier, fingerprints=self.packed_fingerprints,
                np_likeness=self.arrays["np_likeness"])
            self.mass_overlay.load_embedding_patches(self.embedding_manifest_sha256, entries, checkpoints,
                fingerprint_file_sha256=fp["sha256"])
        elif mass_overlay_sha256 is not None:
            raise ValueError("A mass-overlay SHA requires its actual artifact")

    def _verified_file(self, root, relative, details):
        path = _asset(root, relative)
        size = details.get("size_bytes", details.get("bytes"))
        if type(size) is not int or size < 0:
            raise ValueError("Asset size is missing from the manifest")
        self.verifier.verify(path, details.get("sha256"), expected_bytes=size)
        return path

    def __len__(self):
        return self.count

    def row_ids(self, values, *, expected_keys=None, denied_catalog_keys=(), denied_row_ids=()):
        values = _ids(values, self.count)
        keys = self.arrays["keys"][values].astype("U14")
        if expected_keys is not None and list(keys) != list(expected_keys):
            raise ValueError("Catalogue row ID/key binding mismatch")
        forbidden_keys = self.denied_catalog_keys | frozenset(denied_catalog_keys)
        forbidden_ids = self.denied_row_ids | frozenset(int(i) for i in _ids(list(denied_row_ids), self.count))
        if any(int(i) in forbidden_ids or str(k) in forbidden_keys for i, k in zip(values, keys)):
            raise ValueError("Masked catalogue rows cannot be looked up or dynamically rescued")
        return values

    def rows(self, row_ids, *, expected_keys=None, unpack_fingerprints=False,
             include_smiles=False, **masks):
        ids = self.row_ids(row_ids, expected_keys=expected_keys, **masks)
        result = {name: np.asarray(values[ids]).copy() for name, values in self.arrays.items()
                  if name != "smiles_offsets"}
        result["catalog_row_id"] = ids.copy()
        result["keys"] = result["keys"].astype("U14")
        packed = np.asarray(self.packed_fingerprints[ids]).copy()
        if self.mass_overlay is not None:
            result["masses"] = self.mass_overlay.values(ids, result["masses"])
            result["np_likeness"] = self.mass_overlay.np_likeness(ids, result["np_likeness"])
            packed = self.mass_overlay.fingerprints(ids, packed)
        result["fingerprints"] = (np.unpackbits(packed, axis=1, bitorder="little", count=FINGERPRINT_BITS)
                                  if unpack_fingerprints else packed)
        if include_smiles:
            result["smiles"] = [self.smiles(int(i)) for i in ids]
        return result

    def smiles(self, row_id):
        ids = self.row_ids([row_id])
        return self._serialized_smiles(int(ids[0]))

    def _serialized_smiles(self, row_id):
        start, stop = self.arrays["smiles_offsets"][row_id:row_id + 2]
        if not 0 <= start <= stop <= len(self.smiles_bytes):
            raise ValueError("Selected catalogue string offsets are invalid")
        return self.smiles_bytes[int(start):int(stop)].tobytes().decode("utf-8")

    def vectors(self, fold, row_ids, *, expected_keys=None, **masks):
        ids = self.row_ids(row_ids, expected_keys=expected_keys, **masks)
        if fold not in self.embeddings:
            raise ValueError("Requested fold is not part of this bound catalogue view")
        values = np.asarray(self.embeddings[fold][ids], dtype=np.float32)
        if self.mass_overlay is not None:
            values = self.mass_overlay.fold_vectors(fold, ids, values)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(values).all() or np.any(norms <= 0) or np.any(abs(norms - 1.) > .01):
            raise ValueError("Selected learned catalogue vectors are not finite normalized rows")
        return values / norms

    def search_mass(self, neutral_mass, ppm=15.0, **masks):
        if not math.isfinite(neutral_mass) or neutral_mass <= 0 or not math.isfinite(ppm) or ppm < 0:
            raise ValueError("Mass search needs positive mass and nonnegative finite ppm")
        if self.mass_overlay is not None:
            ids = self.mass_overlay.search_mass(self.arrays["masses"], neutral_mass, ppm)
        else:
            delta = neutral_mass * ppm * 1e-6
            mass = self.arrays["masses"]
            start = np.searchsorted(mass, neutral_mass - delta, side="left")
            stop = np.searchsorted(mass, neutral_mass + delta, side="right")
            ids = np.arange(start, stop, dtype=np.int64)
        denied_keys = self.denied_catalog_keys | frozenset(masks.get("denied_catalog_keys", ()))
        denied_ids = self.denied_row_ids | frozenset(masks.get("denied_row_ids", ()))
        keys = self.arrays["keys"][ids].astype("U14")
        return ids[[int(i) not in denied_ids and k not in denied_keys for i, k in zip(ids, keys)]]

    def identity_records(self, row_ids, **masks):
        """Export byte-bound identity *claims*, not an invented semantics proof.

        A writer may promote these to trusted identities only after checking an
        actual producer identity-source binding, or performing the official
        canonicalization itself once. Version text alone is insufficient.
        """
        values = self.rows(row_ids, include_smiles=True, **masks)
        files = self.manifest["files"]
        return {"catalog_manifest_sha256": self.manifest_sha256,
            "identity_method": self.manifest.get("identity"),
            "producer_rdkit_version": self.manifest.get("rdkit_version"),
            "mechanical_assets_sha256": {name: files[name]["sha256"] for name in
                ("keys.npy", "smiles.utf8", "smiles_offsets.npy")},
            "producer_identity_semantics_sha256": self.manifest.get("official_identity_source_sha256"),
            "identity_semantics_binding_independently_verified": False,
            "records": [{"catalog_row_id": int(i), "smiles": text, "official_key": str(key)}
                for i, text, key in zip(values["catalog_row_id"], values["smiles"], values["keys"])]}

    def candidate_records(self, row_ids, *, include_formulas=True, **masks):
        """Materialize only requested rows without recomputing chemical identity."""
        values = self.rows(row_ids, include_smiles=True, **masks)
        formulas = self.formulas(row_ids, **masks) if include_formulas else [None] * len(values["keys"])
        return [{"catalog_row_id": int(row), "key": str(key), "smiles": text,
                 "exact_mass": float(mass), "np_likeness": float(np_score),
                 "source_flags": int(flags), "formula": formula, "origin": "catalog"}
                for row, key, text, mass, np_score, flags, formula in zip(values["catalog_row_id"],
                    values["keys"], values["smiles"], values["masses"], values["np_likeness"],
                    values["source_flags"], formulas)]

    def formulas(self, row_ids, **masks):
        """Read original formula strings by Parquet row group, never via RDKit.

        At most two mechanical row groups are retained; no N-row dict is built.
        The compact formula hash is not treated as exact formula identity.
        """
        ids = self.row_ids(row_ids, **masks)
        if self._parquet is None:
            import pyarrow.parquet as pq
            path = self._verified_file(self.root, "structures.parquet", self.manifest["files"]["structures.parquet"])
            self._parquet = pq.ParquetFile(path)
            if not {"tautomer_inchikey14", "molecular_formula"} <= set(self._parquet.schema_arrow.names):
                raise ValueError("Formula table lacks row identity binding columns")
            sizes = [self._parquet.metadata.row_group(i).num_rows for i in range(self._parquet.num_row_groups)]
            self._formula_offsets = np.r_[0, np.cumsum(sizes)]
            if self._formula_offsets[-1] != self.count:
                raise ValueError("Formula row groups do not align with catalogue rows")
        group_ids = np.searchsorted(self._formula_offsets[1:], ids, side="right")
        output = [None] * len(ids)
        for group in np.unique(group_ids):
            group = int(group)
            if group not in self._formula_groups:
                table = self._parquet.read_row_group(group, columns=["tautomer_inchikey14", "molecular_formula"])
                begin, end = self._formula_offsets[group:group + 2]
                actual_keys = table["tautomer_inchikey14"].to_pylist()
                expected_keys = self.arrays["keys"][int(begin):int(end)].astype("U14").tolist()
                if actual_keys != expected_keys:
                    raise ValueError("Formula metadata row identities do not match the catalogue")
                self._formula_groups[group] = table["molecular_formula"].to_pylist()
                if len(self._formula_groups) > 2:
                    self._formula_groups.popitem(last=False)
            values = self._formula_groups[group]
            self._formula_groups.move_to_end(group)
            selected = np.flatnonzero(group_ids == group)
            for at in selected:
                output[int(at)] = values[int(ids[at] - self._formula_offsets[group])]
        return self.mass_overlay.formulas(ids, output) if self.mass_overlay is not None else output

    def report(self):
        return {"rows": self.count, "folds": sorted(self.embeddings), "usage": self.usage,
            "query_fold": self.query_fold, "catalog_manifest_sha256": self.manifest_sha256,
            "embedding_manifest_sha256": self.embedding_manifest_sha256,
            "source_flags": self.source_flags, "latent_vectors_averaged": False,
            "read_only_mmaps": True, "known_candidates_require_rdkit": False,
            "mass_overlay": self.mass_overlay.report() if self.mass_overlay is not None else None,
            "integrity": self.verifier.report()}
