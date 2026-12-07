"""CPU-only Stage4 query preparation, with immutable on-disk evidence reuse.

The parent owns CUDA. Spawned workers open their own read-only mmap/SQLite and
spectral handles once; only query observations and result descriptors use IPC.
The v6 virtual search is deliberately a NEW deterministic work policy, not a
claim of equivalence to the old machine-speed-dependent two-second deadline.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass
import ast
import base64
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import numbers
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

FORMAT = "casmi26-stage4-cpu-evidence-v6"
VIRTUAL_POLICY = "deterministic_bounded_work_v1"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS", "VECLIB_MAXIMUM_THREADS")
EXECUTION_OPTIONS = frozenset({"chemistry_workers", "chemistry_parallel_backend",
    "chemistry_cache_root", "graph_cache_root", "cache_directory"})
SOURCE_NAMES = ("pipeline/stage4_parallel.py", "pipeline/stage2.py",
    "pipeline/stage4_features.py", "pipeline/stage4_evaluation.py",
    "retrieval/stage4_catalog.py", "retrieval/spectral_library.py",
    "denovo/virtual_np_expansion.py", "analog/analog_propagation.py",
    "analog/transformations.py", "chemistry/mol_utils.py",
    "chemistry/official_identity.py", "chemistry/adducts.py",
    "chemistry/mass_triangulation.py", "reranker/metfrag_shield.py")
_WORKER = None
_ENV_OWNER = None
_NONFINITE = "__stage4_v6_nonfinite_float__"
EVIDENCE_KINDS = frozenset({"prepare", "fragment", "reaction", "stage2", "fragment_record",
    "reaction_primitive", "normalization", "np_descriptor", "official_identity"})
COMPATIBLE_PURE_KINDS = EVIDENCE_KINDS - {"prepare", "fragment"}
SOURCE11_IMPLEMENTATIONS_SHA256 = "a102cac4f93c01f47521c1048503e7aa8841144b061dd108a4c801475d26186b"
SOURCE11_PURE_SEMANTICS_SHA256 = "f1b0127a3c56a6427e8703c067a8df1544758e6b2a92560953981b7c48c8cef0"


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Evidence mappings require string keys")
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=lambda x: _encoded(x))
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        if not math.isfinite(float(value)):
            return {_NONFINITE: "nan" if math.isnan(float(value)) else "inf" if float(value) > 0 else "-inf"}
        return float(value)
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    raise TypeError("Evidence accepts JSON-safe observations, not live model/library objects")


def _restore_json(value):
    if isinstance(value, dict):
        if set(value) == {_NONFINITE}:
            if value[_NONFINITE] not in {"nan", "inf", "-inf"}: raise ValueError("Invalid unavailable-measurement encoding")
            return float(value[_NONFINITE])
        return {key: _restore_json(item) for key, item in value.items()}
    if isinstance(value, list): return [_restore_json(item) for item in value]
    return value


def _nonfinite_configuration(value):
    if isinstance(value, numbers.Real) and not isinstance(value, bool): return not math.isfinite(float(value))
    if isinstance(value, dict): return any(_nonfinite_configuration(v) for v in value.values())
    if isinstance(value, (list, tuple)): return any(_nonfinite_configuration(v) for v in value)
    return False


def _encoded(value):
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _safe_directory(path):
    path = Path(path).absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError("Evidence paths cannot contain symlinks")
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def implementation_binding():
    from rdkit import rdBase
    root = Path(__file__).resolve().parents[1]
    versions = {}
    for name in ("numpy", "numba", "polars", "pyarrow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"format": FORMAT, "rdkit": rdBase.rdkitVersion,
        "versions": versions, "sources": {name: _sha(root / name) for name in SOURCE_NAMES}}


def compatible_implementation_binding(source_binding, *, current=None):
    """Recover only the exact retained Source11 CPU producer's namespace.

    The properties overlay changes pool membership and ranking, not any of
    these pure computations. All transitive scientific dependency files used
    by the adopted kinds must still be byte-identical. Runtime/package values
    remain exact cache-key inputs, so a different RDKit/backend cannot hit.
    """
    if not source_binding:
        return None
    if not isinstance(source_binding, dict) or _digest(source_binding) != SOURCE11_IMPLEMENTATIONS_SHA256:
        raise ValueError("Pure evidence reuse requires the exact immutable Source11 source map")
    from src.pipeline.stage4_evaluation import inference_implementation_binding
    actual = inference_implementation_binding()
    plumbing = {"pipeline/stage4_evaluation.py", "pipeline/stage4_parallel.py",
        "retrieval/stage4_catalog.py", "denovo/virtual_np_expansion.py",
        "inference/stage4_runtime.py", "inference/stage4_mechanical_cache.py",
        "models/jestr_mist_retriever.py"}
    if set(actual) != set(source_binding) or any(actual[name] != source_binding[name]
            for name in actual if name not in plumbing):
        raise ValueError("A Source11 pure-evidence scientific dependency changed")
    if _pure_semantics_sha256() != SOURCE11_PURE_SEMANTICS_SHA256:
        raise ValueError("The exact Source11 pure chemistry or evidence codec implementation changed")
    result = dict(current or implementation_binding())
    result["sources"] = {name: source_binding[name] for name in SOURCE_NAMES}
    return result


def _pure_semantics_sha256():
    tree = ast.parse(Path(__file__).read_text())
    signatures = {}
    for name in ("_jsonable", "_restore_json", "_encoded", "_digest", "load_result",
            "ReactionResultCache.enumerate", "PrimitiveChemistryCache.install", "_persistent_fragment_shield"):
        node = tree
        for component in name.split("."):
            node = next(item for item in node.body if isinstance(item, (ast.FunctionDef, ast.ClassDef))
                and item.name == component)
        signatures[name] = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    return _digest(signatures)


class EvidenceCache:
    """Single-flight immutable JSON records; a partial file is never a hit."""
    def __init__(self, root, binding, *, compatible_bindings=()):
        self.root = _safe_directory(root)
        self.binding = _jsonable(binding)
        self.compatible_bindings = [_jsonable(value) for value in compatible_bindings]
        self.origin_reuse_counts = {}
        self.origin_binding_sha256 = sorted({_digest(value) for value in self.compatible_bindings})

    def _compatible_hit(self, kind, inputs, requested_binding):
        # Reuse the ORIGINAL immutable leaf and provenance. Never write old
        # evidence under a new implementation's key, nor adopt derived pools.
        if kind not in COMPATIBLE_PURE_KINDS:
            return None
        for implementation in self.compatible_bindings:
            binding = {"kind": kind, "implementation": implementation, "inputs": _jsonable(inputs)}
            key = _digest(binding)
            target = self.root / kind / key[:2] / (key + ".json")
            if not target.exists():
                continue
            descriptor = _descriptor(target, kind, key, cache_hit=True)
            payload = load_result(descriptor)
            if _digest(payload["input_binding"]) != _digest(binding):
                raise ValueError("Compatible evidence origin binding mismatch")
            self.origin_reuse_counts[kind] = self.origin_reuse_counts.get(kind, 0) + 1
            return {**descriptor, "origin_preserving_reuse": {
                "policy": "exact_source11_unchanged_pure_chemistry_v1",
                "original_input_binding_sha256": key,
                "original_implementation_sha256": _digest(implementation),
                "original_file_sha256": descriptor["sha256"],
                "requested_input_binding_sha256": _digest(requested_binding),
                "original_bytes_rewritten": False}}
        return None

    def report(self):
        return {"compatible_pure_evidence_reuse_counts": dict(self.origin_reuse_counts),
            "compatible_origin_binding_sha256": self.origin_binding_sha256,
            "derived_prepare_or_fragment_adoption_allowed": False,
            "original_bytes_rewritten": False}

    def get_or_compute(self, kind, inputs, compute):
        if kind not in EVIDENCE_KINDS:
            raise ValueError("Unknown evidence kind")
        binding = {"kind": kind, "implementation": self.binding, "inputs": _jsonable(inputs)}
        key = _digest(binding)
        directory = _safe_directory(self.root / kind / key[:2])
        target = directory / (key + ".json")
        lock = directory / (key + ".lock")
        if lock.is_symlink() or target.is_symlink():
            raise ValueError("Evidence leaves cannot be symlinks")
        with lock.open("a+b") as handle:
            os.chmod(lock, 0o600)
            fcntl.flock(handle, fcntl.LOCK_EX)
            if target.exists():
                descriptor = _descriptor(target, kind, key, cache_hit=True)
                payload = load_result(descriptor)
                if _digest(payload["input_binding"]) != _digest(binding):
                    raise ValueError("Evidence cache binding mismatch")
                return descriptor
            compatible = self._compatible_hit(kind, inputs, binding)
            if compatible is not None:
                return compatible
            payload = {"input_binding": binding, "result": _jsonable(compute())}
            envelope = {"format": FORMAT, "kind": kind, "key": key,
                "payload_sha256": _digest(payload), "payload": payload}
            fd, temporary = tempfile.mkstemp(prefix=key + ".", suffix=".pending", dir=directory)
            try:
                with os.fdopen(fd, "wb") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    stream.write(_encoded(envelope) + b"\n")
                    stream.flush(); os.fsync(stream.fileno())
                os.replace(temporary, target)
                dfd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try: os.fsync(dfd)
                finally: os.close(dfd)
            finally:
                if os.path.exists(temporary): os.unlink(temporary)
            return _descriptor(target, kind, key, cache_hit=False)


def _descriptor(path, kind, key, *, cache_hit):
    return {"format": FORMAT, "kind": kind, "key": key, "path": str(path),
        "sha256": _sha(path), "bytes": path.stat().st_size, "cache_hit": cache_hit}


def load_result(descriptor):
    path = Path(descriptor["path"])
    if (descriptor.get("format") != FORMAT or descriptor.get("kind") not in EVIDENCE_KINDS
            or path.is_symlink() or not path.is_file() or path.name != descriptor.get("key", "") + ".json"):
        raise ValueError("Invalid evidence descriptor")
    for parent in path.parents:
        if parent.is_symlink(): raise ValueError("Evidence parent cannot be a symlink")
    raw = path.read_bytes()
    if len(raw) != descriptor["bytes"] or hashlib.sha256(raw).hexdigest() != descriptor["sha256"]:
        raise ValueError("Evidence descriptor bytes changed")
    envelope = json.loads(raw)
    payload = envelope.get("payload")
    if (envelope.get("format") != FORMAT or envelope.get("kind") != descriptor["kind"]
            or envelope.get("key") != descriptor["key"] or _digest(payload) != envelope.get("payload_sha256")
            or _digest(payload["input_binding"]) != descriptor["key"]):
        raise ValueError("Evidence payload identity or digest mismatch")
    return _restore_json(payload)


def load_prepared_result(descriptor):
    if descriptor.get("kind") != "prepare": raise ValueError("Expected prepared-query evidence")
    return load_result(descriptor)["result"]


def load_fragment_result(descriptor):
    if descriptor.get("kind") != "fragment": raise ValueError("Expected fragmentation evidence")
    return load_result(descriptor)["result"]


@dataclass(frozen=True)
class CPUWorkerDescriptor:
    catalog_root: str
    library_root: str
    cache_root: str
    catalog_manifest_sha256: str
    library_manifest_sha256: str
    stage2_config: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    graph_cache_root: str | None = None
    source_binding: dict = field(default_factory=dict)
    mass_overlay: str | None = None
    mass_overlay_sha256: str | None = None
    compatible_source_binding: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("catalog_root", "library_root", "cache_root"):
            if not isinstance(getattr(self, name), str) or not Path(getattr(self, name)).is_absolute():
                raise ValueError("CPU worker assets/cache need absolute paths")
        for value in (self.catalog_manifest_sha256, self.library_manifest_sha256):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("CPU workers require exact source manifest SHA-256")
        if _nonfinite_configuration(self.stage2_config) or _nonfinite_configuration(self.options):
            raise ValueError("Scientific execution options must be finite")
        if (self.mass_overlay is None) != (self.mass_overlay_sha256 is None):
            raise ValueError("The canonical properties overlay path and SHA must be supplied together")
        if self.mass_overlay is not None and (not Path(self.mass_overlay).is_absolute()
                or len(self.mass_overlay_sha256) != 64 or any(c not in '0123456789abcdef' for c in self.mass_overlay_sha256)):
            raise ValueError("Canonical properties overlay requires an absolute path and exact SHA")
        _encoded(asdict(self))


def _mechanical_catalogue(root, expected_manifest_sha256, *, mass_overlay=None, mass_overlay_sha256=None):
    """Open only mechanical catalogue arrays, never the five learned matrices."""
    import numpy as np
    from src.retrieval.stage4_catalog import Stage4Catalog, OnceSHA256Verifier

    class MechanicalCatalogue(Stage4Catalog):
        def __init__(self):
            self.root = Path(root).resolve(); self.directory = self.root
            self.verifier = OnceSHA256Verifier()
            self.manifest, self.manifest_sha256 = self.verifier.manifest(self.root / "manifest.json", expected_manifest_sha256)
            self.count = self.manifest.get("rows")
            if self.manifest.get("format_version") != 1 or type(self.count) is not int or self.count < 1:
                raise ValueError("Invalid mechanical catalogue manifest")
            self.arrays = {}
            for name, dtype, shape in (("masses", "<f8", (self.count,)), ("keys", "S14", (self.count,)),
                    ("source_flags", "<u4", (self.count,)), ("np_likeness", "<f2", (self.count,)),
                    ("formula_hashes", "<u8", (self.count,)), ("smiles_offsets", "<u8", (self.count + 1,))):
                relative = name + ".npy"
                path = self._verified_file(self.root, relative, self.manifest["files"][relative])
                values = np.load(path, mmap_mode="r", allow_pickle=False)
                if values.dtype != np.dtype(dtype) or values.shape != shape:
                    raise ValueError("Mechanical catalogue mmap shape/dtype mismatch")
                self.arrays[name] = values
                setattr(self, name, values)
            self.smiles_path = self._verified_file(self.root, "smiles.utf8", self.manifest["files"]["smiles.utf8"])
            self.smiles_bytes = np.memmap(self.smiles_path, mode="r", dtype=np.uint8)
            if self.smiles_offsets[0] != 0 or self.smiles_offsets[-1] != len(self.smiles_bytes):
                raise ValueError("Mechanical catalogue offsets mismatch")
            for start in range(0, self.count, 65536):
                values = self.masses[max(0, start - 1):start + 65536]
                if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
                    raise ValueError("Mechanical masses must be finite and sorted")
            self.denied_catalog_keys = frozenset(); self.denied_row_ids = frozenset()
            self._formula_groups = OrderedDict(); self._parquet = None
            self.mass_overlay = None
            if mass_overlay is not None:
                from src.retrieval.stage4_catalog import CanonicalMassOverlay
                self.mass_overlay = CanonicalMassOverlay(mass_overlay, mass_overlay_sha256,
                    base_manifest_sha256=self.manifest_sha256, masses=self.masses, keys=self.keys,
                    smiles_reader=self.smiles, verifier=self.verifier, np_likeness=self.np_likeness)

        def candidate_records(self, row_ids, *, include_formulas=True, **masks):
            ids = self.row_ids(row_ids, **masks)
            formulas = self.formulas(ids, **masks) if include_formulas else [None] * len(ids)
            masses = self.mass_overlay.values(ids) if self.mass_overlay is not None else self.masses[ids]
            np_scores = (self.mass_overlay.np_likeness(ids, self.np_likeness[ids])
                if self.mass_overlay is not None else self.np_likeness[ids])
            return [{"catalog_row_id": int(i), "key": self.keys[i].decode("ascii"), "smiles": self.smiles(int(i)),
                "exact_mass": float(mass), "np_likeness": float(np_score),
                "source_flags": int(self.source_flags[i]), "formula": formula, "origin": "catalog"}
                for i, formula, mass, np_score in zip(ids, formulas, masses, np_scores)]

        def report(self):
            return {"read_only_mmaps": all(isinstance(v, np.memmap) and not v.flags.writeable for v in self.arrays.values()),
                "learned_embeddings_opened": False, "fingerprints_opened": False,
                "catalog_manifest_sha256": self.manifest_sha256, "integrity": self.verifier.report(),
                "canonical_properties_overlay": self.mass_overlay.report() if self.mass_overlay is not None else None}

    return MechanicalCatalogue()


class ReactionResultCache:
    """Full observed-input exact memoization; never bypasses parent eligibility."""
    def __init__(self, root, binding, enumerate_function, *, compatible_bindings=()):
        self.cache = EvidenceCache(root, binding, compatible_bindings=compatible_bindings)
        self.enumerate_function = enumerate_function
        self.calls = self.cache_hits = 0
        self.last_call_eligible = None
        self.primitives = None
        self._installed = []

    def enumerate(self, *args, **kwargs):
        inputs = {"args": args, "kwargs": kwargs}
        self.calls += 1
        def compute():
            before = self.primitives.calls.get("reaction_primitive", 0) if self.primitives is not None else 0
            products = self.enumerate_function(*args, **kwargs)
            eligible = (self.primitives.calls.get("reaction_primitive", 0) > before) if self.primitives is not None else True
            return {"products": products, "eligible_reaction_call": eligible}
        descriptor = self.cache.get_or_compute("reaction", inputs, compute)
        self.cache_hits += int(descriptor["cache_hit"])
        result = load_result(descriptor)["result"]
        self.last_call_eligible = result["eligible_reaction_call"]
        return result["products"]

    def uninstall(self):
        for module, name, wrapper, original in reversed(self._installed):
            if getattr(module, name) is wrapper: setattr(module, name, original)
        if self.primitives is not None: self.primitives.uninstall()


class PrimitiveChemistryCache:
    """Only pure chemistry is shared; every view redoes observed score arithmetic.

RDKit product graphs retain all properties and atom ordering. The literal
official identity operation is cached separately from Enumerate/PickCanonical.
Neither parent confidence nor a query's reference permissions enters a pure
primitive result; those remain in the unchanged enclosing inference code.
"""
    def __init__(self, root, binding, *, compatible_bindings=()):
        self.cache = EvidenceCache(Path(root) / "primitives", binding, compatible_bindings=compatible_bindings)
        self.calls = {}; self.cache_hits = {}; self._installed = []

    def _result(self, kind, inputs, compute):
        self.calls[kind] = self.calls.get(kind, 0) + 1
        descriptor = self.cache.get_or_compute(kind, inputs, compute)
        self.cache_hits[kind] = self.cache_hits.get(kind, 0) + int(descriptor["cache_hit"])
        return load_result(descriptor)["result"]

    def _patch(self, module, name, wrapper):
        previous = getattr(module, name)
        original = getattr(previous, "_stage4_original", previous)
        wrapper._stage4_original = original
        setattr(module, name, wrapper)
        self._installed.append((module, name, wrapper, original))

    def install(self):
        from rdkit import Chem
        import src.analog.analog_propagation as analog
        import src.chemistry.mol_utils as mol_utils
        import src.chemistry.official_identity as official
        original_single = getattr(analog._apply_single, "_stage4_original", analog._apply_single)
        original_normalize = getattr(analog.normalize_smiles, "_stage4_original", analog.normalize_smiles)
        original_np = getattr(analog.natural_product_heuristic_score, "_stage4_original", analog.natural_product_heuristic_score)
        original_official = getattr(official.canonicalize_smiles_to_ik14, "_stage4_original", official.canonicalize_smiles_to_ik14)

        def apply_single(molecule, spec, limit, max_heavy_atoms):
            binary = molecule.ToBinary(Chem.PropertyPickleOptions.AllProps)
            def compute():
                return {"products": [{"molecule": base64.b64encode(product.ToBinary(Chem.PropertyPickleOptions.AllProps)).decode("ascii"),
                    "smiles": text} for product, text in original_single(molecule, spec, limit, max_heavy_atoms)]}
            result = self._result("reaction_primitive", {"parent_molecule_binary": base64.b64encode(binary).decode("ascii"),
                "rule": asdict(spec), "limit": limit, "max_heavy_atoms": max_heavy_atoms}, compute)
            for product in result["products"]:
                molecule = Chem.Mol(base64.b64decode(product["molecule"], validate=True))
                if molecule is None: raise ValueError("Immutable reaction product could not be restored")
                yield molecule, product["smiles"]

        def normalize(text):
            if not isinstance(text, str): return original_normalize(text)
            result = self._result("normalization", {"exact_smiles": text}, lambda: {"record": asdict(original_normalize(text))})
            return mol_utils.MoleculeRecord(**result["record"])

        def np_descriptor(text):
            return self._result("np_descriptor", {"exact_smiles": text}, lambda: {"score": original_np(text)})["score"]

        def official_identity(text):
            official.assert_rdkit_version()  # Required even on a disk-cache hit.
            if not isinstance(text, str): return original_official(text)
            return self._result("official_identity", {"exact_smiles": text}, lambda: {"key": original_official(text)})["key"]

        self._patch(analog, "_apply_single", apply_single)
        self._patch(analog, "normalize_smiles", normalize)
        self._patch(mol_utils, "normalize_smiles", normalize)
        self._patch(analog, "natural_product_heuristic_score", np_descriptor)
        self._patch(official, "canonicalize_smiles_to_ik14", official_identity)
        for name in ("src.pipeline.stage4_evaluation", "src.denovo.virtual_np_expansion", "src.denovo.test_network_overlay"):
            module = sys.modules.get(name)
            if module is not None and hasattr(module, "canonicalize_smiles_to_ik14"):
                self._patch(module, "canonicalize_smiles_to_ik14", official_identity)
        return self

    def uninstall(self):
        for module, name, wrapper, original in reversed(self._installed):
            if getattr(module, name) is wrapper: setattr(module, name, original)

    def report(self):
        return {"calls": dict(self.calls), "cache_hits": dict(self.cache_hits),
            "score_arithmetic_cached": False, "tautomer_limits_changed": False,
            "official_identity_substituted_with_stage1_key": False,
            "origin_preserving_evidence": self.cache.report()}


def install_reaction_cache(root, binding, *, compatible_bindings=()):
    import src.analog.analog_propagation as analog
    original = getattr(analog.enumerate_analog_candidates, "_stage4_original", analog.enumerate_analog_candidates)
    cache = ReactionResultCache(root, binding, original, compatible_bindings=compatible_bindings)
    cache.primitives = PrimitiveChemistryCache(root, binding, compatible_bindings=compatible_bindings).install()
    def enumerate_cached(*args, **kwargs): return cache.enumerate(*args, **kwargs)
    enumerate_cached._stage4_original = original
    enumerate_cached._stage4_reaction_cache = cache
    analog.enumerate_analog_candidates = enumerate_cached
    cache._installed.append((analog, "enumerate_analog_candidates", enumerate_cached, original))
    network = sys.modules.get("src.denovo.test_network_overlay")
    if network is not None:
        previous = getattr(network, "enumerate_analog_candidates", original)
        previous = getattr(previous, "_stage4_original", previous)
        network.enumerate_analog_candidates = enumerate_cached
        cache._installed.append((network, "enumerate_analog_candidates", enumerate_cached, previous))
    return cache


class DeterministicVirtualNPExpander:
    """Finite per-view parent selection with round-robin rule work, v6 only."""
    def __init__(self, original):
        self.original = original
        self.index, self.database, self.specs = original.index, original.database, original.specs

    def expand(self, target_neutral_mass, *, excluded_seed_keys=(), denied_catalog_keys=(),
            excluded_product_keys=(), query_spectra=None, parent_ppm=12., product_ppm=10.,
            max_parent_rows=8, max_reaction_calls=64, max_seed_hits_per_rule=128,
            max_candidates=128, max_products_per_transform=8, max_heavy_atoms=128, **unknown):
        import numpy as np
        from src.analog.analog_propagation import enumerate_analog_candidates
        from src.chemistry.official_identity import canonicalize_smiles_to_ik14
        if unknown:
            raise ValueError("Deterministic virtual policy rejects clock/deadline or unknown options")
        target = float(target_neutral_mass)
        if not math.isfinite(target) or target <= 0 or not 0 < parent_ppm <= 12 or not 0 < product_ppm <= 10:
            raise ValueError("Invalid deterministic virtual mass limits")
        for value in (max_parent_rows, max_reaction_calls, max_seed_hits_per_rule, max_candidates,
                      max_products_per_transform, max_heavy_atoms):
            if type(value) is not int or value < 1: raise ValueError("Virtual work bounds must be positive integers")
        started = time.monotonic()
        blocked = set(map(str, excluded_seed_keys)); denied = set(map(str, denied_catalog_keys)); products_denied = set(map(str, excluded_product_keys))
        audit = {**self.index.audit(), "budget_type": VIRTUAL_POLICY, "max_parent_rows": max_parent_rows,
            "max_reaction_calls": max_reaction_calls, "selected_rules": len(self.specs),
            "elementary_rules": sum(not s.steps for s in self.specs), "composed_rules": sum(bool(s.steps) for s in self.specs),
            "candidate_mass_ppm": product_ppm, "seed_window_ppm": parent_ppm,
            "seed_window_ppm_reference": "expected_parent_mass", "seed_hits_in_windows": 0,
            "excluded_seed_hits": 0, "seed_hit_cap_applied": False, "parent_rows_executed": 0,
            "reaction_calls": 0, "enumeration_calls": 0, "mass_incompatible_seed_hits": 0,
            "eligibility_rejected_enumerations": 0, "deadline_reached": False, "candidate_cap_reached": False,
            "wallclock_selects_candidates": False, "work_order": "round_robin_rules_over_view_eligible_np_sorted_parents"}
        by_rule = []
        parent_rows = set()
        for spec in self.specs:
            center = target - spec.delta_mass
            rows = []
            if center > 0:
                width = center * parent_ppm * 1e-6
                lo = int(np.searchsorted(self.index.masses, center - width, side="left"))
                hi = int(np.searchsorted(self.index.masses, center + width, side="right"))
                audit["seed_hits_in_windows"] += hi - lo
                eligible = []
                for position in range(lo, hi):
                    row = int(self.index.row_ids[position]); key = self.database.keys[row]
                    key = key.decode("ascii") if isinstance(key, (bytes, np.bytes_)) else str(key)
                    if key in blocked:
                        audit["excluded_seed_hits"] += 1
                        continue
                    if abs(float(self.index.masses[position]) + spec.delta_mass - target) / target * 1e6 > product_ppm:
                        audit["mass_incompatible_seed_hits"] += 1
                        continue
                    eligible.append((position, row))
                if len(eligible) > max_seed_hits_per_rule:
                    eligible.sort(key=lambda item: (abs(float(self.index.masses[item[0]]) - center), item[1]))
                    eligible = eligible[:max_seed_hits_per_rule]; audit["seed_hit_cap_applied"] = True
                for _, row in eligible:
                    rows.append(row); parent_rows.add(row)
            by_rule.append((spec, rows))
        from src.denovo.virtual_np_expansion import _np_scores
        score_rows = sorted(parent_rows)
        scores = dict(zip(score_rows, _np_scores(self.database, score_rows)))
        selected = sorted(parent_rows, key=lambda row: (-float(scores[row]), row))[:max_parent_rows]
        selected_set = set(selected)
        rule_rows = [(spec, sorted((r for r in rows if r in selected_set), key=lambda r: selected.index(r))) for spec, rows in by_rule]
        candidates = {}; executed = set(); attempted_rules = set()
        for depth in range(len(selected)):
            for spec, rows in rule_rows:
                if depth >= len(rows): continue
                if audit["reaction_calls"] >= max_reaction_calls: break
                row = rows[depth]; parent_key = self.database.keys[row]
                parent_key = parent_key.decode("ascii") if isinstance(parent_key, (bytes, np.bytes_)) else str(parent_key)
                audit["enumeration_calls"] += 1
                products = enumerate_analog_candidates(self.database.smiles(row), target, transforms=[spec.id],
                    ppm_tolerance=product_ppm, max_products_per_transform=max_products_per_transform,
                    max_intermediates=max_products_per_transform, max_candidates=max_candidates,
                    max_heavy_atoms=max_heavy_atoms, query_spectra=query_spectra)
                reaction_cache = getattr(enumerate_analog_candidates, "_stage4_reaction_cache", None)
                if reaction_cache is None or reaction_cache.last_call_eligible is True:
                    audit["reaction_calls"] += 1; executed.add(row); attempted_rules.add(spec.id)
                else:
                    audit["eligibility_rejected_enumerations"] += 1
                for product in products:
                    key = canonicalize_smiles_to_ik14(product["smiles"])
                    if not key or key == parent_key or key in products_denied: continue
                    steps = list(spec.steps or (spec.id,))
                    item = {**product, "key": key, "tautomer_inchikey14": key,
                        "candidate_source": "virtual_np", "origin": "virtual_np", "catalog_row_id": None,
                        "catalog_lookup_permitted": False, "product_catalog_key_denied": key in denied,
                        "parent_key": parent_key, "parent_catalog_row_id": row,
                        "parent_source_flags": int(self.database.source_flags[row]),
                        "parent_np_source_flags": int(self.database.source_flags[row]) & self.index.source_mask,
                        "transform_steps": steps, "reaction_step_count": len(steps),
                        "virtual_route_prior": 1. / len(steps), "is_virtual_np": True}
                    old = candidates.get(key)
                    if old is None or (len(steps), row, spec.id) < (old["reaction_step_count"], old["parent_catalog_row_id"], old["transform_id"]):
                        candidates[key] = item
                if len(candidates) >= max_candidates:
                    audit["candidate_cap_reached"] = True; break
            if audit["reaction_calls"] >= max_reaction_calls or audit["candidate_cap_reached"]: break
        result = sorted(candidates.values(), key=lambda item: (-item["virtual_route_prior"], abs(item["mass_error_ppm"]), item["key"]))[:max_candidates]
        audit.update(parent_rows_executed=len(executed), rules_executed=len(attempted_rules),
            generated_unique_candidates=len(result), elapsed_seconds=time.monotonic() - started,
            excluded_seed_keys=len(blocked), parent_row_cap_applied=len(parent_rows) > max_parent_rows,
            reaction_work_cap_reached=audit["reaction_calls"] >= max_reaction_calls)
        audit["seed_hit_cap_after_view_and_product_mass_exclusions"] = True
        return {"candidates": result, "audit": audit}


def _worker_initialize(descriptor, implementation, worker_session_root=None):
    global _WORKER
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in THREAD_ENV: os.environ[name] = "1"
    from src.inference.stage4_bundle import block_python_ip_network
    guard = block_python_ip_network()
    if implementation_binding() != implementation:
        raise ValueError("CPU worker implementation differs from the parent source/version binding")
    from src.retrieval.stage4_catalog import OnceSHA256Verifier, _asset
    from src.retrieval.spectral_library import SpectrumLibrary
    from src.denovo.virtual_np_expansion import NaturalProductSeedIndex, VirtualNPExpander
    from src.pipeline.stage4_evaluation import DynamicCandidateChemistry
    from src.reranker.metfrag_shield import MetFragShield
    spec = CPUWorkerDescriptor(**descriptor)
    catalog = _mechanical_catalogue(spec.catalog_root, spec.catalog_manifest_sha256,
        mass_overlay=spec.mass_overlay, mass_overlay_sha256=spec.mass_overlay_sha256)
    verifier = OnceSHA256Verifier()
    root = Path(spec.library_root)
    manifest, _ = verifier.manifest(root / "manifest.json", spec.library_manifest_sha256)
    entries = manifest["files"]
    entries = entries if isinstance(entries, dict) else {row["name"]: row for row in entries}
    for name in ("metadata.parquet", "mz.npy", "intensity.npy", "entropy_intensity.npy", "offsets.npy",
                 "mass_order.npy", "sorted_masses.npy", "row_id_to_index.npy"):
        details = entries[name]
        verifier.verify(_asset(root, name), details["sha256"], expected_bytes=details.get("size_bytes", details.get("bytes")))
    library = SpectrumLibrary(root)
    options = {k: v for k, v in spec.options.items() if k not in EXECUTION_OPTIONS}
    if options.get("virtual_execution_policy", VIRTUAL_POLICY) != VIRTUAL_POLICY:
        raise ValueError("CPU v6 preparation requires its declared deterministic virtual policy")
    cache_binding = {"implementation": implementation, "declared_source_binding": spec.source_binding,
        "catalog_manifest_sha256": spec.catalog_manifest_sha256, "library_manifest_sha256": spec.library_manifest_sha256,
        "stage2_config": spec.stage2_config, "options": options,
        "canonical_properties_overlay_sha256": spec.mass_overlay_sha256}
    old_implementation = compatible_implementation_binding(spec.compatible_source_binding, current=implementation)
    old_binding = None
    if old_implementation is not None:
        old_binding = {k:v for k,v in cache_binding.items() if k != "canonical_properties_overlay_sha256"}
        old_binding["implementation"] = old_implementation
        old_binding["declared_source_binding"] = spec.compatible_source_binding
    cache = EvidenceCache(spec.cache_root, cache_binding,
        compatible_bindings=[old_binding] if old_binding is not None else [])
    reaction_cache = install_reaction_cache(Path(spec.cache_root) / "mechanical_reactions", implementation,
        compatible_bindings=[old_implementation] if old_implementation is not None else [])
    virtual = DeterministicVirtualNPExpander(VirtualNPExpander(NaturalProductSeedIndex.from_catalog(catalog), catalog,
        include_composed=bool(options.get("virtual_include_composed", False)))) if options.get("enable_virtual_np", True) else None
    graph_cache = None
    if spec.graph_cache_root:
        from src.inference.stage4_mechanical_cache import MechanicalGraphCache
        graph_cache = MechanicalGraphCache(spec.graph_cache_root)
    try:
        from threadpoolctl import threadpool_limits
        thread_limiter = threadpool_limits(limits=1)
    except ImportError:
        thread_limiter = None
    _WORKER = {"descriptor": spec, "options": options, "catalog": catalog, "library": library,
        "cache": cache, "reactions": reaction_cache, "virtual": virtual, "chemistry": DynamicCandidateChemistry(),
        "graph_cache": graph_cache, "shield": None, "reference_masks": {}, "mask_verifier": OnceSHA256Verifier(), "guard": guard,
        "thread_limiter": thread_limiter, "implementation": implementation, "tasks": 0}
    if worker_session_root is not None:
        directory = _safe_directory(worker_session_root)
        profile = _worker_profile()
        payload = {"session": directory.name, "profile": profile, "profile_sha256": _digest(profile)}
        target = directory / (str(os.getpid()) + ".json")
        with target.open("xb") as stream:
            os.fchmod(stream.fileno(), 0o600); stream.write(_encoded(payload) + b"\n")
            stream.flush(); os.fsync(stream.fileno())


def _worker_profile():
    import resource
    import numpy as np
    torch = sys.modules.get("torch")
    initialized = bool(torch is not None and torch.cuda.is_initialized())
    if initialized: raise RuntimeError("CPU preparation worker unexpectedly initialized CUDA")
    library = _WORKER["library"]
    catalog_report = _WORKER["catalog"].report()
    spectral_readonly = all(isinstance(getattr(library, name), np.memmap) and not getattr(library, name).flags.writeable
        for name in ("mz", "p", "w", "offsets", "mass_order", "sorted_masses", "row_id_to_index"))
    return {"pid": os.getpid(), "cuda_initialized": False, "python_ip_network_blocked": True,
        "python_ip_audit_guard_installed": True,
        "single_thread_environment": all(os.environ.get(name) == "1" for name in THREAD_ENV),
        "rss_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "catalogue": catalog_report, "spectral_arrays_readonly_mmap": spectral_readonly,
        "readonly_mmap": catalog_report["read_only_mmaps"] and spectral_readonly,
        "primitive_chemistry": _WORKER["reactions"].primitives.report(),
        "reaction_result_calls": _WORKER["reactions"].calls,
        "reaction_result_cache_hits": _WORKER["reactions"].cache_hits,
        "query_evidence_origin_reuse": _WORKER["cache"].report(),
        "reaction_evidence_origin_reuse": _WORKER["reactions"].cache.report(),
        "mechanical_graph_cache": _WORKER["graph_cache"].report() if _WORKER["graph_cache"] is not None else None,
        "module_origin": str(Path(__file__).resolve()),
        "module_source_sha256": _WORKER["implementation"]["sources"]["pipeline/stage4_parallel.py"]}


def _observations(task):
    from src.pipeline.stage2 import observed_spectra
    from src.pipeline.stage4_features import FORBIDDEN_FIELDS
    from src.denovo.test_network_overlay import FORBIDDEN_OBSERVED_FIELDS
    from src.pipeline.stage4_evaluation import SCORING_CONTEXT_LABELS
    rows = task.get("observed_spectra")
    if not isinstance(rows, list) or not rows:
        raise ValueError("CPU query task requires actual observed spectra")
    if any(not isinstance(row, dict) or (FORBIDDEN_FIELDS | FORBIDDEN_OBSERVED_FIELDS | SCORING_CONTEXT_LABELS).intersection(row) for row in rows):
        raise ValueError("CPU query task cannot contain truth, novelty or scoring labels")
    return observed_spectra(rows)


def _reference_mask(task):
    import numpy as np
    path = Path(task["reference_mask_path"])
    digest = task["reference_mask_sha256"]
    key = (str(path.resolve()), digest)
    masks = _WORKER["reference_masks"]
    _WORKER["mask_verifier"].verify(path, digest)
    if key not in masks:
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.dtype != np.bool_ or value.shape != (_WORKER["library"].metadata.height,):
            raise ValueError("Reference mask does not align with the actual spectrum index")
        masks[key] = value
    return masks[key]


def _task_inputs(task, *, kind):
    inputs = _jsonable(task)
    inputs.pop("task_id", None)
    if kind == "prepare": inputs.pop("reference_mask_path", None)
    return inputs


def prepare_task(task):
    if _WORKER is None: raise RuntimeError("CPU worker was not initialized")
    from src.pipeline.stage4_features import collect_continuous_stage2_evidence
    from src.pipeline.stage4_evaluation import _merge_pool, _within_mass
    rows = _observations(task)
    allowed = _reference_mask(task)
    denied_reference = frozenset(task.get("denied_reference_keys", ()))
    denied_catalog = frozenset(task.get("denied_catalog_keys", ()))
    denied_seeds = frozenset(task.get("denied_seed_keys", ()))
    def compute():
        started = time.monotonic(); spec = _WORKER["descriptor"]
        raw_descriptor = _WORKER["cache"].get_or_compute("stage2", {
            "observed_spectra": rows, "reference_mask_sha256": task["reference_mask_sha256"],
            "denied_reference_keys": sorted(denied_reference)},
            lambda: {"raw": collect_continuous_stage2_evidence(rows, _WORKER["library"], allowed, candidate_keys=None,
                config=spec.stage2_config, enable_analog=_WORKER["options"].get("enable_analog", True),
                denied_reference_keys=denied_reference)})
        raw = load_result(raw_descriptor)["result"]["raw"]
        hs = raw["mass"]["mass_hypotheses"][:int(_WORKER["options"].get("max_mass_hypotheses", 3))]
        pool = {}; catalogue = _WORKER["catalog"]; chemistry = _WORKER["chemistry"]
        for hypothesis in hs:
            ids = catalogue.search_mass(hypothesis["neutral_mass"], 15., denied_catalog_keys=denied_catalog)
            _merge_pool(pool, catalogue.candidate_records(ids, denied_catalog_keys=denied_catalog))
        for kind in ("multi", "fallback", "generated"):
            for item in raw.get(kind, []):
                key = item.get("key", item.get("tautomer_inchikey14"))
                if kind != "generated" and key in denied_catalog: continue
                if key in pool: continue
                value = chemistry.candidate(item, origin="stage2_analog" if kind == "generated" else "external_training_structure",
                    denied_seed_keys=denied_seeds)
                if value is not None and kind != "generated" and value["key"] in denied_catalog: continue
                if value is not None and _within_mass(value, hs): _merge_pool(pool, [value])
        virtual_audits = []
        if _WORKER["virtual"] is not None:
            for hypothesis in hs:
                generated = _WORKER["virtual"].expand(hypothesis["neutral_mass"], excluded_seed_keys=denied_seeds,
                    denied_catalog_keys=denied_catalog, query_spectra=rows, **_WORKER["options"].get("virtual_options", {}))
                values = [chemistry.candidate(row, origin="virtual_np", denied_seed_keys=denied_seeds) for row in generated["candidates"]]
                _merge_pool(pool, [value for value in values if value is not None]); virtual_audits.append(generated["audit"])
        graph_descriptors = []
        if _WORKER["graph_cache"] is not None:
            graph_descriptors = _WORKER["graph_cache"].prepare_many([row["smiles"] for row in pool.values() if row.get("catalog_row_id") is None])
        return {"raw": raw, "hypotheses": hs, "pool": list(pool.values()), "virtual_audits": virtual_audits,
            "audit": {"elapsed_seconds": time.monotonic() - started, "dynamic_chemical_strings_validated_so_far": chemistry.calls,
                "graph_cache_records_prepared": len(graph_descriptors), "virtual_execution_policy": VIRTUAL_POLICY,
                "stage2_evidence_cache_hit": raw_descriptor["cache_hit"],
                "stage2_evidence_origin": {k:raw_descriptor[k] for k in ("key","sha256","origin_preserving_reuse")
                    if k in raw_descriptor},
                "query_truth_used": False}}
    descriptor = _WORKER["cache"].get_or_compute("prepare", _task_inputs(task, kind="prepare"), compute)
    if descriptor["cache_hit"] and _WORKER["graph_cache"] is not None:
        # A valid query record can outlive a separately pruned mechanical cache.
        # Rebuild missing graph records in CPU workers, never in the CUDA parent.
        previous = load_prepared_result(descriptor)
        _WORKER["graph_cache"].prepare_many([row["smiles"] for row in previous["pool"] if row.get("catalog_row_id") is None])
    _WORKER["tasks"] += 1
    return {**descriptor, "query_id": task["query_id"], "worker": _worker_profile()}


def _persistent_fragment_shield(config):
    """Reuse raw bond cuts across observations; calibrated features stay separate."""
    import numpy as np
    from src.reranker.metfrag_shield import MetFragShield, FragmentRecord
    shield = MetFragShield(config)
    library = shield.library
    original = library.prepare
    def prepare(smiles, *, catalog_row_id=None, catalogue_manifest_sha256=None):
        key = _digest([config.signature, catalogue_manifest_sha256, catalog_row_id, smiles])
        if key in library._cache:
            library.hits += 1; library._cache.move_to_end(key)
            return library._cache[key]
        descriptor = _WORKER["cache"].get_or_compute("fragment_record", {
            "smiles": smiles, "catalog_row_id": catalog_row_id,
            "catalogue_manifest_sha256": catalogue_manifest_sha256, "config": asdict(config)},
            lambda: {"record": asdict(original(smiles, catalog_row_id=catalog_row_id,
                catalogue_manifest_sha256=catalogue_manifest_sha256))})
        data = dict(load_result(descriptor)["result"]["record"])
        rows = np.asarray(data.pop("rows"), dtype=np.float64).reshape(-1, 4)
        if len(rows) > config.max_fragments or not np.isfinite(rows).all() or data.get("cache_key") != key:
            raise ValueError("Persistent fragment record differs from the requested molecule/configuration")
        rows.setflags(write=False)
        data["diagnostics"] = tuple(data.get("diagnostics", ()))
        record = FragmentRecord(rows=rows, **data)
        library._cache[key] = record; library._cache.move_to_end(key)
        if len(library._cache) > config.cache_entries: library._cache.popitem(last=False)
        return record
    library.prepare = prepare
    return shield


def fragment_task(task):
    if _WORKER is None: raise RuntimeError("CPU worker was not initialized")
    from src.reranker.metfrag_shield import MetFragShield, FragmentationConfig, AsymmetricPPMModel
    rows = _observations(task)
    candidates = task.get("candidates")
    if not isinstance(candidates, list): raise ValueError("Fragment task requires its selected candidate union")
    tokens = {(row.get("key"), row.get("smiles")) for row in candidates}
    if len(tokens) != len(candidates): raise ValueError("Fragment task must deduplicate exact key/SMILES candidates")
    selected = task.get("selected_by_view")
    if selected is None:
        if len(candidates) > 80: raise ValueError("A multi-view fragment union requires explicit per-view top80 selections")
    else:
        if not isinstance(selected, dict) or not selected: raise ValueError("Explicit per-view top80 selections are required")
        union = set()
        for view, rows_by_view in selected.items():
            if not isinstance(view, str) or not isinstance(rows_by_view, list) or len(rows_by_view) > 80:
                raise ValueError("Each view must select at most 80 fragment candidates")
            view_tokens = {tuple(token) for token in rows_by_view if isinstance(token, (list, tuple)) and len(token) == 2}
            if len(view_tokens) != len(rows_by_view) or not view_tokens <= tokens:
                raise ValueError("Fragment view selection differs from its exact candidate union")
            union.update(view_tokens)
        if union != tokens: raise ValueError("Unselected edge candidates cannot enter fragmentation")
    config = FragmentationConfig(**task.get("shield_config", {}))
    model = task.get("ppm_model")
    fold = task.get("reporting_fold")
    ppm = None if model is None else AsymmetricPPMModel.from_report(model,
        expected_training_manifest_sha256=model["training_manifest_sha256"], required_excluded_folds=() if fold is None else (fold,))
    if _WORKER["shield"] is None or _WORKER["shield"].config != config:
        _WORKER["shield"] = _persistent_fragment_shield(config)
    shield = _WORKER["shield"]
    def compute():
        features = []; hits = 0; started = time.monotonic()
        for candidate in candidates:
            identity = {name: candidate.get(name) for name in ("key", "smiles", "catalog_row_id", "exact_mass", "exact_neutral_mass")}
            inputs = {"candidate": identity, "observations": rows, "config": asdict(config),
                "ppm_model": model, "reporting_fold": fold, "catalogue_manifest_sha256": task["catalogue_manifest_sha256"]}
            record = _WORKER["cache"].get_or_compute("fragment", {"scope": "single_candidate", **inputs},
                lambda candidate=candidate: {"features": shield.score_candidates([candidate], rows, limit=1,
                    ppm_model=ppm, reporting_fold=fold, catalogue_manifest_sha256=task["catalogue_manifest_sha256"])[0]})
            features.append(load_result(record)["result"]["features"]); hits += int(record["cache_hit"])
        return {"features": features, "audit": {"elapsed_seconds": time.monotonic() - started,
            "selected_unique_candidate_union": len(candidates), "candidate_cache_hits": hits,
            "per_call_candidate_limit": 1, "max_per_view_selected_candidates": 80,
            "all_candidates_are_explicit_top80_view_union": selected is not None,
            "actual_fragmentation_backends": sorted({record.engine for record in shield.library._cache.values()}),
            "query_truth_used": False}}
    descriptor = _WORKER["cache"].get_or_compute("fragment", {"scope": "query_union", **_task_inputs(task, kind="fragment")}, compute)
    _WORKER["tasks"] += 1
    return {**descriptor, "query_id": task["query_id"], "worker": _worker_profile()}


def prepare_graph_task(task):
    if _WORKER is None or _WORKER["graph_cache"] is None:
        raise RuntimeError("Dynamic graph preparation requires the initialized shared mechanical cache")
    texts = task.get("smiles")
    if (not isinstance(texts, list) or any(not isinstance(text, str) or not text for text in texts)
            or len(texts) != len(set(texts))):
        raise ValueError("Graph tasks require unique exact generated SMILES")
    descriptors = _WORKER["graph_cache"].prepare_many(texts)
    if len(descriptors) != len(texts): raise RuntimeError("Graph preparation changed task coverage")
    _WORKER["tasks"] += 1
    return {"query_id": task["query_id"], "prepared_graphs": len(descriptors), "worker": _worker_profile()}


class ParallelChemistry:
    def __init__(self, descriptor, *, max_workers=20, start_method="spawn"):
        if not isinstance(descriptor, CPUWorkerDescriptor): raise TypeError("CPUWorkerDescriptor is required")
        if type(max_workers) is not int or not 1 <= max_workers <= 20:
            raise ValueError("CPU preparation is bounded to 1..20 worker processes")
        if start_method not in {"spawn", "forkserver"}:
            raise ValueError("CUDA parents must not fork their live CUDA state")
        self.descriptor, self.max_workers, self.start_method = descriptor, max_workers, start_method
        self.executor = None; self.workers = {}; self.submitted_tasks = 0; self.completed_tasks = 0
        self.failures = self.cache_hits = 0
        self.worker_session_root = None
        self._old_environment = {}; self.implementation = implementation_binding()

    def __enter__(self):
        global _ENV_OWNER
        if self.executor is not None: return self
        if _ENV_OWNER is not None: raise RuntimeError("Concurrent CPU pools cannot race spawn environment ownership")
        _ENV_OWNER = self
        cache = _safe_directory(self.descriptor.cache_root)
        self.worker_session_root = _safe_directory(cache / "worker_sessions" / (str(os.getpid()) + "-" + uuid.uuid4().hex))
        if self.descriptor.graph_cache_root:
            from src.inference.stage4_mechanical_cache import MechanicalGraphCache
            graph = MechanicalGraphCache(self.descriptor.graph_cache_root)
            graph.close()
        updates = {name: "1" for name in THREAD_ENV}
        updates["NUMBA_CACHE_DIR"] = str(_safe_directory(cache / "numba"))
        for name, value in updates.items():
            self._old_environment[name] = os.environ.get(name); os.environ[name] = value
        try:
            self.executor = ProcessPoolExecutor(max_workers=self.max_workers,
                mp_context=multiprocessing.get_context(self.start_method), initializer=_worker_initialize,
                initargs=(asdict(self.descriptor), self.implementation, str(self.worker_session_root)))
        except BaseException:
            self.close(); raise
        return self

    def _map(self, function, tasks):
        if self.executor is None: self.__enter__()
        values = [_restore_json(_jsonable(task)) for task in tasks]
        if any(not isinstance(task.get("query_id"), str) or not task["query_id"] for task in values):
            raise ValueError("Every CPU task needs an explicit observed query identity")
        self.submitted_tasks += len(values)
        try:
            results = list(self.executor.map(function, values, chunksize=1))
        except BaseException:
            self.failures += 1
            raise
        if len(results) != len(values) or any(result.get("query_id") != task["query_id"] for result, task in zip(results, values)):
            raise RuntimeError("CPU query results changed task order or coverage")
        for result in results:
            profile = result["worker"]
            if profile["cuda_initialized"] or not profile["python_ip_network_blocked"]:
                raise RuntimeError("CPU worker violated its device/offline scope")
            self.workers[profile["pid"]] = profile
        self.completed_tasks += len(results)
        self.cache_hits += sum(bool(result.get("cache_hit")) for result in results)
        return results

    def prepare_queries(self, tasks): return self._map(prepare_task, tasks)
    def metfrag_queries(self, tasks): return self._map(fragment_task, tasks)
    def prepare_graphs(self, tasks): return self._map(prepare_graph_task, tasks)

    def report(self):
        initialized = {}
        if self.worker_session_root is not None:
            for path in self.worker_session_root.glob("*.json"):
                if path.is_symlink() or path.stat().st_size > 65536:
                    raise ValueError("Invalid CPU initialization receipt")
                receipt = json.loads(path.read_text()); profile = receipt["profile"]
                if (receipt.get("session") != self.worker_session_root.name or _digest(profile) != receipt.get("profile_sha256")
                        or path.stem != str(profile["pid"]) or profile["module_source_sha256"] != self.implementation["sources"]["pipeline/stage4_parallel.py"]):
                    raise ValueError("CPU initialization receipt binding mismatch")
                initialized[profile["pid"]] = profile
        initialized.update(self.workers)
        return {"format": FORMAT, "requested_workers": self.max_workers, "max_workers": self.max_workers, "start_method": self.start_method,
            "actual_initialized_worker_pids": sorted(initialized), "actual_initialized_worker_count": len(initialized),
            "observed_task_worker_pids": sorted(self.workers), "observed_task_worker_count": len(self.workers),
            "submitted_tasks": self.submitted_tasks, "completed_tasks": self.completed_tasks,
            "tasks_submitted": self.submitted_tasks, "tasks_completed": self.completed_tasks,
            "failures": self.failures, "task_result_cache_hits": self.cache_hits,
            "worker_initializations": list(initialized.values()),
            "worker_profiles": list(initialized.values()), "library_objects_sent_over_ipc": False,
            "result_graph_arrays_sent_over_ipc": False, "parent_cuda_visibility_modified": False,
            "implementation_binding": self.implementation}

    def close(self):
        global _ENV_OWNER
        try:
            if self.executor is not None: self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self.executor = None
            for name, old in self._old_environment.items():
                if old is None: os.environ.pop(name, None)
                else: os.environ[name] = old
            self._old_environment = {}
            if _ENV_OWNER is self: _ENV_OWNER = None

    def __exit__(self, *_): self.close()
