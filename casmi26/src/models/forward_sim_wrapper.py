"""Pinned author-released forward models, with observed-only score features.

This module does not replace torch, install dependencies, or substitute a toy
predictor when an official backend fails. Unsupported measurement conditions are
explicitly unavailable. Actual backend errors remain errors.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import json
import math
from pathlib import Path, PosixPath
import sys
from typing import Mapping, Sequence
from urllib.request import urlopen
import zipfile

import numpy as np

SOURCE_COMMIT = "e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6"
SOURCE_TREE_SHA256 = "9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7"
SOURCE_LICENSE_SHA256 = "611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c"
_ICEBERG_ALL_URL = "https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&dl=1"
_ICEBERG_SIM_URL = "https://www.dropbox.com/scl/fo/mcj0ngdvuj2xkhr983frb/ABGLrS8ZCeyYUWhzRfxPtRg?rlkey=rccvo52cehh75ma1yy8jji46t&dl=1"
_GLACIER_URL = "https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&dl=1"

# These are hashes of files actually downloaded from the author README links,
# not filenames from a participant-shared bundle. A new release needs review.
WEIGHT_ALLOWLIST = {
    "iceberg_msg_all": {
        "family": "iceberg", "url": _ICEBERG_ALL_URL,
        "archive_sha256": "aef7d540072f77e8a2ff698874e25868581ec2322dd5dceaac4d7acec3295ea1",
        "checkpoints": {
            "gen": "2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109",
            "inten": "b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b"},
        "adducts": ("[M+H]+", "[M+Na]+"),
        "instruments": ("Orbitrap", "QTOF")},
    "iceberg_msg_simulation": {
        "family": "iceberg", "url": _ICEBERG_SIM_URL,
        "archive_sha256": "31d65d3a72cbdad8cb2e1368813356019be776b20d251d6a41c91289aa8c8354",
        "checkpoints": {
            "gen": "957d9eae16dacd5b88aa1d38c0493f10b4ed56d60c1d254181028965efe2d70d",
            "inten": "0a9479b4a695e3158d79848134894b701e37dc60ecb0ee4d947e67e587a6b343"},
        "adducts": ("[M+H]+",), "instruments": ("Orbitrap", "QTOF")},
    "glacier_msg": {
        "family": "glacier", "url": _GLACIER_URL,
        "archive_sha256": "85de2ebcaa1d7b65d08b2c0d7945874275ed6129c24bfe70876bc42305eebc77",
        "checkpoints": {
            "joint": "59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a"},
        "adducts": ("[M+H]+",), "instruments": ("Orbitrap", "QTOF")},
}

FEATURE_NAMES = (
    "iceberg_entropy", "iceberg_cosine", "iceberg_available",
    "glacier_entropy", "glacier_cosine", "glacier_available",
    "z_iceberg", "z_glacier", "z_forward_mean", "forward_any_available",
)

ICEBERG_ROOT_POLICY = "exact_author_joint_root_admissibility_v1"


@lru_cache(maxsize=2)
def _iceberg_author_chemistry(source_root):
    """Load unchanged, SHA-verified author chemistry without model weights.

    The joint model removes stereo and makes an InChI/author-tautomer roundtrip
    before asking FragmentEngine to accept its root as already canonical. The
    author returns ``''`` for some RDKit-readable structures; FragmentEngine
    accepts that zero-atom Mol and its graph featurizer later fails in vstack.
    Reusing the adapter's existing AST loader keeps those chemical operations
    exact. This helper neither patches that loader nor changes author methods.
    """
    root = Path(source_root).resolve()
    if source_tree_sha256(root) != SOURCE_TREE_SHA256:
        raise ValueError("Pinned author source tree failed root-admissibility verification")
    from src.models.stage5_glacier_tensor import _package
    from src.models.stage5_iceberg_tensor import load_author_chemistry
    namespace = "_casmi26_iceberg_root_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    src = root / "src/ms_pred"
    _package(namespace, src)
    _package(namespace + ".common", src / "common")
    return load_author_chemistry(namespace + ".common.chem_utils", src / "common/chem_utils.py", namespace)


def iceberg_root_unavailable_reason(smiles, source_root):
    """Identify only a provably unusable author root, before cache/backend use.

    Valid requests retain their original SMILES and the exact existing numeric
    backend path. A real supported prediction with no peaks remains available.
    Backend exceptions are never caught here. Source/import failures likewise
    propagate, rather than becoming a chemical unavailable observation.
    """
    if not isinstance(smiles, str):
        raise TypeError("ICEBERG root validation requires SMILES text")
    chemistry = _iceberg_author_chemistry(str(Path(source_root).resolve()))
    from rdkit import Chem
    try:
        # Exact order in the pinned author JointModel.predict_mol.
        stereofree = chemistry.rm_stereo(smiles)
        if stereofree is None:
            return "iceberg_invalid_input_smiles"
        inchi = chemistry.inchi_from_smiles(stereofree)
        if not inchi:
            return "iceberg_author_root_inchi_unavailable"
        root_smiles = chemistry.smiles_from_inchi(inchi)
        if not root_smiles:
            return "iceberg_empty_author_root"
        mol = Chem.MolFromSmiles(root_smiles)
        if mol is None:
            return "iceberg_invalid_author_root"
        if mol.GetNumAtoms() == 0:
            return "iceberg_empty_author_root"
        # FragmentEngine(canonicalized=True) performs this same operation.
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Chem.rdchem.MolSanitizeException:
        return "iceberg_author_root_sanitization_failed"
    return None


class ForwardBackendUnavailable(RuntimeError):
    """The real backend cannot execute; no synthetic result is returned."""


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_tree_sha256(root: Path) -> str:
    if not (root / "LICENSE").is_file() or _sha256(root / "LICENSE") != SOURCE_LICENSE_SHA256:
        raise ValueError("The original author MIT license must accompany the pinned source")
    digest = hashlib.sha256()
    files = sorted((root / "src/ms_pred").rglob("*"))
    selected = [f for f in files if f.is_file() and f.suffix in (".py", ".pyx")]
    if not selected:
        raise ValueError("Official ms_pred source tree is missing")
    for file in selected:
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        digest.update(bytes.fromhex(_sha256(file)))
    return digest.hexdigest()


def verify_checkpoints(model_name: str, paths: Mapping[str, str | Path]) -> dict:
    if model_name not in WEIGHT_ALLOWLIST:
        raise ValueError("Unreviewed forward model release")
    spec = WEIGHT_ALLOWLIST[model_name]
    expected = spec["checkpoints"]
    if set(paths) != set(expected):
        raise ValueError("Checkpoint roles differ from the reviewed release")
    result = {}
    for role, value in paths.items():
        path = Path(value)
        actual = _sha256(path)
        if actual != expected[role]:
            raise ValueError("Forward checkpoint hash mismatch: " + role)
        result[role] = {"path": str(path), "sha256": actual}
    return result


def download_reviewed_release(model_name, destination):
    """Download one exact author release, hash-check, then safely extract it.

    This helper never downloads the restricted NIST checkpoints or installs an
    environment. The public author links and immutable file hashes are pinned.
    """
    if model_name not in WEIGHT_ALLOWLIST:
        raise ValueError("Unreviewed forward model release")
    spec = WEIGHT_ALLOWLIST[model_name]
    folder = Path(destination) / model_name
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "author-release.zip"
    if not archive.exists():
        temporary = folder / "author-release.partial"
        count = 0
        try:
            with urlopen(spec["url"], timeout=90) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > 300 * 1024 * 1024:
                        raise ValueError("Author forward archive exceeds reviewed size budget")
                    output.write(chunk)
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    if _sha256(archive) != spec["archive_sha256"]:
        raise ValueError("Author forward archive hash mismatch")
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            if member.filename == "/" and member.is_dir():
                continue  # Dropbox emits this harmless root-directory marker.
            path = Path(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe author archive member path")
            handle.extract(member, folder)
    roles = ({"gen": folder / "gen/best.ckpt", "inten": folder / "inten_contr/best.ckpt"}
             if spec["family"] == "iceberg" else {"joint": folder / "best.ckpt"})
    verify_checkpoints(model_name, roles)
    return roles


@dataclass(frozen=True)
class ForwardRequest:
    candidate_key: str
    smiles: str
    adduct: str
    collision_energy_ev: float | None
    precursor_mz: float
    instrument: str = "QTOF"

    def __post_init__(self):
        if not self.candidate_key or not self.smiles:
            raise ValueError("Forward requests require verified identity and SMILES")
        if not math.isfinite(self.precursor_mz) or self.precursor_mz <= 0:
            raise ValueError("A positive finite observed precursor is required")
        if self.collision_energy_ev is not None and (
            not math.isfinite(self.collision_energy_ev) or self.collision_energy_ev < 0
        ):
            raise ValueError("Collision energy must be finite nonnegative eV or unavailable")


@dataclass(frozen=True)
class ObservedSpectrum:
    mz: Sequence[float]
    intensity: Sequence[float]
    adduct: str
    collision_energy_ev: float | None
    precursor_mz: float
    instrument: str = "QTOF"


@dataclass(frozen=True)
class ForwardPrediction:
    mz: np.ndarray
    intensity: np.ndarray
    available: bool
    reason: str
    model_fingerprint: str


class OfficialMsPredBackend:
    """Unmodified author implementation; imports are lazy and fail closed.

    Source compatibility is not inferred from ``requires-python >=3.10``.
    The actual CUDA/dependency probe and a measured parity/latency receipt are
    deployment requirements. Float32 is retained until mixed-precision parity
    has been measured for these fragmentation models.
    """
    def __init__(self, model_name, checkpoints, source_root, device):
        if source_tree_sha256(source_root) != SOURCE_TREE_SHA256:
            raise ValueError("Official forward source hash mismatch; adapters need separate parity review")
        sys.path.insert(0, str(source_root / "src"))
        try:
            import torch
            if not str(device).startswith("cuda") or not torch.cuda.is_available():
                raise ForwardBackendUnavailable("Forward inference requires an available CUDA device")
            package = importlib.import_module("ms_pred")
            if Path(package.__file__).resolve().parent != (source_root / "src/ms_pred").resolve():
                raise ForwardBackendUnavailable("A different ms_pred installation is already imported")
            # PosixPath is the only non-tensor global in the pinned ICEBERG files.
            with torch.serialization.safe_globals([PosixPath, (PosixPath, "pathlib.PosixPath")]):
                if WEIGHT_ALLOWLIST[model_name]["family"] == "iceberg":
                    cls = importlib.import_module("ms_pred.iceberg.joint_model").JointModel
                    self.model = cls.from_checkpoints(str(checkpoints["gen"]), str(checkpoints["inten"]))
                else:
                    cls = importlib.import_module("ms_pred.glacier.joint_model").JointModel
                    self.model = cls.load_from_checkpoint(str(checkpoints["joint"]), map_location="cpu")
            self.model.eval().to(device)
            self.device = device
            self.family = WEIGHT_ALLOWLIST[model_name]["family"]
            self.runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
                            "device": str(device), "gpu_name": torch.cuda.get_device_name(device),
                            "python": sys.version.split()[0], "precision": "float32"}
        except (ImportError, OSError) as exc:
            raise ForwardBackendUnavailable(
                "Official forward dependencies are unavailable; install compatible missing packages "
                "without replacing system CUDA torch, or validate a numerical adapter"
            ) from exc

    def predict_batch(self, requests):
        import torch
        kwargs = {"smi": [r.smiles for r in requests],
                  "collision_eng": [r.collision_energy_ev for r in requests],
                  "adduct": [r.adduct for r in requests], "device": self.device,
                  "instrument": [r.instrument for r in requests]}
        if self.family == "iceberg":
            kwargs.update(precursor_mz=[r.precursor_mz for r in requests], threshold=0.,
                          max_nodes=100, canonical_root_smi=False, binned_out=False)
        with torch.inference_mode():
            output = self.model.predict_mol(**kwargs)
        spectra = output["spec"]
        if len(spectra) != len(requests):
            raise RuntimeError("Official forward output count differs from requested batch")
        return [s.detach().float().cpu().numpy() for s in spectra]


class VerifiedForwardSimulator:
    def __init__(self, model_name, checkpoint_paths, source_root, *, device="cuda:0",
                 batch_size=64, cache_dir=None, memory_cache_size=8192, implementation="native"):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Forward batch size must be a positive integer")
        verified = verify_checkpoints(model_name, checkpoint_paths)
        if implementation not in ("native", "tensor"):
            raise ValueError("Unknown forward implementation")
        self.implementation = implementation
        self.model_name, self.spec = model_name, WEIGHT_ALLOWLIST[model_name]
        self.batch_size, self.memory_cache_size = batch_size, int(memory_cache_size)
        if self.memory_cache_size < 0:
            raise ValueError("Memory cache size cannot be negative")
        binding = {"model_name": model_name, "checkpoints": self.spec["checkpoints"],
                   "source_commit": SOURCE_COMMIT, "source_tree_sha256": SOURCE_TREE_SHA256,
                   "max_nodes": 100, "threshold": 0., "precision": "float32",
                   "implementation": implementation}
        if implementation == "tensor":
            module_name = "stage5_glacier_tensor" if self.spec["family"] == "glacier" else "stage5_iceberg_tensor"
            adapter_path = Path(__file__).with_name(module_name + ".py")
            binding["adapter_sha256"] = _sha256(adapter_path)
            # ICEBERG reuses the audited namespace/AST loader from this module.
            binding["author_loader_sha256"] = _sha256(Path(__file__).with_name("stage5_glacier_tensor.py"))
        self.fingerprint = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        self.provenance = {**binding, "model_fingerprint": self.fingerprint,
                           "official_release_url": self.spec["url"],
                           "condition_policy": "exact observed eV/adduct/instrument; unsupported is unavailable",
                           "measurement_aggregation": "maximum matched entropy and cosine over supported spectra"}
        self._root_support_cache = OrderedDict()
        self.input_validation_statistics = {"policy": ICEBERG_ROOT_POLICY,
            "root_checks_computed": 0, "requests_rejected": 0, "rejection_reasons": {}}
        if self.spec["family"] == "iceberg":
            # This guard is outside the numerical model/cache fingerprint: it
            # changes only inputs for which the unchanged author cannot create
            # a root graph. Recovery must separately disclose old/new wrapper
            # SHAs; it must not relabel old context producers as new execution.
            self.provenance["input_admissibility"] = {"policy": ICEBERG_ROOT_POLICY,
                "wrapper_sha256": _sha256(Path(__file__)),
                "author_joint_root_sequence": "rm_stereo -> inchi_from_smiles -> smiles_from_inchi",
                "valid_request_smiles_or_numeric_model_changed": False}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = OrderedDict()
        self._backend_args = (model_name, {k: Path(v["path"]) for k, v in verified.items()}, Path(source_root), device)
        self._backend = None

    def _key(self, request):
        body = {**request.__dict__, "model_fingerprint": self.fingerprint}
        return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def _remember(self, key, value):
        if self.memory_cache_size:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.memory_cache_size:
                self._cache.popitem(last=False)

    def _read(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        path = self.cache_dir / (key + ".npz") if self.cache_dir else None
        if path and path.exists():
            with np.load(path, allow_pickle=False) as item:
                if str(item["key"].item()) != key or str(item["model_fingerprint"].item()) != self.fingerprint:
                    raise ValueError("Forward prediction cache binding mismatch")
                value = self._prediction(item["mz"], item["intensity"])
            self._remember(key, value)
            return value
        return None

    def _prediction(self, mz, intensity):
        mz, intensity = np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
        if (mz.ndim != 1 or mz.shape != intensity.shape or not np.isfinite(mz).all()
                or not np.isfinite(intensity).all() or (intensity < 0).any()):
            raise ValueError("Invalid actual forward spectrum")
        mask = (mz > 0) & (intensity > 0)
        mz, intensity = mz[mask], intensity[mask]
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
        # A real, supported empty prediction is an observed zero similarity.
        mz.setflags(write=False); intensity.setflags(write=False)
        return ForwardPrediction(mz, intensity, True, "computed", self.fingerprint)

    def predict_batch(self, requests: Sequence[ForwardRequest]):
        requests = list(requests)
        output = [None] * len(requests)
        pending = OrderedDict()
        for index, request in enumerate(requests):
            if not isinstance(request, ForwardRequest):
                raise TypeError("predict_batch requires ForwardRequest objects")
            reason = ("unsupported_adduct" if request.adduct not in self.spec["adducts"] else
                      "unsupported_instrument" if request.instrument not in self.spec["instruments"] else
                      "missing_collision_energy_ev" if request.collision_energy_ev is None else None)
            if reason is None and self.spec["family"] == "iceberg":
                if request.smiles in self._root_support_cache:
                    reason = self._root_support_cache[request.smiles]
                    self._root_support_cache.move_to_end(request.smiles)
                else:
                    reason = iceberg_root_unavailable_reason(request.smiles, self._backend_args[2])
                    self._root_support_cache[request.smiles] = reason
                    self.input_validation_statistics["root_checks_computed"] += 1
                    if len(self._root_support_cache) > 65536:
                        self._root_support_cache.popitem(last=False)
                if reason is not None:
                    self.input_validation_statistics["requests_rejected"] += 1
                    counts = self.input_validation_statistics["rejection_reasons"]
                    counts[reason] = counts.get(reason, 0) + 1
            if reason:
                output[index] = ForwardPrediction(np.empty(0), np.empty(0), False, reason, self.fingerprint)
                continue
            key = self._key(request)
            cached = self._read(key)
            if cached is not None:
                output[index] = cached
            else:
                entry = pending.setdefault(key, {"request": request, "indices": []})
                entry["indices"].append(index)
        entries = list(pending.items())
        for start in range(0, len(entries), self.batch_size):
            batch = entries[start:start + self.batch_size]
            if self._backend is None:
                if self.implementation == "tensor":
                    if not str(self._backend_args[-1]).startswith("cuda"):
                        raise ForwardBackendUnavailable("Production forward wrapper requires CUDA")
                    if self.spec["family"] == "glacier":
                        from src.models.stage5_glacier_tensor import GlacierTensorBackend
                        backend = GlacierTensorBackend
                    else:
                        from src.models.stage5_iceberg_tensor import IcebergTensorBackend
                        backend = IcebergTensorBackend
                    self._backend = backend(*self._backend_args)
                else:
                    self._backend = OfficialMsPredBackend(*self._backend_args)
                self.provenance["actual_runtime"] = self._backend.runtime
            spectra = self._backend.predict_batch([value["request"] for _, value in batch])
            if len(spectra) != len(batch):
                raise RuntimeError("Forward backend returned an incomplete batch")
            for (key, entry), spectrum in zip(batch, spectra):
                spectrum = np.asarray(spectrum)
                if spectrum.ndim != 2 or spectrum.shape[1] != 2:
                    raise ValueError("Forward backend must return N by 2 spectra")
                value = self._prediction(spectrum[:, 0], spectrum[:, 1])
                if self.cache_dir:
                    temporary = self.cache_dir / (key + ".tmp.npz")
                    np.savez_compressed(temporary, key=key, model_fingerprint=self.fingerprint,
                                        mz=value.mz, intensity=value.intensity)
                    temporary.replace(self.cache_dir / (key + ".npz"))
                self._remember(key, value)
                for index in entry["indices"]:
                    output[index] = value
        return output


def _candidate(candidate):
    if not isinstance(candidate, Mapping):
        candidate = vars(candidate)
    key = candidate.get("key", candidate.get("tautomer_inchikey14"))
    smiles = candidate.get("smiles", candidate.get("normalized_smiles"))
    if not isinstance(key, str) or not key or not isinstance(smiles, str) or not smiles:
        raise ValueError("Forward scoring needs verified candidate key and SMILES")
    return key, smiles


def _zscore(values, available):
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(available, dtype=bool)
    result = np.zeros_like(values)
    if mask.any():
        selected = values[mask]
        scale = selected.std()
        if scale > 1e-12:
            result[mask] = (selected - selected.mean()) / scale
    return result


def score_candidates_many(groups, observed_spectra_by_query, simulators, *, top_k=40,
                          tolerance_da=.02, tolerance_ppm=10.):
    """Score view-specific initial Top-40 pools, batching across all supplied views.

    ``groups`` maps a query/view key to an ordered candidate sequence, and the
    observation mapping uses the same keys. Return value is
    ``{query_view_key: {candidate_key: {ten FEATURE_NAMES: finite float}}}``.
    Candidate lists must already reflect that view's reference/blacklist policy.
    Only the first top_k entries are simulated; others carry availability=0.
    """
    from src.retrieval.spectral_library import entropy_similarity, sqrt_cosine_similarity
    if type(top_k) is not int or not 1 <= top_k <= 40:
        raise ValueError("Forward pool is limited to initial Top-40 candidates")
    if set(groups) != set(observed_spectra_by_query):
        raise ValueError("Forward query views and observations must align")
    if set(simulators) - {"iceberg", "glacier"}:
        raise ValueError("Unknown forward channel")
    parsed, observations, result = {}, {}, {}
    for query, candidates in groups.items():
        parsed[query] = [_candidate(c) for c in candidates]
        if len({key for key, _ in parsed[query]}) != len(parsed[query]):
            raise ValueError("Forward candidate identities must be distinct per view")
        observations[query] = [s if isinstance(s, ObservedSpectrum) else ObservedSpectrum(**s)
                               for s in observed_spectra_by_query[query]]
        result[query] = {key: dict.fromkeys(FEATURE_NAMES, 0.) for key, _ in parsed[query]}
    for channel, simulator in simulators.items():
        tasks, bindings = [], []
        for query, candidates in parsed.items():
            for key, smiles in candidates[:top_k]:
                for spectrum in observations[query]:
                    tasks.append(ForwardRequest(key, smiles, spectrum.adduct, spectrum.collision_energy_ev,
                                                spectrum.precursor_mz, spectrum.instrument))
                    bindings.append((query, key, spectrum))
        predictions = simulator.predict_batch(tasks)
        if len(predictions) != len(bindings):
            raise RuntimeError("Forward prediction batch does not align with candidate conditions")
        for (query, key, observed), prediction in zip(bindings, predictions):
            if not prediction.available:
                continue
            entropy = entropy_similarity(observed.mz, observed.intensity, prediction.mz, prediction.intensity,
                                         tolerance_da=tolerance_da, tolerance_ppm=tolerance_ppm, weighted=True)
            cosine = sqrt_cosine_similarity(observed.mz, observed.intensity, prediction.mz, prediction.intensity,
                                            tolerance_da=tolerance_da, tolerance_ppm=tolerance_ppm)
            row = result[query][key]
            row[channel + "_available"] = 1.
            row[channel + "_entropy"] = max(row[channel + "_entropy"], entropy)
            row[channel + "_cosine"] = max(row[channel + "_cosine"], cosine)
    for query, rows in result.items():
        keys = list(rows)
        scores, masks = {}, {}
        for channel in ("iceberg", "glacier"):
            masks[channel] = np.array([rows[key][channel + "_available"] > 0 for key in keys])
            scores[channel] = np.array([(rows[key][channel + "_entropy"] +
                                         rows[key][channel + "_cosine"]) / 2 for key in keys])
            for key, z in zip(keys, _zscore(scores[channel], masks[channel])):
                rows[key]["z_" + channel] = float(z)
        count = masks["iceberg"].astype(int) + masks["glacier"].astype(int)
        mean = np.divide(scores["iceberg"] * masks["iceberg"] + scores["glacier"] * masks["glacier"],
                         count, out=np.zeros(len(keys)), where=count > 0)
        for key, z, n in zip(keys, _zscore(mean, count > 0), count):
            rows[key]["z_forward_mean"] = float(z)
            rows[key]["forward_any_available"] = float(n > 0)
    return result


def score_candidates(candidates, observed_spectra, simulators, **kwargs):
    """Single-view form returning ``{candidate_key: ten observed-only features}``."""
    return score_candidates_many({"query": candidates}, {"query": observed_spectra}, simulators, **kwargs)["query"]


def from_deployment_config(config, bundle_root):
    """Load reviewed descriptors from a bundle, rejecting path traversal/releases."""
    root = Path(bundle_root).resolve()
    if config.get("source_commit", SOURCE_COMMIT) != SOURCE_COMMIT:
        raise ValueError("Forward deployment source commit differs from reviewed source")
    if config.get("source_tree_sha256", SOURCE_TREE_SHA256) != SOURCE_TREE_SHA256:
        raise ValueError("Forward deployment source fingerprint differs from reviewed source")
    def resolve(value):
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Forward deployment path leaves its bundle")
        return path
    output = {}
    for channel, spec in config["models"].items():
        name = spec["release"]
        if name not in WEIGHT_ALLOWLIST or WEIGHT_ALLOWLIST[name]["family"] != channel:
            raise ValueError("Forward channel/release mismatch")
        output[channel] = VerifiedForwardSimulator(
            name, {role: resolve(path) for role, path in spec["checkpoints"].items()},
            resolve(config["source_root"]), device=config.get("device", "cuda:0"),
            batch_size=config.get("batch_size", 64), cache_dir=config.get("cache_dir"),
            implementation=spec.get("implementation", "native"))
    return output
