"""Own Stage5 identity-held-out channel ablation; no third-party assets.

The fixed gallery contains official training structures (Class-2 retrieval).
Query views come from the original audited CV rows and hash-verified observed
cache, preserving the trained cleaning and all eight metadata dimensions.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import types
import numpy as np

RAW_SHA = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
REUSE_SHA = "b6736679f8ea897b109ae73de575985d539ddb69182491045a885b670470a38c"
SOURCES = {
    "src/models/jestr_mist_retriever.py": "a0514bb21e10613c7f4852c50af70bdf80dedc96fde2dedcc08380316f06b960",
    "src/pipeline/stage3.py": "f7d2f0b54eef0d385e79690932ae3c45a6386454f7bc6e66d7319e30b93ea313",
    "src/data/spectra.py": "eef392de2c4d38d089af4d01a9bb6c3254013b6be1e68380e641400154bd7f8d",
    "src/chemistry/official_identity.py": "43737fa657222b9bc05ba881ac01780f238a008a94e2c6af6e13cf6c80922c7b",
    "src/chemistry/adducts.py": "e571c6ecdcdfbe072779e1a906f5a12b2877f3dfbb5d2ba05cc38b52e1e687b1",
}
FP_BITS = 4263
FUSION_GRID = (0., .1, .25, .5, .75, .9, 1.)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or digest(path) != expected:
        raise ValueError("missing/nonregular/hash mismatch: " + str(path))
    return path


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def fixed_path(root, relative):
    root, relative = Path(root).resolve(), Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("relative asset path required")
    result = root / relative
    if not result.resolve().is_relative_to(root):
        raise ValueError("asset path escapes root")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("symlink asset path forbidden")
    return result


def load_source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FrozenRuntime:
    """Load only reviewed source, under a private package namespace."""
    def __init__(self, source_root):
        self.root = Path(source_root).resolve()
        self.source_sha256 = {}
        for relative, expected in SOURCES.items():
            checked(fixed_path(self.root, relative), expected)
            self.source_sha256[relative] = expected
        prefix = "_own_stage5_" + hashlib.sha256(str(self.root).encode()).hexdigest()[:12]
        for package, path in ((prefix, self.root / "src"),
                              (prefix + ".models", self.root / "src/models"),
                              (prefix + ".chemistry", self.root / "src/chemistry")):
            namespace = types.ModuleType(package)
            namespace.__path__ = [str(path)]
            sys.modules[package] = namespace
        self.identity = load_source_module(prefix + ".chemistry.official_identity",
                                            self.root / "src/chemistry/official_identity.py")
        self.identity.assert_rdkit_version()
        self.models = load_source_module(prefix + ".models.jestr_mist_retriever",
                                         self.root / "src/models/jestr_mist_retriever.py")
        self.spectra = load_source_module(prefix + "_spectra", self.root / "src/data/spectra.py")
        self.adducts = load_source_module(prefix + "_adducts", self.root / "src/chemistry/adducts.py")
        # Extract exact self-contained training preprocessing; avoid importing
        # the entire training tree (and unrelated optional dependencies).
        tree = ast.parse((self.root / "src/pipeline/stage3.py").read_text("utf-8"))
        wanted = {"_number", "metadata_features", "ObservedSpectrumStore"}
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in wanted]
        if {n.name for n in nodes} != wanted:
            raise ValueError("frozen preprocessing entries missing")
        namespace = {"np": np, "math": math, "re": __import__("re"),
                     "hashlib": hashlib, "json": json, "Path": Path, "sha256_file": digest,
                     "CACHE_FORMAT": "casmi26-stage3-observed-ragged-v1",
                     "FORBIDDEN_QUERY_FIELDS": frozenset({
                         "normalized_smiles", "canonical_smiles", "tautomer_inchikey14",
                         "inchikey", "inchikey14", "molecular_formula",
                         "exact_neutral_mass", "precursor_error_ppm"})}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(self.root / "src/pipeline/stage3.py"),
                     "exec"), namespace)
        self.metadata_features = namespace["metadata_features"]
        self.store_class = namespace["ObservedSpectrumStore"]


def collate_views(groups, *, device="cpu"):
    """Same ragged padding contract as the frozen ObservedSpectrumStore."""
    import torch
    if not groups or any(not 1 <= len(group) <= 16 for group in groups):
        raise ValueError("each query needs 1..16 real views")
    for group in groups:
        for row in group:
            if (np.asarray(row["metadata"]).shape != (8,) or not len(row["mz"])
                    or len(row["mz"]) != len(row["intensity"])):
                raise ValueError("invalid cached view shape")
    b, s = len(groups), max(map(len, groups))
    p = max(len(row["mz"]) for group in groups for row in group)
    arrays = {"mz": np.zeros((b, s, p), np.float32),
              "intensity": np.zeros((b, s, p), np.float32),
              "peak_mask": np.zeros((b, s, p), bool),
              "precursor_mz": np.zeros((b, s), np.float32),
              "metadata": np.zeros((b, s, 8), np.float32),
              "spectrum_mask": np.zeros((b, s), bool)}
    for i, group in enumerate(groups):
        for j, row in enumerate(group):
            n = len(row["mz"])
            arrays["mz"][i, j, :n] = row["mz"]
            arrays["intensity"][i, j, :n] = row["intensity"]
            arrays["peak_mask"][i, j, :n] = True
            arrays["precursor_mz"][i, j] = row["precursor_mz"]
            arrays["metadata"][i, j] = row["metadata"]
            arrays["spectrum_mask"][i, j] = True
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("nonfinite cached view")
    return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


def native_scores(embedding, logits, molecular, targets):
    """Native soft Tanimoto includes all 4,263 bits, with no padding bit."""
    import torch
    if (logits.ndim != 2 or logits.shape[1] != FP_BITS or targets.ndim != 2
            or targets.shape[1] != FP_BITS or molecular.shape[1] != embedding.shape[1]):
        raise ValueError("native graph/fingerprint width mismatch")
    if not all(torch.isfinite(t).all() for t in (embedding, logits, molecular, targets)):
        raise ValueError("nonfinite neural feature")
    probability = logits.sigmoid()
    overlap = probability @ targets.T
    soft = overlap / (probability.sum(-1)[:, None] + targets.sum(-1)[None, :] - overlap).clamp_min(1e-12)
    return torch.stack((embedding @ molecular.T, soft, (logits @ targets.T) / FP_BITS), -1)


class OwnStage5Scorer:
    """One matching fold at a time. Production ensembling is intentionally absent."""
    def __init__(self, root, source_root, reuse_report, *, device="cuda:0",
                 expected_reuse_sha256=REUSE_SHA, runtime=None, _loader=None, cache_models=False):
        self.root, self.device = Path(root).resolve(), str(device)
        self.runtime = runtime or FrozenRuntime(source_root)
        checked(reuse_report, expected_reuse_sha256)
        self.reuse = read_json(reuse_report)
        rows = self.reuse.get("folds", [])
        if (self.reuse.get("status") != "GREEN" or self.reuse.get("green") is not True
                or len(rows) != 5 or sorted(r.get("fold") for r in rows) != list(range(5))
                or any(r.get("status") != "GREEN" for r in rows)):
            raise ValueError("complete current fivefold GREEN receipt required")
        self.proofs = {row["fold"]: row for row in rows}
        self.verified = {r["path"]: r["sha256"] for r in self.reuse["verified_files"]}
        self.loaded_folds = []
        self._loader = _loader
        self.cache_models = bool(cache_models)
        self._model_cache = {}
        self.model_cache_hits = 0

    def observed_views(self, rows):
        """For production raw views, require explicit instrument metadata."""
        result = []
        for row in rows:
            if "metadata" in row and "mz" in row:
                result.append(row)
                continue
            if "instrument_type" not in row:
                raise ValueError("raw view is missing instrument_type; do not guess the trained flag")
            peaks = self.runtime.spectra.clean_spectrum(
                row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"], top_k=256)
            result.append({"mz": peaks.mzs, "intensity": peaks.intensities,
                           "precursor_mz": row["precursor_mz"],
                           "metadata": self.runtime.metadata_features(row)})
        return result

    def load_fold(self, fold):
        import torch
        if type(fold) is not int or fold not in range(5):
            raise ValueError("explicit fold 0..4 required")
        key = (fold, self.proofs[fold]["child_checkpoint_sha256"], self.device)
        if self.cache_models and key in self._model_cache:
            models, signature = self._model_cache[key]
            if self._loader is None:
                checkpoint = fixed_path(self.root,
                    f"stage5/models/fold_{fold}/retriever/retriever_weights.pt")
                current = self._checkpoint_signature(checkpoint)
                if current != signature:
                    checked(checkpoint, key[1])
                    self._model_cache[key] = (models, current)
            self.model_cache_hits += 1
            return models
        self.loaded_folds.append(fold)
        if self._loader is not None:
            models = self._loader(fold)
            if self.cache_models:
                self._model_cache[key] = (models, None)
            return models
        relative = f"stage5/models/fold_{fold}/retriever/retriever_weights.pt"
        proof = self.proofs[fold]
        checkpoint = checked(fixed_path(self.root, relative), proof["child_checkpoint_sha256"])
        report_name = f"stage5/models/fold_{fold}/retriever/training_report.json"
        report = read_json(checked(fixed_path(self.root, report_name), self.verified[report_name]))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg, bound = payload["config"], payload["training_provenance"]
        if (bound != report["training_provenance"] or bound.get("excluded_training_folds") != [fold]
                or bound.get("raw_train_sha256") != RAW_SHA
                or payload.get("formal_training_completed") is not True
                or set(payload.get("completed_phases", [])) != {"pretrain", "domain_finetune"}
                or payload.get("graph_feature_schema") != self.runtime.models.GRAPH_FEATURE_SCHEMA_VERSION
                or cfg != report["config"]):
            raise ValueError("checkpoint payload differs from audited same-fold report")
        spectrum = self.runtime.models.HierarchicalSpectrumEncoder(
            d_model=cfg["d_model"], num_layers=cfg["spectrum_layers"])
        molecular = self.runtime.models.MolecularGraphEncoder()
        spectrum.load_state_dict(payload["spectrum"], strict=True)
        molecular.load_state_dict(payload["molecular"], strict=True)
        del payload
        models = (spectrum.to(self.device).eval(), molecular.to(self.device).eval(), cfg)
        if self.cache_models:
            if len(self._model_cache) >= 5:
                raise RuntimeError("own Stage5 model cache is bounded to five verified folds")
            self._model_cache[key] = (models, self._checkpoint_signature(checkpoint))
        return models

    @staticmethod
    def _checkpoint_signature(path):
        stat = Path(path).stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def clear_model_cache(self):
        self._model_cache.clear()
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()

    def graph_exclusion_reason(self, smiles):
        """Probe the frozen graph contract through the original feature cache."""
        from rdkit import Chem

        models = self.runtime.models
        try:
            with Chem.rdBase.BlockLogs():
                models._immutable_molecular_features(
                    smiles, False, True, models.GRAPH_FEATURE_SCHEMA_VERSION)
        except Chem.rdchem.MolSanitizeException as error:
            return type(error).__name__
        except ValueError as error:
            known_exclusions = {
                'invalid graph SMILES',
                'graph tower requires a net-neutral molecular graph',
                'graph tower caller requires a single-component molecule',
                'unsupported graph element',
            }
            if len(error.args) != 1 or not isinstance(error.args[0], str) or error.args[0] not in known_exclusions:
                raise
            return error.args[0]
        return None

    def score_fold(self, fold, requests, *, query_batch_size=4, candidate_batch_size=128):
        import torch
        requests = list(requests)
        if any(row.get("fold") != fold for row in requests):
            raise ValueError("every query must use its exact excluded fold; no CV ensemble")
        if len({r["molecule_id"] for r in requests}) != len(requests):
            raise ValueError("duplicate query request")
        if not requests:
            return [], {"fold": fold, "queries": 0, "loaded": False}
        spectrum, molecular, cfg = self.load_fold(fold)
        started = time.monotonic()
        output = []
        try:
            with torch.inference_mode(), torch.autocast(device_type=torch.device(self.device).type, enabled=False):
                for offset in range(0, len(requests), query_batch_size):
                    block = requests[offset:offset + query_batch_size]
                    observed = [self.observed_views(row["spectra"]) for row in block]
                    features = spectrum(**collate_views(observed, device=self.device))
                    if features["fingerprint_logits"].shape[-1] != FP_BITS:
                        raise ValueError("checkpoint fingerprint head is not 4263 bits")
                    for q, row in enumerate(block):
                        values = []
                        candidates = row["candidates"]
                        for start in range(0, len(candidates), candidate_batch_size):
                            selected = candidates[start:start + candidate_batch_size]
                            graph = self.runtime.models.molecular_graph_batch(
                                [c["smiles"] for c in selected], device=self.device)
                            vectors = molecular(**graph).float()
                            values.append(native_scores(features["embedding"][q:q+1].float(),
                                features["fingerprint_logits"][q:q+1].float(), vectors,
                                graph["fingerprints"].float())[0].cpu().numpy())
                        scores = np.concatenate(values) if values else np.empty((0, 3), np.float32)
                        output.append({"molecule_id": row["molecule_id"],
                                       "candidate_ids": [c["candidate_id"] for c in candidates],
                                       "scores": scores})
        finally:
            del spectrum, molecular
            if not self.cache_models and torch.device(self.device).type == "cuda":
                torch.cuda.empty_cache()
        return output, {"fold": fold, "queries": len(requests), "loaded": True,
                        "config": {"d_model": cfg.get("d_model"), "spectrum_layers": cfg.get("spectrum_layers")},
                        "elapsed_seconds": time.monotonic() - started,
                        "fingerprint_bits": FP_BITS, "latent_vectors_ensembled": False,
                        "cache_models": self.cache_models, "model_cache_entries": len(self._model_cache),
                        "model_cache_hits": self.model_cache_hits,
                        "cache_integrity": "snapshot SHA pinned on load; disk stat change forces full hash recheck"}


def map_query_folds(truth_by_fold, canonicalize):
    mapping, aliases = {}, {}
    for fold, rows in truth_by_fold.items():
        for row in rows:
            smiles = row.get("normalized_smiles") or row.get("canonical_smiles")
            if not smiles:
                raise ValueError("CV ground truth lacks serialized structure")
            key = canonicalize(smiles)
            if not key:
                raise ValueError("invalid CV truth identity")
            if key in mapping and mapping[key] != fold:
                raise ValueError("metric identity maps to multiple held-out folds")
            marker = (fold, row["molecule_id"])
            if marker in aliases and aliases[marker] != key:
                raise ValueError("CV molecule ID aliases two metric identities")
            mapping[key], aliases[marker] = fold, key
    return mapping, aliases


def choose_views(row_ids, store, *, seed=20261210, maximum=3):
    if not 1 <= maximum <= 3:
        raise ValueError("at most three views permitted")
    groups = defaultdict(list)
    for row_id in sorted(set(row_ids)):
        view = store.spectrum(row_id)
        if not len(view["mz"]):
            continue
        metadata = np.asarray(view["metadata"])
        label = tuple(float(x) for x in metadata[:2])
        groups[label].append(row_id)
    ordered = []
    for label in sorted(groups):
        groups[label].sort(key=lambda r: hashlib.sha256(f"{seed}:{r}".encode()).digest())
        ordered.append(groups[label])
    picked = []
    while ordered and len(picked) < maximum:
        next_groups = []
        for group in ordered:
            picked.append(group.pop(0))
            if group:
                next_groups.append(group)
            if len(picked) == maximum:
                break
        ordered = next_groups
    if not picked:
        raise ValueError("held-out query has no nonempty original CV view")
    return picked


def mass_pool(masses, views, neutral_mass, *, ppm=15.):
    """Truth-free union of every supported declared-adduct mass hypothesis."""
    if not math.isfinite(ppm) or ppm < 10:
        raise ValueError("candidate mass half-window must be at least 10 ppm")
    hypotheses, unsupported = [], []
    for row in views:
        try:
            value = float(neutral_mass(row["precursor_mz"], row["adduct"]))
            if not math.isfinite(value) or value <= 0:
                raise ValueError("invalid neutral mass")
            hypotheses.append(value)
        except (ValueError, TypeError) as exc:
            unsupported.append(str(exc))
    selected = np.zeros(len(masses), bool)
    support = np.zeros(len(masses), np.int16)
    for center in hypotheses:
        keep = np.abs(masses - center) <= center * ppm * 1e-6
        selected |= keep
        support += keep
    centers = np.asarray(hypotheses, np.float64)
    return np.flatnonzero(selected), {
        "known_adduct_views": len(hypotheses), "unsupported_adduct_views": len(unsupported),
        "unsupported_reasons": sorted(set(unsupported)),
        "neutral_mass_hypotheses": hypotheses,
        "consensus_span_ppm": float(np.ptp(centers) / np.median(centers) * 1e6) if len(centers) else None,
        "max_candidate_view_support": int(support.max()) if len(support) else 0,
        "policy": "union_of_all_declared_supported_adducts; consensus diagnostics only",
        "ppm_half_window": ppm, "truth_forced_into_pool": False}


def rr_at_25(ids, scores, truth):
    values = np.asarray(scores, np.float64)
    if len(ids) != len(values) or not np.isfinite(values).all():
        raise ValueError("candidate score alignment/nonfinite value")
    order = sorted(range(len(ids)), key=lambda i: (-values[i], ids[i]))
    for rank, position in enumerate(order[:25], 1):
        if ids[position] == truth:
            return 1. / rank
    return 0.


def zscore(values):
    values = np.asarray(values, np.float64)
    deviation = float(values.std()) if len(values) else 0.
    return (values - values.mean()) / deviation if deviation > 1e-12 else np.zeros(len(values))


def tune_fusion(rows):
    if not rows or any(row["partition"] != "tuning" for row in rows):
        raise ValueError("fusion selection consumes tuning rows only")
    trials = []
    for weight in FUSION_GRID:
        rrs = [rr_at_25(r["candidate_ids"], (1-weight)*zscore(r["scores"][:, 0])
                       + weight*zscore(r["scores"][:, 1]), r["truth_key"]) for r in rows]
        trials.append({"fingerprint_weight": weight, "mrr_at_25": float(np.mean(rrs))})
    # Ascending grid resolves equal objectives toward cosine-only.
    best = max(trials, key=lambda trial: (trial["mrr_at_25"], -trial["fingerprint_weight"]))
    return best["fingerprint_weight"], trials


def summarize(rows, weight):
    detail = []
    for row in rows:
        ids, scores, key = row["candidate_ids"], row["scores"], row["truth_key"]
        covered = key in ids
        methods = {name: rr_at_25(ids, scores[:, col], key) for col, name in enumerate(
            ("cosine_only", "fp_soft_tanimoto_only", "fp_logitdot_only"))}
        methods["tuned_combo"] = rr_at_25(ids, (1-weight)*zscore(scores[:, 0])
                                               + weight*zscore(scores[:, 1]), key)
        methods["random_same_candidates"] = (
            sum(1/r for r in range(1, min(25, len(ids))+1)) / len(ids) if covered else 0.)
        detail.append({"query_hash": hashlib.sha256(("6c-cv:" + key).encode()).hexdigest(),
                       "fold": row["fold"], "polarity": row["polarity"],
                       "candidate_count": len(ids), "covered": covered, "rr": methods})
    names = ("cosine_only", "fp_soft_tanimoto_only", "fp_logitdot_only",
             "tuned_combo", "random_same_candidates")
    def aggregate(part):
        return {"molecules": len(part), "candidate_coverage": (
                    sum(r["covered"] for r in part)/len(part) if part else None),
                "mrr_at_25": {name: float(np.mean([r["rr"][name] for r in part]))
                             if part else None for name in names}}
    paired = {}
    for name in ("fp_soft_tanimoto_only", "fp_logitdot_only", "tuned_combo"):
        delta = [r["rr"][name] - r["rr"]["cosine_only"] for r in detail]
        paired[name] = {"mean_rr_difference": float(np.mean(delta)) if delta else None,
                        "wins": sum(v > 1e-12 for v in delta),
                        "losses": sum(v < -1e-12 for v in delta),
                        "ties": sum(abs(v) <= 1e-12 for v in delta)}
    return {**aggregate(detail), "paired_vs_cosine": paired, "by_polarity": {
        mode: aggregate([r for r in detail if r["polarity"] == mode])
        for mode in sorted({r["polarity"] for r in detail})}, "per_query": detail}


def run(args):
    import pyarrow.parquet as pq
    import torch
    started = time.monotonic()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError("choose a new output directory")
    root, prepared = Path(args.root).resolve(), Path(args.prepared_dir).resolve()
    runtime = FrozenRuntime(args.source_root)
    scorer = OwnStage5Scorer(root, args.source_root, args.reuse_report, device=args.device,
                            runtime=runtime, cache_models=args.cache_models)
    meta = read_json(prepared / "metadata.json")
    if meta["source"].get("sha256") != RAW_SHA or meta["source"].get("sha256_verified") is not True:
        raise ValueError("prepared official train source is not SHA-verified")
    wanted = ("candidate_catalogue.parquet", "holdout_manifest.json",
              "tuning_records.parquet", "assessment_records.parquet")
    for name in wanted:
        checked(fixed_path(prepared, name), meta["files"][name]["sha256"])
    holdout = read_json(prepared / "holdout_manifest.json")
    tuning, assessment = set(holdout["tuning"]), set(holdout["assessment"])
    if tuning & assessment or len(tuning) != 125 or len(assessment) != 125:
        raise ValueError("locked disjoint 125/125 NP250 partition required")
    truths, queries = {}, {}
    for fold in range(5):
        audit_name = f"stage5/models/fold_{fold}/retriever/fold_training_audit.json"
        audit = read_json(checked(fixed_path(root, audit_name), scorer.verified[audit_name]))
        gt = checked(root / f"cv_splits/fold_{fold}/ground_truth.parquet", audit["ground_truth_sha256"])
        qi = checked(root / f"cv_splits/fold_{fold}/query_indices.parquet", audit["query_indices_sha256"])
        truths[fold] = pq.read_table(gt).to_pylist()
        queries[fold] = pq.read_table(qi).to_pylist()
    key_fold, aliases = map_query_folds(truths, runtime.identity.canonicalize_smiles_to_ik14)
    if not (tuning | assessment) <= key_fold.keys():
        raise ValueError("prepared holdout contains identities without a verified excluded model")
    selected_keys = sorted(tuning | assessment)
    partial = args.max_queries is not None or args.fold is not None
    if partial:
        selected_keys = sorted(tuning)
        if args.fold is not None:
            selected_keys = [k for k in selected_keys if key_fold[k] == args.fold]
        if args.max_queries is not None:
            if args.max_queries < 1 or args.max_queries > 125:
                raise ValueError("smoke maximum is 1..125 tuning queries")
            selected_keys = selected_keys[:args.max_queries]
    cache_name = "stage3/observed_cache/manifest.json"
    checked(root / cache_name, scorer.verified[cache_name])
    store = runtime.store_class(root / "stage3/observed_cache", verify_hashes=True)
    row_ids = defaultdict(list)
    for fold in range(5):
        for row in queries[fold]:
            key = aliases[(fold, row["molecule_id"])]
            if key in selected_keys:
                row_ids[key].append(int(row["row_id"]))
    selected_rows = {key: choose_views(row_ids[key], store, seed=args.seed, maximum=3)
                     for key in selected_keys}
    all_ids = sorted({i for ids in selected_rows.values() for i in ids})
    metadata_path = root / "processed/clean_train_meta.parquet"
    checked(metadata_path, scorer.verified["processed/clean_train_meta.parquet"])
    names = pq.read_schema(metadata_path).names
    if "adduct" not in names:
        raise ValueError("processed metadata lacks observed adduct; recover selected raw rows explicitly")
    headers = pq.read_table(metadata_path, columns=["row_id", "adduct"],
                            filters=[("row_id", "in", all_ids)]).to_pylist()
    adduct_by_row = {int(row["row_id"]): row["adduct"] for row in headers}
    if set(all_ids) != adduct_by_row.keys():
        raise ValueError("selected CV row metadata is incomplete")
    catalogue = pq.read_table(prepared / "candidate_catalogue.parquet").to_pylist()
    ids = [r["candidate_id"] for r in catalogue]
    if len(set(ids)) != len(ids):
        raise ValueError("fixed official candidate catalogue repeats metric identities")
    masses = np.asarray([r["exact_mass"] for r in catalogue], np.float64)
    if not np.isfinite(masses).all():
        raise ValueError("invalid candidate mass")
    requests, pool_diagnostics = [], {}
    graph_invalid = {}
    for key in selected_keys:
        views = [{**store.spectrum(i), "adduct": adduct_by_row[i]} for i in selected_rows[key]]
        pool, diagnostic = mass_pool(masses, views, runtime.adducts.precursor_mz_to_neutral_mass,
                                     ppm=args.ppm)
        candidates = []
        for index in pool:
            row = catalogue[index]
            if row["candidate_id"] not in graph_invalid:
                try:
                    runtime.models._immutable_molecular_features(row["smiles"], False, True,
                        runtime.models.GRAPH_FEATURE_SCHEMA_VERSION)
                    graph_invalid[row["candidate_id"]] = None
                except ValueError as exc:
                    graph_invalid[row["candidate_id"]] = str(exc)
            if graph_invalid[row["candidate_id"]] is None:
                candidates.append({"candidate_id": row["candidate_id"], "smiles": row["smiles"]})
        diagnostic.update(mass_pool_count=len(pool), graph_supported_count=len(candidates))
        pool_diagnostics[key] = diagnostic
        p = {(bool(v["metadata"][0]), bool(v["metadata"][1])) for v in views}
        polarity = ("unknown" if any(state not in {(True, False), (False, True)} for state in p)
                    else "mixed" if len(p) > 1 else "positive_only" if next(iter(p))[0] else "negative_only")
        requests.append({"molecule_id": key, "truth_key": key, "fold": key_fold[key],
                         "partition": "tuning" if key in tuning else "assessment",
                         "spectra": views, "candidates": candidates, "polarity": polarity})
    # Observation overlap is diagnostic; it never changes selected views or pools.
    prepared_views = defaultdict(list)
    for filename in ("tuning_records.parquet", "assessment_records.parquet"):
        for row in pq.read_table(prepared / filename).to_pylist():
            if row["molecule_id"] in selected_rows:
                prepared_views[row["molecule_id"]].append(row)
    overlaps = 0
    for request in requests:
        for view in request["spectra"]:
            for row in prepared_views[request["molecule_id"]]:
                if row["adduct"] != view["adduct"] or abs(row["precursor_mz"]-view["precursor_mz"]) > 1e-6:
                    continue
                peaks = runtime.spectra.clean_spectrum(row["mzs"], row["intensities"],
                                                       row["precursor_mz"], top_k=256)
                if (len(peaks.mzs) == len(view["mz"])
                        and np.allclose(peaks.mzs, view["mz"], atol=2e-5, rtol=0)
                        and np.allclose(peaks.intensities, view["intensity"], atol=2e-6, rtol=0)):
                    overlaps += 1
                    break
    scored, timings = {}, []
    for fold in sorted({r["fold"] for r in requests}):
        members = [r for r in requests if r["fold"] == fold]
        values, timing = scorer.score_fold(fold, members,
            query_batch_size=args.query_batch_size, candidate_batch_size=args.candidate_batch_size)
        scored.update({r["molecule_id"]: r for r in values})
        timings.append(timing)
        print(json.dumps({"event": "ablation_fold_complete", **timing}), flush=True)
    rows = [{**r, "candidate_ids": scored[r["molecule_id"]]["candidate_ids"],
             "scores": scored[r["molecule_id"]]["scores"]} for r in requests]
    tuning_rows = [r for r in rows if r["partition"] == "tuning"]
    weight, trials = tune_fusion(tuning_rows)
    # Exactly one assessment aggregation, after the weight is frozen.
    assessment_rows = [r for r in rows if r["partition"] == "assessment"]
    assessment_result = summarize(assessment_rows, weight) if assessment_rows else None
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {"format": "casmi26-stage6c-own-stage5-ablation-v1",
              "status": "PARTIAL_TUNING_SMOKE" if partial else "NP250_CHANNEL_ABLATION_COMPLETED",
              "partial": partial, "assessment_evaluated": bool(assessment_rows),
              "assessment_labels_used_for_weight_selection": False,
              "fingerprint_weight_selected_on_tuning_only": weight, "tuning_trials": trials,
              "tuning": summarize(tuning_rows, weight), "assessment": assessment_result,
              "reuse_report_sha256": digest(args.reuse_report),
              "source_sha256": runtime.source_sha256,
              "prepared_metadata_sha256": digest(prepared / "metadata.json"),
              "prepared_used_files": {name: meta["files"][name] for name in wanted},
              "ablation_source_sha256": digest(Path(__file__)),
              "candidate_pool": "fixed all-official structures; observed-adduct mass union; no truth injection",
              "evaluation_scope": "Class2-style known-structure retrieval; not Class3",
              "electron_mass_correction_applied": False,
              "crossfit_limit": "Each query model excluded its identity fold. Other fold models may have "
                  "seen assessment identities; this is ordinary crossfit, not strict nested validation.",
              "observation_policy": "original audited CV query rows; deterministic diversity sampling <=3; "
                  "frozen training cache cleaning and exact 8D metadata",
              "prepared_view_overlap": {"matched_selected_views": overlaps,
                  "selected_views": sum(len(r["spectra"]) for r in rows),
                  "comparison": "same adduct; precursor atol1e-6; trained-clean m/z atol2e-5 and intensity atol2e-6"},
              "fingerprints": {"bits": FP_BITS, "morgan": "4096 bits radius2 no chirality",
                  "maccs": 167, "source": "fresh exact frozen molecular_graph_batch; no imported fingerprint pool",
                  "soft_tanimoto": "sigmoid(raw_logits) using all4263bits"},
              "invalid_graph_candidates": len([x for x in graph_invalid.values() if x is not None]),
              "invalid_graph_reasons": sorted({x for x in graph_invalid.values() if x is not None}),
              "pool_diagnostics": {hashlib.sha256(("6c-cv:"+k).encode()).hexdigest(): v
                                   for k, v in pool_diagnostics.items()},
              "fold_timings": timings, "loaded_folds": scorer.loaded_folds,
              "elapsed_seconds": time.monotonic()-started,
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device)
                  if str(args.device).startswith("cuda") else None,
              "leaderboard_gain_claimed": False}
    (output_dir / "ablation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "ablation_complete", "status": report["status"],
                      "elapsed_seconds": report["elapsed_seconds"],
                      "assessment": {k: v for k, v in assessment_result.items() if k != "per_query"}
                      if assessment_result else None}, default=str), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source-root", "prepared-dir", "reuse-report", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-models", action="store_true", help="retain at most five verified fold pairs; default off")
    parser.add_argument("--ppm", type=float, default=15.)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--query-batch-size", type=int, default=4)
    parser.add_argument("--candidate-batch-size", type=int, default=128)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--fold", type=int, choices=range(5))
    args = parser.parse_args(argv)
    if args.query_batch_size < 1 or args.candidate_batch_size < 1:
        parser.error("batch sizes must be positive")
    run(args)


if __name__ == "__main__":
    main()


