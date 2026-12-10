"""Original same-formula trainer; outputs contain protected competition data.

Oracle-formula Class-2 isomer CV, not end-to-end retrieval or an LB estimate.
Assessment is scored once after tuning-only selection. NPZ caches forbid pickle.
"""
from __future__ import annotations
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
OFFICIAL_SHA256 = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def log(event, **fields):
    print(json.dumps({"event": event, **fields}, sort_keys=True, allow_nan=False), flush=True)


class DeadlineExceeded(RuntimeError):
    pass


class Deadline:
    def __init__(self, maximum_seconds):
        if maximum_seconds is not None and (not math.isfinite(maximum_seconds) or maximum_seconds <= 0):
            raise ValueError("optional wall-clock limit must be finite and positive")
        self.started = time.monotonic()
        self.maximum_seconds = float(maximum_seconds) if maximum_seconds is not None else math.inf
    def elapsed(self):
        return time.monotonic() - self.started
    def remaining(self):
        return self.maximum_seconds - self.elapsed()
    def check(self, reserve=0.0):
        if self.remaining() <= reserve:
            raise DeadlineExceeded("total wall-clock deadline reached")


def seeded_order(values, seed, namespace):
    return sorted(values, key=lambda value: (hashlib.sha256(
        f"{seed}|{namespace}|{value}".encode()).hexdigest(), value))


def choose_candidates(members, truth, maximum, rng):
    """Supervised training positive plus real training-partition isomers only."""
    unique = sorted(set(members))
    if truth not in unique or len(unique) < 2:
        raise ValueError("training truth missing or fewer than two genuine isomers")
    others = [member for member in unique if member != truth]
    selected = [truth] + rng.sample(others, min(maximum - 1, len(others)))
    rng.shuffle(selected)
    return selected


def rank_statistics(candidate_ids, scores, truth):
    if len(candidate_ids) != len(scores) or len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate IDs and scores must align and be unique")
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite evaluation score")
    ordered = sorted(zip(candidate_ids, scores.tolist()), key=lambda pair: (-pair[1], pair[0]))
    rank = next((index + 1 for index, (key, _) in enumerate(ordered) if key == truth), None)
    reciprocal = 1.0 / rank if rank is not None and rank <= 25 else 0.0
    random_baseline = (sum(1.0 / index for index in range(1, min(25, len(ordered)) + 1))
                       / len(ordered) if truth in candidate_ids and ordered else 0.0)
    return {"rank": rank, "reciprocal_rank_at_25": reciprocal,
            "top1": float(rank == 1), "candidate_covered": truth in candidate_ids,
            "candidate_count": len(candidate_ids), "random_mrr_at_25": random_baseline}


def summarize_metrics(rows):
    if not rows:
        return {"queries": 0, "mrr_at_25": None, "top1": None,
                "candidate_coverage": None, "random_mrr_at_25": None}
    return {"queries": len(rows),
            "mrr_at_25": sum(row["reciprocal_rank_at_25"] for row in rows) / len(rows),
            "top1": sum(row["top1"] for row in rows) / len(rows),
            "candidate_coverage": sum(row["candidate_covered"] for row in rows) / len(rows),
            "random_mrr_at_25": sum(row["random_mrr_at_25"] for row in rows) / len(rows),
            "singleton_candidates": sum(row["candidate_count"] == 1 for row in rows),
            "zero_candidates": sum(row["candidate_count"] == 0 for row in rows)}


def read_records(path, selected_keys=None):
    import pyarrow.parquet as pq
    result = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            key = row["molecule_id"]
            if selected_keys is None or key in selected_keys:
                result.setdefault(key, []).append(row)
    return result


def load_prepared(directory, maximum_groups, seed, expected_sha, deadline):
    import pyarrow.parquet as pq
    directory = Path(directory).resolve(strict=True)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8-sig"))
    if metadata.get("rdkit_version") != "2026.03.3":
        raise ValueError("prepared data has wrong RDKit identity version")
    if not metadata.get("source", {}).get("sha256_verified"):
        raise ValueError("prepared official train SHA-256 was not independently verified")
    if metadata["source"]["sha256"] != expected_sha:
        raise ValueError("prepared input is not the expected official training snapshot")
    for filename in ("candidate_catalogue.parquet", "train_records.parquet",
                     "tuning_records.parquet", "assessment_records.parquet",
                     "train_groups.json", "holdout_manifest.json"):
        deadline.check()
        if digest_file(directory / filename) != metadata["files"][filename]["sha256"]:
            raise ValueError(f"prepared file integrity mismatch: {filename}")
    split = json.loads((directory / "holdout_manifest.json").read_text())
    tuning_keys, assessment_keys = set(split["tuning"]), set(split["assessment"])
    if tuning_keys & assessment_keys:
        raise ValueError("tuning and assessment identities overlap")
    reserved = tuning_keys | assessment_keys
    if set(split["training_excluded_holdout_identities"]) != reserved:
        raise ValueError("holdout exclusion manifest differs from fixed partitions")
    catalogue = {row["candidate_id"]: row for row in pq.read_table(
        directory / "candidate_catalogue.parquet").to_pylist()}
    all_groups = json.loads((directory / "train_groups.json").read_text())
    formulas = seeded_order(all_groups, seed, "training_formula_group")
    selected_formulas = formulas[:maximum_groups] if maximum_groups else formulas
    groups = {formula: all_groups[formula] for formula in selected_formulas}
    for formula, members in all_groups.items():
        if len(members) < 2 or len(set(members)) != len(members):
            raise ValueError("invalid true-isomer group")
        if reserved & set(members):
            raise ValueError("held-out identity appears in a training group")
        if any(catalogue[key]["formula"] != formula for key in members):
            raise ValueError("training group contains a different-formula negative")
    selected_keys = {key for members in groups.values() for key in members}
    training = read_records(directory / "train_records.parquet", selected_keys)
    for batch in pq.ParquetFile(directory / "train_records.parquet").iter_batches(
            columns=["molecule_id"], batch_size=65536):
        if reserved & set(batch.column(0).to_pylist()):
            raise ValueError("held-out identity leaked into another source's training views")
    tuning = read_records(directory / "tuning_records.parquet")
    assessment = read_records(directory / "assessment_records.parquet")
    if set(tuning) != tuning_keys or set(assessment) != assessment_keys:
        raise ValueError("evaluation records differ from fixed identity partitions")
    for records in (training, tuning, assessment):
        for key, views in records.items():
            if len(views) > 3:
                raise ValueError("more than three views per molecule")
            if any(row["formula"] != catalogue[key]["formula"] for row in views):
                raise ValueError("record/candidate molecular formula mismatch")
    formula_index = {}
    for key, candidate in catalogue.items():
        formula_index.setdefault(candidate["formula"], []).append(key)
    coverage = {"total_prepared_training_groups": len(all_groups),
                "selected_training_groups_before_model_filters": len(groups),
                "total_prepared_group_identities": sum(len(members) for members in all_groups.values()),
                "selected_training_group_identities_before_model_filters": len(selected_keys),
                "fixed_tuning_identities": len(tuning), "fixed_assessment_identities": len(assessment),
                "holdout_manifest_sha256": digest_file(directory / "holdout_manifest.json"),
                "singleton_formula_holdout": split["singleton_formula_holdout"]}
    return {"catalogue": catalogue, "groups": groups, "training": training,
            "tuning": tuning, "assessment": assessment, "formula_index": formula_index,
            "coverage": coverage, "metadata": metadata,
            "prepared_metadata_sha256": digest_file(directory / "metadata.json")}


class FeatureCache:
    """Source-bound bounded-memory NPZ cache, never object arrays or pickle."""
    def __init__(self, root, binding, memory_items=2048):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "cache_manifest.json"
        self.binding, self.memory_items = binding, memory_items
        self.memory = OrderedDict()
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            if self.manifest["binding"] != binding:
                raise ValueError("feature cache source/config binding mismatch")
        else:
            if any(self.root.iterdir()):
                raise ValueError("existing feature cache lacks verifiable manifest")
            self.manifest = {"schema_version": 1, "binding": binding,
                             "allow_pickle": False, "files": {}}
            self.flush()
    def flush(self):
        temporary = self.manifest_path.with_suffix(".json.tmp")
        dump_json(temporary, self.manifest)
        temporary.replace(self.manifest_path)
    def get(self, kind, key, builder):
        if not key.isalnum() or kind not in {"graph", "spectrum"}:
            raise ValueError("unsafe feature-cache key")
        name = f"{kind}_{key}.npz"
        if name in self.memory:
            self.memory.move_to_end(name)
            return self.memory[name]
        path = self.root / name
        if path.exists():
            expected = self.manifest["files"].get(name)
            if not expected or digest_file(path) != expected:
                raise ValueError("feature cache content is unbound or hash-mismatched")
            with np.load(path, allow_pickle=False) as archive:
                value = {field: (archive[field].item() if archive[field].ndim == 0 else archive[field])
                         for field in archive.files}
        else:
            value = builder()
            encoded = {field: np.asarray(item) for field, item in value.items()}
            if any(item.dtype.hasobject for item in encoded.values()):
                raise ValueError("object array forbidden in clean feature cache")
            np.savez_compressed(path, **encoded)
            self.manifest["files"][name] = digest_file(path)
            if len(self.manifest["files"]) % 100 == 0:
                self.flush()
        self.memory[name] = value
        self.memory.move_to_end(name)
        while len(self.memory) > self.memory_items:
            self.memory.popitem(last=False)
        return value


class PreparedFeatures:
    def __init__(self, data, cache, model_module, max_peaks, eval_candidates, seed, deadline):
        self.data, self.cache, self.module = data, cache, model_module
        self.max_peaks, self.eval_candidates = max_peaks, eval_candidates
        self.seed, self.deadline = seed, deadline
        self.filtered = Counter()
        self.supported_graphs = set()
        self.views, self.groups, self.evaluation_candidates = {}, {}, {}
    def graph(self, key):
        return self.cache.get("graph", key, lambda: self.module.featurize_candidate(
            self.data["catalogue"][key]["smiles"]))
    def spectrum(self, record):
        return self.cache.get("spectrum", record["record_id"], lambda: self.module.featurize_spectrum(
            record["mzs"], record["intensities"], record["precursor_mz"],
            record["polarity"], max_peaks=self.max_peaks, adduct=record["adduct"]))
    def prepare(self):
        required_graphs = {key for members in self.data["groups"].values() for key in members}
        for split_name in ("tuning", "assessment"):
            for key in sorted(self.data[split_name]):
                formula = self.data["catalogue"][key]["formula"]
                members = seeded_order(self.data["formula_index"][formula], self.seed,
                                       f"evaluation_candidates:{formula}")
                members = members[:self.eval_candidates] if self.eval_candidates else members
                # Fixed hash shortlist; no evaluation truth is forced into it.
                self.evaluation_candidates[(split_name, key)] = members
                required_graphs.update(members)
        for index, key in enumerate(sorted(required_graphs)):
            self.deadline.check()
            try:
                self.graph(key)
                self.supported_graphs.add(key)
            except self.module.UnsupportedCandidate as error:
                self.filtered[f"graph:{type(error).__name__}:{error}"] += 1
            if index % 100 == 0:
                log("graph_precompute", completed=index + 1, total=len(required_graphs),
                    elapsed_seconds=round(self.deadline.elapsed(), 2))
        for split_name in ("training", "tuning", "assessment"):
            self.views[split_name] = {}
            for key, records in sorted(self.data[split_name].items()):
                kept = []
                for record in records:
                    self.deadline.check()
                    try:
                        self.spectrum(record)
                        kept.append(record)
                    except self.module.UnsupportedAdduct as error:
                        self.filtered[f"{split_name}:spectrum:{type(error).__name__}:{error}"] += 1
                self.views[split_name][key] = kept
        for formula, members in self.data["groups"].items():
            usable = [key for key in members if key in self.supported_graphs
                      and self.views["training"].get(key)]
            if len(usable) >= 2:
                self.groups[formula] = usable
            else:
                self.filtered["training:group_with_fewer_than_two_supported_true_isomers"] += 1
        self.cache.flush()
        log("precompute_complete", training_groups=len(self.groups), filtered=dict(self.filtered),
            cache_files=len(self.cache.manifest["files"]))
        if not self.groups:
            raise ValueError("no model-supported same-formula training groups")
        return self


def to_device(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def score_views(model, module, features, records, candidate_ids, device, chunk_pairs):
    """Return [views,candidates]; aggregate each molecule by arithmetic view mean."""
    if not records or not candidate_ids:
        raise ValueError("score_views requires real views and candidate graphs")
    pairs = [(features.spectrum(record), features.graph(key))
             for record in records for key in candidate_ids]
    pieces = []
    for offset in range(0, len(pairs), chunk_pairs):
        if hasattr(features, "deadline"):
            features.deadline.check()
        batch = to_device(module.collate_pairs(pairs[offset:offset + chunk_pairs]), device)
        output = model(batch)
        if output.ndim != 1 or not torch.isfinite(output).all():
            raise ValueError("model produced invalid pair logits")
        pieces.append(output)
    return torch.cat(pieces).reshape(len(records), len(candidate_ids))


def train_step(model, module, features, query, candidates, optimizer, device,
               chunk_pairs, temperature, query_weight=1.0):
    records, truth = query
    optimizer.zero_grad(set_to_none=True)
    matrix = score_views(model, module, features, records, candidates, device, chunk_pairs)
    logits = matrix.mean(dim=0)[None, :] / temperature
    target = torch.tensor([candidates.index(truth)], device=device)
    loss = F.cross_entropy(logits, target) * query_weight
    if not torch.isfinite(loss):
        raise ValueError("nonfinite true-isomer InfoNCE/ListNet loss")
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(gradient):
        raise ValueError("nonfinite model gradient")
    optimizer.step()
    return float(loss.detach()), float(gradient)


@torch.no_grad()
def evaluate(models, features, split_name, device, chunk_pairs):
    models = list(models)
    if not models:
        raise ValueError("evaluation needs an original trained model")
    for model in models:
        model.eval()
    results, polarity_results = [], {"positive": [], "negative": []}
    missing_spectrum_queries = 0
    for truth in sorted(features.data[split_name]):
        features.deadline.check()
        records = features.views[split_name][truth]
        candidates = [key for key in features.evaluation_candidates[(split_name, truth)]
                      if key in features.supported_graphs]
        if not records or not candidates:
            result = rank_statistics([], [], truth)
            result.update(molecule_id=truth, missing_supported_spectrum=not records)
            results.append(result)
            missing_spectrum_queries += int(not records)
            for polarity, name in ((1, "positive"), (-1, "negative")):
                if any(record["polarity"] == polarity for record in features.data[split_name][truth]):
                    polarity_results[name].append(result)
            continue
        model_scores = [score_views(model, features.module, features, records, candidates,
                                    device, chunk_pairs).float().cpu().numpy() for model in models]
        matrix = np.mean(model_scores, axis=0)
        result = rank_statistics(candidates, matrix.mean(axis=0), truth)
        result["molecule_id"] = truth
        results.append(result)
        for polarity, name in ((1, "positive"), (-1, "negative")):
            selected = [index for index, record in enumerate(records) if record["polarity"] == polarity]
            if selected:
                polarity_results[name].append(rank_statistics(candidates, matrix[selected].mean(axis=0), truth))
            elif any(record["polarity"] == polarity for record in features.data[split_name][truth]):
                polarity_results[name].append(rank_statistics([], [], truth))
    return {"overall": summarize_metrics(results),
            "per_polarity": {name: summarize_metrics(rows) for name, rows in polarity_results.items()},
            "missing_supported_spectrum_queries": missing_spectrum_queries,
            "rows": results, "scope": "oracle-formula Class2 isomer ranking; not end-to-end retrieval"}


def save_checkpoint(path, model, configuration):
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.save({"state_dict": state, "model_config": model.configuration(),
                "training_config": configuration}, path)
    return digest_file(path)


def load_checkpoint(path, module, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = module.NegPhysCrossScorer(**checkpoint["model_config"]["constructor"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device)


def read_np_keys(path, expected_hash, training_keys):
    if path is None:
        return set(), {"verified_np_key_file": None, "weighted_training_np_identities": 0,
                       "note": "No verified NP training keys; no Enveda-wide NP inference."}
    if not expected_hash or digest_file(path) != expected_hash:
        raise ValueError("--np-key-file requires matching --np-key-sha256")
    text = Path(path).read_text(encoding="utf-8-sig")
    keys = set(json.loads(text) if text.lstrip().startswith("[") else text.splitlines())
    keys = {str(key).strip() for key in keys if str(key).strip()}
    if any(len(key) != 14 or not key.isalpha() or not key.isupper() for key in keys):
        raise ValueError("NP key file must contain canonical identity keys")
    weighted = keys & training_keys
    return weighted, {"verified_np_key_file": str(path), "sha256": expected_hash,
                       "provided_np_identities": len(keys),
                       "weighted_training_np_identities": len(weighted),
                       "note": "Zero remaining NP training identities is reported without inventing NP labels."}


def peak_memory(device):
    import os
    rss = None
    maximum_rss = None
    try:
        import psutil
        rss = psutil.Process(os.getpid()).memory_info().rss
    except ImportError:
        pass
    try:
        import resource
        import sys
        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        maximum_rss = int(maximum * (1024 if sys.platform != "darwin" else 1))
    except ImportError:
        pass
    cuda = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return {"process_rss_bytes_observed": rss, "process_peak_rss_bytes": maximum_rss,
            "cuda_peak_allocated_bytes": cuda,
            "intended_ram_limit_bytes": 24 * 1024**3,
            "intended_vram_limit_bytes": 12 * 1024**3}


def run(args):
    import os
    import negphys as module
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    deadline = Deadline(args.max_seconds)
    output = Path(args.output_dir).resolve()
    source_root = Path(__file__).resolve().parents[1]
    if output.is_relative_to(source_root):
        raise ValueError("protected training outputs must be OUTSIDE the source repository directory")
    if output.exists():
        raise FileExistsError("training --output-dir must be NEW")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "initializing", "competition_data_do_not_commit": True,
              "assessment_evaluations": 0, "seeds": [], "score_gain_claimed": False,
              "scope": "oracle-formula same-candidate Class2 isomer ranking only",
              "training_driver_sha256": digest_file(Path(__file__)),
              "model_source_sha256": digest_file(Path(module.__file__)),
              "config": {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()}}
    cache = None
    observed_rss = []
    try:
        data = load_prepared(args.prepared_dir, args.max_train_groups, args.data_seed,
                             args.expected_train_sha256, deadline)
        report["data_coverage"] = data["coverage"]
        report["official_input_sha256"] = data["metadata"]["source"]["sha256"]
        report["prepared_metadata_sha256"] = data["prepared_metadata_sha256"]
        binding = {"model_source_sha256": report["model_source_sha256"],
                   "prepared_metadata_sha256": data["prepared_metadata_sha256"],
                   "official_input_sha256": report["official_input_sha256"],
                   "feature_schema": module.FEATURE_SCHEMA, "max_peaks": args.max_peaks,
                   "training_driver_sha256": report["training_driver_sha256"]}
        cache_path = Path(args.cache_dir).resolve() if args.cache_dir else output / "cache"
        if cache_path.is_relative_to(source_root):
            raise ValueError("feature cache must be outside source directory")
        cache = FeatureCache(cache_path, binding, args.cache_memory_items)
        features = PreparedFeatures(data, cache, module, args.max_peaks,
                                    args.max_eval_candidates, args.data_seed, deadline).prepare()
        report["filtered_capability_counts"] = dict(features.filtered)
        report["actual_training_groups"] = len(features.groups)
        training_keys = {key for members in features.groups.values() for key in members}
        report["actual_training_identities"] = len(training_keys)
        identity_path = output / "training_identities.json"
        dump_json(identity_path, sorted(training_keys))
        report["training_identity_manifest"] = {
            "file": identity_path.name, "sha256": digest_file(identity_path),
            "count": len(training_keys), "scope": "actual upstream training query identities only",
            "competition_data_do_not_commit": True}
        np_keys, np_report = read_np_keys(args.np_key_file, args.np_key_sha256, training_keys)
        report["np_weighting"] = np_report
        report["negative_polarity_loss_weight"] = 2.0
        report["verified_np_loss_weight"] = 2.0
        report["cache_manifest_sha256"] = digest_file(cache.manifest_path)
        if args.prepare_only:
            report["status"] = "prepared_only_no_training_or_assessment"
            return report
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; CPU fallback is not automatic")
        torch.set_num_threads(args.cpu_threads)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            # Initialize the CUDA allocator before resetting its counters.
            probe = torch.empty(1, device=device)
            del probe
            torch.cuda.reset_peak_memory_stats(device)
        group_order = sorted(features.groups)
        checkpoints = []
        reserve_seconds = min(900.0, max(1.0, args.max_seconds * 0.15)) if args.max_seconds is not None else 0.0
        for seed_number, seed in enumerate(args.seeds):
            deadline.check(reserve_seconds)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            torch.use_deterministic_algorithms(True, warn_only=False)
            rng = random.Random(seed)
            model = module.NegPhysCrossScorer(hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
            seed_budget = max(0.0, (deadline.remaining() - reserve_seconds) / (len(args.seeds) - seed_number))
            seed_end = time.monotonic() + seed_budget
            seed_report = {"seed": seed, "steps": 0, "losses": [], "tuning_checks": [],
                           "timeout": False, "best_tuning_mrr_at_25": None}
            report["seeds"].append(seed_report)
            visited_groups, visited_queries = set(), set()
            best = -math.inf
            checkpoint_path = output / f"negphys_seed_{seed}.pt"
            for step in range(args.steps_per_seed):
                if time.monotonic() >= seed_end or deadline.remaining() <= reserve_seconds:
                    seed_report["timeout"] = True
                    break
                if step % len(group_order) == 0:
                    rng.shuffle(group_order)
                formula = group_order[step % len(group_order)]
                members = features.groups[formula]
                truth = rng.choice(members)
                all_views = features.views["training"][truth]
                available_polarities = sorted({record["polarity"] for record in all_views})
                polarity = rng.choice(available_polarities)
                views = [record for record in all_views if record["polarity"] == polarity][:3]
                candidates = choose_candidates(members, truth, args.train_candidates, rng)
                if any(data["catalogue"][key]["formula"] != data["catalogue"][truth]["formula"]
                       for key in candidates):
                    raise ValueError("different-formula negative entered training step")
                weight = (2.0 if polarity == -1 else 1.0) * (2.0 if truth in np_keys else 1.0)
                model.train()
                loss, gradient = train_step(model, module, features, (views, truth), candidates,
                                            optimizer, device, args.chunk_pairs, args.temperature, weight)
                visited_groups.add(formula)
                visited_queries.add(truth)
                seed_report["steps"] += 1
                seed_report["losses"].append({"step": step + 1, "loss": loss, "gradient_norm": gradient,
                                               "polarity": polarity, "loss_weight": weight})
                if step == 0 or (step + 1) % 10 == 0:
                    memory = peak_memory(device)
                    if memory["process_rss_bytes_observed"] is not None:
                        observed_rss.append(memory["process_rss_bytes_observed"])
                    if memory["cuda_peak_allocated_bytes"] >= 12 * 1024**3:
                        raise RuntimeError("12 GiB intended VRAM limit exceeded")
                    if observed_rss and max(observed_rss) >= 24 * 1024**3:
                        raise RuntimeError("24 GiB intended RAM limit exceeded")
                    log("training_step", seed=seed, step=step + 1, loss=loss,
                        elapsed_seconds=round(deadline.elapsed(), 3), **memory)
                should_evaluate = step == 0 or (step + 1) % args.eval_every == 0 or step + 1 == args.steps_per_seed
                if should_evaluate:
                    tuning = evaluate([model], features, "tuning", device, args.chunk_pairs)
                    score = tuning["overall"]["mrr_at_25"]
                    if score is None:
                        raise ValueError("empty tuning metrics")
                    seed_report["tuning_checks"].append({"step": step + 1, **tuning["overall"],
                                                         "per_polarity": tuning["per_polarity"]})
                    if score > best:
                        best = score
                        seed_report["best_tuning_mrr_at_25"] = score
                        checkpoint_sha = save_checkpoint(checkpoint_path, model,
                            {"seed": seed, "step": step + 1, "binding": binding,
                             "objective": "weighted same-formula InfoNCE/ListNet cross-entropy",
                             "temperature": args.temperature, "assessment_used_for_selection": False})
                        seed_report["checkpoint_sha256"] = checkpoint_sha
                        seed_report["best_step"] = step + 1
                        dump_json(output / f"tuning_seed_{seed}.json", tuning)
                    log("tuning_evaluation", seed=seed, step=step + 1, **tuning["overall"])
            seed_report["visited_formula_groups"] = len(visited_groups)
            seed_report["visited_query_identities"] = len(visited_queries)
            if checkpoint_path.exists():
                checkpoints.append((checkpoint_path, seed_report["best_tuning_mrr_at_25"]))
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if not checkpoints:
            raise DeadlineExceeded("no complete tuning-selected own checkpoint before deadline")
        best_path, best_score = max(checkpoints, key=lambda item: (item[1], item[0].name))
        selected_paths = [best_path]
        if len(checkpoints) > 1:
            ensemble_models = [load_checkpoint(path, module, device) for path, _ in checkpoints]
            ensemble_tuning = evaluate(ensemble_models, features, "tuning", device, args.chunk_pairs)
            dump_json(output / "tuning_ensemble.json", ensemble_tuning)
            report["ensemble_tuning"] = ensemble_tuning["overall"]
            if ensemble_tuning["overall"]["mrr_at_25"] > best_score:
                selected_paths = [path for path, _ in checkpoints]
            del ensemble_models
        report["selection_rule"] = "best tuning checkpoint or equal-logit seed ensemble; assessment never used"
        report["selected_checkpoints"] = [{"file": path.name, "sha256": digest_file(path)}
                                           for path in selected_paths]
        deadline.check()
        selected_models = [load_checkpoint(path, module, device) for path in selected_paths]
        report["assessment_evaluations"] += 1
        assessment = evaluate(selected_models, features, "assessment", device, args.chunk_pairs)
        dump_json(output / "assessment_once.json", assessment)
        report["assessment"] = {key: value for key, value in assessment.items() if key != "rows"}
        report["status"] = "complete"
        report["memory"] = peak_memory(device)
        report["memory"]["maximum_sampled_process_rss_bytes"] = max(observed_rss) if observed_rss else None
        report["timeout"] = any(seed["timeout"] for seed in report["seeds"])
        return report
    except DeadlineExceeded as error:
        report["status"] = "deadline_exceeded_incomplete"
        report["timeout"] = True
        report["error"] = str(error)
        return report
    except Exception as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        raise
    finally:
        if cache is not None:
            cache.flush()
        report["elapsed_seconds"] = round(deadline.elapsed(), 3)
        report["hard_deadline_seconds"] = args.max_seconds
        dump_json(output / "training_report.json", report)
        log("training_run_terminal", status=report["status"], elapsed_seconds=report["elapsed_seconds"],
            assessment_evaluations=report["assessment_evaluations"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--expected-train-sha256", default=OFFICIAL_SHA256)
    parser.add_argument("--np-key-file", type=Path)
    parser.add_argument("--np-key-sha256")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261210, 20261211])
    parser.add_argument("--data-seed", type=int, default=20261210)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--max-train-groups", type=int, default=512,
                        help="Deterministic cap on complete formula groups; 0 means all")
    parser.add_argument("--max-eval-candidates", type=int, default=0,
                        help="0=all same-formula candidates; positive hash shortlist, never force truth")
    parser.add_argument("--train-candidates", type=int, default=16)
    parser.add_argument("--steps-per-seed", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--max-peaks", type=int, choices=(64, 96), default=96)
    parser.add_argument("--chunk-pairs", type=int, default=16)
    parser.add_argument("--cache-memory-items", type=int, default=2048)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if not 8 <= args.train_candidates <= 16:
        parser.error("--train-candidates must be in 8..16; smaller genuine groups use all members")
    if (args.steps_per_seed < 1 or args.eval_every < 1 or args.chunk_pairs < 1
            or args.cache_memory_items < 1 or args.cpu_threads < 1 or args.max_train_groups < 0
            or args.max_eval_candidates < 0 or args.temperature <= 0):
        parser.error("invalid positive count, temperature or nonnegative cap")
    if len(args.seeds) < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("seeds must be nonempty and unique")
    report = run(args)
    return 0 if report["status"] in {"complete", "prepared_only_no_training_or_assessment"} else 2


def _subprocess_main(argv):
    raise SystemExit(main(argv))


def supervised_cli(argv=None):
    """Use a supervised process only when the caller specifies a time limit.

    Cooperative checks preserve reports normally; a stuck native/GPU call is
    terminated by the parent at the absolute CLI budget instead of accruing cost.
    """
    import multiprocessing
    import sys
    arguments = sys.argv[1:] if argv is None else list(argv)
    guard = argparse.ArgumentParser(add_help=False)
    guard.add_argument("--max-seconds", type=float, default=None)
    guard.add_argument("--output-dir", type=Path)
    known, _ = guard.parse_known_args(arguments)
    if known.max_seconds is None:
        return main(arguments)
    if not math.isfinite(known.max_seconds) or known.max_seconds <= 0:
        raise ValueError("optional CLI wall-clock limit must be finite and positive")
    context = multiprocessing.get_context("spawn")
    worker = context.Process(target=_subprocess_main, args=(arguments,))
    started = time.monotonic()
    worker.start()
    worker.join(timeout=max(0.0, known.max_seconds - (time.monotonic() - started)))
    if worker.is_alive():
        worker.terminate()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)
        terminal = {"status": "hard_process_deadline_exceeded", "timeout": True,
                    "hard_deadline_seconds": known.max_seconds,
                    "elapsed_seconds_including_cleanup": round(time.monotonic() - started, 3),
                    "assessment_complete": False, "score_gain_claimed": False}
        if known.output_dir is not None:
            destination = known.output_dir.resolve()
            source_root = Path(__file__).resolve().parents[1]
            if destination.is_dir() and not destination.is_relative_to(source_root):
                dump_json(destination / "training_supervisor_timeout.json", terminal)
        log("hard_process_deadline", **terminal)
        return 2
    return worker.exitcode or 0


if __name__ == "__main__":
    raise SystemExit(supervised_cli())

