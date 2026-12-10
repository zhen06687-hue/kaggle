"""Strict positive [M+H]+, one-observed-view adapter over the audited own ports.

Models are the original author MSG checkpoints. No old shared prediction cache
is opened. Missing measurement conditions remain unavailable. Actual supported
backend errors propagate. Model loading occurs only after a fresh byte gate.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import types
from collections import Counter

import numpy as np

try:
    from . import verify_forward_assets as gate
except ImportError:
    import verify_forward_assets as gate

FEATURE_NAMES = (
    "iceberg_entropy", "iceberg_cosine", "iceberg_available",
    "glacier_entropy", "glacier_cosine", "glacier_available",
    "z_iceberg", "z_glacier", "z_forward_mean", "forward_any_available",
)
TIMSTOF_REFERENCE = "https://www.bruker.com/en/products-and-solutions/mass-spectrometry/timstof.html"
SIMILARITY_FUNCTIONS = {
    "_entropy_weights", "_pair_entropy", "_aligned_scores", "_prepared_peaks",
    "entropy_similarity", "sqrt_cosine_similarity",
}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def instrument_family(value):
    """Classify an observed analyzer name; never fill a missing instrument."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if re.search(r"orbitrap", text, re.I):
        return "Orbitrap"
    if re.search(r"tims[\s_-]*tof", text, re.I):
        return "QTOF"
    if re.fullmatch(r"q[\s_-]*tof", text, re.I):
        return "QTOF"
    return None


def scalar_observed_energy(value):
    if value is None or isinstance(value, (str, bytes, bool)):
        return None
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (ValueError, TypeError):
        return None
    # Distinct stepped energies cannot be replaced by an invented mean.
    if not len(array) or not np.isfinite(array).all() or (array < 0).any():
        return None
    if not np.all(array == array[0]):
        return None
    return float(array[0])


def parse_observed_view(row):
    mode = row.get("ionization_mode", row.get("polarity"))
    if not isinstance(mode, str) or mode.lower().strip() not in ("positive", "pos", "+"):
        return None, "not_explicit_positive"
    if row.get("adduct") != "[M+H]+":
        return None, "not_exact_protonated_adduct"
    family = instrument_family(row.get("instrument_type", row.get("instrument")))
    if family is None:
        return None, "missing_or_unknown_instrument"
    energy = scalar_observed_energy(row.get("collision_energy_ev"))
    if energy is None:
        return None, "missing_or_non_scalar_observed_ev"
    try:
        precursor = float(row["precursor_mz"])
        mz = np.asarray(row.get("ms2_mzs", row.get("mzs", row.get("mz"))), np.float64)
        intensity = np.asarray(row.get("ms2_normalized_intensities",
                                       row.get("intensities", row.get("intensity"))), np.float64)
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError("invalid observed spectrum arrays") from error
    if (not math.isfinite(precursor) or precursor <= 0 or mz.ndim != 1
            or mz.shape != intensity.shape or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or (mz <= 0).any()
            or (intensity < 0).any()):
        raise ValueError("nonfinite/misaligned observed spectrum")
    if not len(mz) or not (intensity > 0).any():
        return None, "empty_observed_spectrum"
    result = {"mz": mz, "intensity": intensity, "adduct": "[M+H]+",
              "collision_energy_ev": energy, "precursor_mz": precursor, "instrument": family}
    return result, None


def select_view(rows):
    reasons, chosen = Counter(), None
    for index, row in enumerate(rows):
        parsed, reason = parse_observed_view(row)
        if reason is not None:
            reasons[reason] += 1
        elif chosen is None:
            chosen = (index, parsed)
        else:
            reasons["additional_supported_view_budget"] += 1
    return chosen, dict(reasons)


def candidate_record(row):
    key = row.get("key", row.get("candidate_id", row.get("id")))
    smiles = row.get("smiles", row.get("normalized_smiles"))
    if not isinstance(key, str) or not key or not isinstance(smiles, str) or not smiles:
        raise ValueError("candidate needs a nonempty verified key and SMILES")
    return {"key": key, "smiles": smiles}


class _PrivateImports(ast.NodeTransformer):
    """Relocate only our own absolute import namespace, not model operations."""
    def __init__(self, namespace):
        self.namespace = namespace

    def visit_ImportFrom(self, node):
        if node.module and (node.module == "src" or node.module.startswith("src.")):
            node.module = self.namespace + node.module[3:]
        return node


def _package(name, path):
    module = types.ModuleType(name)
    module.__package__, module.__path__ = name, [str(path)]
    sys.modules[name] = module
    if "." in name:
        parent, short = name.rsplit(".", 1)
        setattr(sys.modules[parent], short, module)
    return module


def _source_module(name, path, namespace):
    path = Path(path)
    module = types.ModuleType(name)
    module.__file__, module.__package__ = str(path), name.rsplit(".", 1)[0]
    sys.modules[name] = module
    tree = ast.fix_missing_locations(_PrivateImports(namespace).visit(ast.parse(path.read_text("utf-8"))))
    exec(compile(tree, str(path), "exec"), module.__dict__)
    parent, short = name.rsplit(".", 1)
    setattr(sys.modules[parent], short, module)
    return module


def _similarity_module(name, path):
    """Run the six exact audited bodies with NumPy, without unused I/O imports.

    Removing njit decorators changes acceleration only. No arithmetic body,
    match order, peak transform, tolerance or score definition is changed.
    """
    tree = ast.parse(Path(path).read_text("utf-8"))
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in SIMILARITY_FUNCTIONS]
    if {node.name for node in selected} != SIMILARITY_FUNCTIONS:
        raise ValueError("pinned spectral source function contract changed")
    for node in selected:
        node.decorator_list = []
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update(np=np, math=math, LN4=math.log(4.))
    sys.modules[name] = module
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                 str(path), "exec"), module.__dict__)
    parent, short = name.rsplit(".", 1)
    setattr(sys.modules[parent], short, module)
    return module


def checked_gate(root, own_source_root, report_path, expected_sha256):
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("explicit current GREEN gate report SHA256 required")
    if gate.sha256(report_path) != expected_sha256:
        raise ValueError("forward gate report SHA mismatch")
    report = json.loads(Path(report_path).read_text("utf-8"))
    if (report.get("schema") != gate.SCHEMA or report.get("status") != "GREEN"
            or report.get("green") is not True
            or Path(report.get("root", "")).resolve() != Path(root).resolve()
            or Path(report.get("own_source_root", "")).resolve() != Path(own_source_root).resolve()):
        raise ValueError("a matching complete GREEN forward receipt is required")
    # Reconstruct every assertion from fixed source/checkpoint pins. A boolean
    # in an old receipt cannot authorize changed current bytes.
    fresh = gate.verify_assets(root, source_root=report["source_root"],
                               own_source_root=own_source_root,
                               author_readme=report["author_readme"],
                               spectral_source=report["spectral_source"])
    if fresh != report:
        raise ValueError("forward receipt differs from current finite verification")
    return fresh


class ForwardScorer:
    def __init__(self, root, own_source_root, gate_report, expected_gate_sha256, *,
                 device="cuda:0", top_k=40, batch_size=16):
        if type(top_k) is not int or not 1 <= top_k <= 40:
            raise ValueError("strict forward budget is 1..40 ranked candidates")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("positive forward batch size required")
        self.assets = checked_gate(root, own_source_root, gate_report, expected_gate_sha256)
        self.gate_sha256 = expected_gate_sha256
        self.device, self.top_k, self.batch_size = str(device), top_k, batch_size
        self.wrapper = self.simulators = None
        self._namespace = "_clean_forward_" + json_hash({
            "root": str(Path(root).resolve()), "gate": expected_gate_sha256})[:16]
        self.adapter_sha256 = gate.sha256(__file__)

    def _load_runtime(self):
        if self.wrapper is not None:
            return
        root = Path(self.assets["own_source_root"]) / "src"
        _package(self._namespace, root)
        _package(self._namespace + ".models", root / "models")
        _package(self._namespace + ".retrieval", root / "retrieval")
        paths = self.assets["own_source_paths"]
        self.wrapper = _source_module(self._namespace + ".models.forward_sim_wrapper",
                                       paths["src/models/forward_sim_wrapper.py"], self._namespace)
        if tuple(self.wrapper.FEATURE_NAMES) != FEATURE_NAMES:
            raise ValueError("wrapper feature contract differs from strict adapter")
        _source_module(self._namespace + ".models.stage5_glacier_tensor",
                       paths["src/models/stage5_glacier_tensor.py"], self._namespace)
        _source_module(self._namespace + ".models.stage5_iceberg_tensor",
                       paths["src/models/stage5_iceberg_tensor.py"], self._namespace)
        _similarity_module(self._namespace + ".retrieval.spectral_library",
                           self.assets["spectral_source"])
        self.simulators = {}
        for channel, model in self.assets["models"].items():
            self.simulators[channel] = self.wrapper.VerifiedForwardSimulator(
                model["release"], model["checkpoints"], self.assets["source_root"],
                device=self.device, batch_size=self.batch_size, cache_dir=None,
                memory_cache_size=0, implementation="tensor")

    def score_groups(self, groups):
        started = time.monotonic()
        groups = list(groups)
        ids = [str(row["molecule_id"]) for row in groups]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate forward molecule_id")
        pools, observations, output, details = {}, {}, {}, []
        for molecule_id, group in zip(ids, groups):
            candidates = [candidate_record(c) for c in group["candidates"]]
            if len({c["key"] for c in candidates}) != len(candidates):
                raise ValueError("duplicate forward candidate identity")
            output[molecule_id] = {c["key"]: dict.fromkeys(FEATURE_NAMES, 0.) for c in candidates}
            chosen, reasons = select_view(group["spectra"])
            detail = {"molecule_id": molecule_id, "selected_view_index": None,
                      "candidate_count": len(candidates), "simulated_rank_limit": self.top_k,
                      "skipped_view_reasons": reasons, "supported_view_count": 0}
            if chosen is not None:
                index, parsed = chosen
                serial = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in parsed.items()}
                detail.update(selected_view_index=index, supported_view_count=1,
                              observed_sha256=json_hash(serial),
                              candidate_order_sha256=json_hash(candidates),
                              observed_instrument=str(group["spectra"][index].get("instrument_type",
                                                   group["spectra"][index].get("instrument", ""))),
                              model_instrument_family=parsed["instrument"])
                pools[molecule_id], observations[molecule_id] = candidates, [parsed]
            details.append(detail)
        if pools:
            self._load_runtime()
            observed = {q: [self.wrapper.ObservedSpectrum(**view) for view in views]
                        for q, views in observations.items()}
            measured = self.wrapper.score_candidates_many(
                pools, observed, self.simulators, top_k=self.top_k)
            if set(measured) != set(pools):
                raise RuntimeError("forward output query alignment mismatch")
            for query, scores in measured.items():
                if list(scores) != [c["key"] for c in pools[query]]:
                    raise RuntimeError("forward output candidate alignment mismatch")
                for row in scores.values():
                    if set(row) != set(FEATURE_NAMES) or not all(math.isfinite(float(v)) for v in row.values()):
                        raise RuntimeError("nonfinite/incomplete real forward features")
                output[query] = scores
        report = {"schema": "casmi26-clean-h1n1-forward-v1",
                  "asset_gate_sha256": self.gate_sha256, "adapter_sha256": self.adapter_sha256,
                  "feature_names": list(FEATURE_NAMES), "queries": details,
                  "elapsed_seconds": time.monotonic() - started,
                  "policy": {"positive_only": True, "only_adduct": "[M+H]+",
                             "max_supported_views_per_molecule": 1,
                             "view_selection": "earliest supported observed view in supplied order",
                             "candidate_limit": self.top_k, "ranked_pool_supplied_by_caller": True,
                             "collision_energy": "exact observed scalar eV; never mean/impute distinct energies",
                             "instrument": "observed Orbitrap/QTOF family; explicit timsTOF maps to QTOF",
                             "timsTOF_family_reference": TIMSTOF_REFERENCE,
                             "old_prediction_cache_opened": False, "disk_cache": None,
                             "in_memory_prediction_cache_size": 0,
                             "similarity_execution": "exact pinned six source function bodies; njit decorators omitted",
                             "supported_backend_failures": "propagate; never synthetic unavailable/zero"},
                  "model_provenance": {k: v.provenance for k, v in (self.simulators or {}).items()}}
        return output, report

    def score(self, spectra, candidates, *, molecule_id="query"):
        rows, report = self.score_groups([{"molecule_id": molecule_id,
                                          "spectra": spectra, "candidates": candidates}])
        return rows[str(molecule_id)], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--own-source-root", required=True)
    parser.add_argument("--gate-report", required=True)
    parser.add_argument("--gate-sha256", required=True)
    parser.add_argument("--input", required=True, help="JSON list of observed query groups; no labels")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    scorer = ForwardScorer(args.root, args.own_source_root, args.gate_report, args.gate_sha256,
                           device=args.device, top_k=args.top_k, batch_size=args.batch_size)
    values, report = scorer.score_groups(json.loads(Path(args.input).read_text("utf-8")))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"scores": values, "report": report}, ensure_ascii=False,
                                 allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "sha256": gate.sha256(target),
                      "queries": len(values), "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
