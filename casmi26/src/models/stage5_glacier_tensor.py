"""Inference-only GLACIER loader using the pinned authors' actual method bodies.

The adapter removes unused training imports and Lightning checkpoint plumbing.
Graphormer, fragmentation, LinSAT and intensity operations remain the authors'
code. The one executed DGL operation (random-walk positional encoding) is
expressed with dense torch tensors and checked against native DGL separately.
The original MIT source tree and strict state_dict are required at runtime.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import copy
import hashlib
import importlib
import math
from pathlib import Path
import sys
import types
from typing import Any, Dict, List, Set

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdPartialCharges

ADAPTER_VERSION = "casmi26-glacier-author-methods-torch-v1"


def weighted_random_walk_pe(mol, k):
    """Same row-normalized bond-order transition matrix as author DGL code."""
    adjacency = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True)
    row, col = np.nonzero(adjacency)
    rows, cols = torch.tensor(row), torch.tensor(col)
    value = torch.tensor(adjacency[row, col], dtype=torch.float32)
    degree = torch.zeros(len(adjacency), dtype=torch.float32)
    degree.scatter_add_(0, rows, value)
    value = value / (degree[rows] + 1e-30)
    transition = torch.zeros((len(adjacency), len(adjacency)), dtype=torch.float32)
    transition[rows, cols] = value
    power = transition
    diagonal = [torch.diagonal(power)]
    for _ in range(k - 1):
        power = power @ transition
        diagonal.append(torch.diagonal(power))
    return torch.stack(diagonal, dim=-1)


class InferenceModule(nn.Module):
    """Only the Lightning methods exercised by the authors' inference path."""
    def save_hyperparameters(self):
        self.hparams = {}

    def freeze(self):
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def on_load_checkpoint(self, checkpoint):
        pass


class _RewriteImports(ast.NodeTransformer):
    def __init__(self, namespace):
        self.namespace = namespace

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "ms_pred" or alias.name.startswith("ms_pred."):
                alias.name = self.namespace + alias.name[len("ms_pred"):]
        return node

    def visit_ImportFrom(self, node):
        if node.module and (node.module == "ms_pred" or node.module.startswith("ms_pred.")):
            node.module = self.namespace + node.module[len("ms_pred"):]
        return node


def _package(name, folder):
    module = types.ModuleType(name)
    module.__path__ = [str(folder)]
    module.__package__ = name
    sys.modules[name] = module
    if "." in name:
        parent, short = name.rsplit(".", 1)
        setattr(sys.modules[parent], short, module)
    return module


def _load(name, path, namespace, *, names=None, globals_=None):
    tree = ast.parse(path.read_text(), filename=str(path))
    if names is not None:
        tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in names]
        found = {node.name for node in tree.body}
        if found != set(names):
            raise ValueError("Pinned author symbol list differs from adapter contract")
    tree = ast.fix_missing_locations(_RewriteImports(namespace).visit(tree))
    module = types.ModuleType(name)
    module.__file__, module.__package__ = str(path), name.rpartition(".")[0]
    if globals_:
        module.__dict__.update(globals_)
    sys.modules[name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    if "." in name:
        parent, short = name.rsplit(".", 1)
        setattr(sys.modules[parent], short, module)
    return module


def build_author_glacier_class(source_root, *, native_dgl_reference=False):
    """Build a namespace-isolated exact-author inference class.

    ``native_dgl_reference`` is for a CPU parity harness only. It executes the
    original TreeProcessor.get_pe_for_tensor and author random_walk_pe using
    real native DGL graph objects; scatter(sum) is the same torch scatter_add
    operation used by torch-scatter's pure Python sum implementation.
    """
    from src.models.forward_sim_wrapper import SOURCE_TREE_SHA256, source_tree_sha256
    root = Path(source_root)
    if source_tree_sha256(root) != SOURCE_TREE_SHA256:
        raise ValueError("Pinned author source tree failed integrity verification")
    suffix = "reference" if native_dgl_reference else "tensor"
    namespace = "_casmi26_glacier_author_" + suffix
    cached = sys.modules.get(namespace + ".glacier.joint_model")
    if cached is not None:
        return cached.JointModel
    src = root / "src/ms_pred"
    package = _package(namespace, src)
    common = _package(namespace + ".common", src / "common")
    chem = _load(namespace + ".common.chem_utils", src / "common/chem_utils.py", namespace)
    common.__dict__.update({k: v for k, v in vars(chem).items() if not k.startswith("_")})
    conditions = _load(namespace + ".common.adduct_validation", src / "common/adduct_validation.py", namespace)
    utils = _package(namespace + ".nn_utils", src / "nn_utils")
    utility_globals = {"torch": torch, "nn": nn, "init": nn.init, "copy": copy, "np": np,
                       "math": math, "F": F}
    selected = _load(namespace + ".nn_utils.selected", src / "nn_utils/nn_utils.py", namespace,
                     names={"get_clones", "SlotDecoder", "pad_packed_tensor", "pack_padded_tensor"},
                     globals_=utility_globals)
    utils.__dict__.update({k: v for k, v in vars(selected).items() if not k.startswith("_")})
    embedding = _load(namespace + ".nn_utils.form_embedder", src / "nn_utils/form_embedder.py", namespace)
    utils.__dict__.update({k: v for k, v in vars(embedding).items() if not k.startswith("_")})
    _package(namespace + ".magma", src / "magma")
    fragmentation = _load(namespace + ".magma.fragmentation", src / "magma/fragmentation.py", namespace)
    _package(namespace + ".graphormer", src / "graphormer")
    graphormer = importlib.import_module(namespace + ".graphormer.graphormer_graph_encoder")
    _package(namespace + ".glacier", src / "glacier")
    dataset_globals = {"Any": Any, "Dict": Dict, "List": List, "Set": Set,
                       "np": np, "torch": torch, "Chem": Chem, "rdPartialCharges": rdPartialCharges,
                       "F": F, "common": common, "nn_utils": utils, "fragmentation": fragmentation}
    if native_dgl_reference:
        import dgl
        def scatter_sum(src, index, dim_size, reduce):
            if reduce != "sum":
                raise ValueError("Reference adapter only needs torch-scatter sum")
            out = src.new_zeros(dim_size)
            return out.scatter_add_(0, index, src)
        reference = _load(namespace + ".nn_utils.reference_rwpe", src / "nn_utils/nn_utils.py", namespace,
                          names={"random_walk_pe"}, globals_={**utility_globals, "dgl": dgl,
                          "torch_scatter": types.SimpleNamespace(scatter=scatter_sum),
                          "_TORCH_SP_SUPPORT": True})
        utils.random_walk_pe = reference.random_walk_pe
        dataset_globals["dgl"] = dgl
    dataset = _load(namespace + ".glacier.dataset", src / "glacier/dataset.py", namespace,
                    names={"TreeProcessor"}, globals_=dataset_globals)
    if not native_dgl_reference:
        def get_pe_for_tensor(self, mol, node_features):
            return weighted_random_walk_pe(mol, self.pe_embed_k)
        dataset.TreeProcessor.get_pe_for_tensor = get_pe_for_tensor
    from LinSATNet import linsat_layer, init_constraints
    joint_globals = {"Dict": Dict, "Any": Any, "torch": torch, "nn": nn, "F": F,
                     "pl": types.SimpleNamespace(LightningModule=InferenceModule), "np": np,
                     "math": math, "copy": copy, "common": common, "nn_utils": utils,
                     "fragmentation": fragmentation, "GraphormerGraphEncoder": graphormer.GraphormerGraphEncoder,
                     "TrainingConditionsMixin": conditions.TrainingConditionsMixin,
                     "TreeProcessor": dataset.TreeProcessor, "Chem": Chem,
                     "linsat_layer": linsat_layer, "init_constraints": init_constraints}
    model_module = _load(namespace + ".glacier.joint_model", src / "glacier/joint_model.py", namespace,
                         names={"JointModel"}, globals_=joint_globals)
    return model_module.JointModel


class GlacierTensorBackend:
    """Actual released GLACIER parameters, preserving the complete state dict."""
    def __init__(self, model_name, checkpoints, source_root, device, *, native_dgl_reference=False):
        from src.models.forward_sim_wrapper import verify_checkpoints
        if model_name != "glacier_msg":
            raise ValueError("This tensor adapter only loads the reviewed GLACIER release")
        verify_checkpoints(model_name, checkpoints)
        cls = build_author_glacier_class(source_root, native_dgl_reference=native_dgl_reference)
        state = torch.load(checkpoints["joint"], map_location="cpu", weights_only=True)
        self.model = cls(**state["hyper_parameters"])
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model.on_load_checkpoint(state)
        self.model.freeze()
        # Graphormer chemistry is independent of adduct/energy and model scores.
        # Reuse it across the same structure's measured collision energies/views.
        # Bound memory: never keep an entire candidate library's dense features.
        self._graphormer_cache = OrderedDict()
        original_featurize = self.model.tree_processor.create_graphormer_input
        def cached_graphormer_input(mol, spatial_pos_max=1024, multi_hop_max_dist=5):
            key = (mol.ToBinary(), spatial_pos_max, multi_hop_max_dist)
            value = self._graphormer_cache.get(key)
            if value is None:
                value = original_featurize(mol, spatial_pos_max, multi_hop_max_dist)
                self._graphormer_cache[key] = value
                if len(self._graphormer_cache) > 128:
                    self._graphormer_cache.popitem(last=False)
            else:
                self._graphormer_cache.move_to_end(key)
            return value
        self.model.tree_processor.create_graphormer_input = cached_graphormer_input
        self.device = str(device)
        self.model.to(device)
        self.runtime = {"python": sys.version.split()[0], "torch": torch.__version__,
                        "device": self.device, "adapter": ADAPTER_VERSION,
                        "native_dgl_reference": native_dgl_reference,
                        "state_dict_strict": True, "precision": "float32"}
        if self.device.startswith("cuda"):
            self.runtime.update(cuda=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device))

    def predict_batch(self, requests):
        with torch.inference_mode():
            out = self.model.predict_mol(
                smi=[r.smiles for r in requests], collision_eng=[r.collision_energy_ev for r in requests],
                adduct=[r.adduct for r in requests], instrument=[r.instrument for r in requests], device=self.device)
        return [s.detach().float().cpu().numpy() for s in out["spec"]]
