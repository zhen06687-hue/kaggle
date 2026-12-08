"""ICEBERG 2.1 inference with author methods and native torch graph operations.

The pinned MIT source is loaded into an isolated package. FragGNN/IntenGNN and
fragment selection/intensity methods keep their original bodies and checkpoint
keys. Only Lightning plumbing and DGL/scatter primitives are replaced. The
``native_dgl_reference`` path is exclusively for numerical parity verification.
"""
from __future__ import annotations

from contextlib import contextmanager
import ast
import copy
import functools
import hashlib
import math
from pathlib import Path, PosixPath
import sys
import tempfile
import types
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.models.stage5_glacier_tensor import InferenceModule, _load, _package, _RewriteImports

ADAPTER_VERSION = "casmi26-iceberg-author-methods-torch-v1"


def load_author_chemistry(name, path, namespace):
    """Omit pandas' unused table helper import and relocate tiny rule-cache path.

    ICEBERG inference never calls calc_structure_string_type (the sole pandas
    user). Every chemical inference function body and constant is retained.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Import) and any(alias.name == "pandas" for alias in node.names)
        or isinstance(node, ast.ImportFrom) and node.module == "platformdirs")]
    tree = ast.fix_missing_locations(_RewriteImports(namespace).visit(tree))
    module = types.ModuleType(name)
    module.__file__, module.__package__ = str(path), name.rpartition(".")[0]
    module.user_cache_dir = lambda value: str(Path(tempfile.gettempdir()) / "casmi26-author-chemistry-cache" / value)
    sys.modules[name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    parent, short = name.rsplit(".", 1)
    setattr(sys.modules[parent], short, module)
    return module


class TensorGraph:
    """Homogeneous directed tensor graph with the inference-only DGL protocol."""
    is_homogeneous = True
    idtype = torch.int64

    def __init__(self, data, num_nodes):
        self.src = torch.as_tensor(data[0], dtype=torch.long)
        self.dst = torch.as_tensor(data[1], dtype=torch.long, device=self.src.device)
        self.n = int(num_nodes)
        if self.src.shape != self.dst.shape or self.src.ndim != 1:
            raise ValueError("TensorGraph edge arrays must be aligned vectors")
        self.ndata, self.edata = {}, {}
        self._nn = torch.tensor([self.n], dtype=torch.long, device=self.src.device)
        self._ne = torch.tensor([len(self.src)], dtype=torch.long, device=self.src.device)

    @property
    def device(self):
        return self.src.device

    @property
    def batch_size(self):
        return len(self._nn)

    def num_nodes(self):
        return self.n

    def num_edges(self):
        return len(self.src)

    def edges(self, order=None):
        return self.src, self.dst

    def batch_num_nodes(self):
        return self._nn

    def batch_num_edges(self):
        return self._ne

    def set_batch_num_nodes(self, values):
        self._nn = torch.as_tensor(values, dtype=torch.long, device=self.device)
        if int(self._nn.sum()) != self.n:
            raise ValueError("Graph batch node counts differ from actual nodes")

    def set_batch_num_edges(self, values):
        self._ne = torch.as_tensor(values, dtype=torch.long, device=self.device)
        if int(self._ne.sum()) != len(self.src):
            raise ValueError("Graph batch edge counts differ from actual edges")

    def to(self, device):
        graph = TensorGraph((self.src.to(device), self.dst.to(device)), self.n)
        graph.ndata = {k: v.to(device) for k, v in self.ndata.items()}
        graph.edata = {k: v.to(device) for k, v in self.edata.items()}
        graph._nn, graph._ne = self._nn.to(device), self._ne.to(device)
        return graph

    @contextmanager
    def local_scope(self):
        nodes, edges = self.ndata.copy(), self.edata.copy()
        try:
            yield self
        finally:
            self.ndata, self.edata = nodes, edges

    def subgraph(self, nodes):
        return node_subgraph(self, nodes)

    def apply_edges(self, operation, eids=None):
        ids = torch.arange(len(self.src), device=self.device) if eids is None else eids
        edge_batch = types.SimpleNamespace(src={k: v[self.src[ids]] for k, v in self.ndata.items()},
            dst={k: v[self.dst[ids]] for k, v in self.ndata.items()},
            data={k: v[ids] for k, v in self.edata.items()})
        for key, values in operation(edge_batch).items():
            if eids is None:
                self.edata[key] = values
            else:
                if key not in self.edata:
                    self.edata[key] = values.new_zeros((len(self.src), *values.shape[1:]))
                self.edata[key][ids] = values

    def update_all(self, message, reduction):
        kind, *args = message
        if kind == "copy_u":
            values = self.ndata[args[0]][self.src]
        elif kind == "copy_e":
            values = self.edata[args[0]]
        elif kind == "u_mul_e":
            values, edge = self.ndata[args[0]][self.src], self.edata[args[1]]
            while edge.ndim < values.ndim:
                edge = edge.unsqueeze(-1)
            values = values * edge
        else:
            raise ValueError("Unsupported graph message primitive")
        if reduction[0] != "sum":
            raise ValueError("Only the executed author sum reducer is supported")
        out = values.new_zeros((self.n, *values.shape[1:]))
        out.index_add_(0, self.dst, values)
        self.ndata[reduction[-1]] = out


def batch_graphs(graphs):
    if not graphs:
        raise ValueError("Cannot batch an empty graph list")
    offsets, cursor = [], 0
    for graph in graphs:
        offsets.append(cursor)
        cursor += graph.n
    out = TensorGraph((torch.cat([g.src + offset for g, offset in zip(graphs, offsets)]),
        torch.cat([g.dst + offset for g, offset in zip(graphs, offsets)])), cursor)
    for attr in ("ndata", "edata"):
        keys = set(getattr(graphs[0], attr))
        if any(set(getattr(g, attr)) != keys for g in graphs):
            raise ValueError("Graph feature schemas differ within a batch")
        setattr(out, attr, {key: torch.cat([getattr(g, attr)[key] for g in graphs]) for key in keys})
    out._nn = torch.cat([g._nn for g in graphs])
    out._ne = torch.cat([g._ne for g in graphs])
    return out


def node_subgraph(graph, selected, store_ids=True):
    selected = torch.as_tensor(selected, device=graph.device)
    nodes = selected.nonzero(as_tuple=True)[0] if selected.dtype == torch.bool else selected.long()
    mapping = torch.full((graph.n,), -1, dtype=torch.long, device=graph.device)
    mapping[nodes] = torch.arange(len(nodes), device=graph.device)
    edge_ids = ((mapping[graph.src] >= 0) & (mapping[graph.dst] >= 0)).nonzero(as_tuple=True)[0]
    out = TensorGraph((mapping[graph.src[edge_ids]], mapping[graph.dst[edge_ids]]), len(nodes))
    out.ndata = {key: value[nodes] for key, value in graph.ndata.items()}
    out.edata = {key: value[edge_ids] for key, value in graph.edata.items()}
    if store_ids:
        # Like DGL, this is relative to the immediate parent graph.
        out.ndata["_ID"] = nodes
        out.edata["_ID"] = edge_ids
    return out


def reorder_graph(graph, algorithm, permute_config):
    if algorithm != "custom":
        raise ValueError("Only the author's custom node reorder is required")
    out = node_subgraph(graph, permute_config["nodes_perm"], store_ids=False)
    # DGL reorder_graph defaults to CSR source-major edge permutation.
    order = torch.argsort(out.src, stable=True)
    out.src, out.dst = out.src[order], out.dst[order]
    out.edata = {key: value[order] for key, value in out.edata.items()}
    return out


def sum_nodes(graph, key):
    values = graph.ndata[key]
    ids = torch.arange(graph.batch_size, device=graph.device).repeat_interleave(graph.batch_num_nodes())
    out = values.new_zeros((graph.batch_size, *values.shape[1:]))
    return out.index_add_(0, ids, values)


class AvgPooling(nn.Module):
    def forward(self, graph, values):
        with graph.local_scope():
            graph.ndata["_pool"] = values
            return sum_nodes(graph, "_pool") / graph.batch_num_nodes().to(values.dtype).unsqueeze(-1)


def _fn(name):
    return lambda *args, **kwargs: (name, *(args or tuple(kwargs.values())))


TENSOR_FUNCTIONS = types.SimpleNamespace(copy_u=_fn("copy_u"), copy_e=_fn("copy_e"),
    u_mul_e=_fn("u_mul_e"), sum=_fn("sum"))
TENSOR_DGL = types.SimpleNamespace(graph=TensorGraph, DGLGraph=TensorGraph, NID="_ID",
    EID="_ID", batch=batch_graphs, node_subgraph=node_subgraph, reorder_graph=reorder_graph,
    sum_nodes=sum_nodes)


def scatter(src, index, dim=-1, dim_size=None, reduce="sum", out=None):
    dim %= src.ndim
    if index.ndim == 1 and src.ndim > 1:
        shape = [1] * src.ndim
        shape[dim] = len(index)
        index = index.reshape(shape)
    index = index.expand_as(src).long()
    size = int(index.max()) + 1 if dim_size is None and index.numel() else (dim_size or 0)
    shape = list(src.shape)
    shape[dim] = size
    if reduce in ("sum", "add"):
        result = src.new_zeros(shape) if out is None else out
        return result.scatter_add_(dim, index, src)
    if reduce not in ("min", "max"):
        raise ValueError("Unsupported scatter reduction")
    floating = src.dtype.is_floating_point
    extreme = (float("inf") if floating else torch.iinfo(src.dtype).max) if reduce == "min" else (
        -float("inf") if floating else torch.iinfo(src.dtype).min)
    result = torch.full(shape, extreme, dtype=src.dtype, device=src.device)
    result.scatter_reduce_(dim, index, src, reduce="amin" if reduce == "min" else "amax", include_self=True)
    count = torch.zeros(shape, dtype=torch.long, device=src.device).scatter_add_(dim, index, torch.ones_like(index))
    return result.masked_fill(count == 0, 0)


def scatter_extreme(src, index, dim=-1, dim_size=None, *, reduce):
    values = scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
    dim %= src.ndim
    expanded = index.expand_as(src).long()
    source_positions_shape = [1] * src.ndim
    source_positions_shape[dim] = src.shape[dim]
    positions = torch.arange(src.shape[dim], device=src.device).reshape(source_positions_shape).expand_as(src)
    sentinel = src.shape[dim]
    positions = positions.masked_fill(src != values.gather(dim, expanded), sentinel)
    arg = torch.full(values.shape, sentinel, dtype=torch.long, device=src.device)
    arg.scatter_reduce_(dim, expanded, positions, reduce="amin", include_self=True)
    return values, arg


def scatter_softmax(src, index, dim=-1, dim_size=None):
    maximum = scatter(src, index, dim=dim, dim_size=dim_size, reduce="max")
    scaled = (src - maximum.gather(dim, index.long())).exp()
    totals = scatter(scaled, index, dim=dim, dim_size=dim_size)
    return scaled / totals.gather(dim, index.long())


SCATTER = types.SimpleNamespace(scatter=scatter, scatter_add=scatter,
    scatter_min=functools.partial(scatter_extreme, reduce="min"),
    scatter_max=functools.partial(scatter_extreme, reduce="max"), scatter_softmax=scatter_softmax)


class GatedGraphConv(nn.Module):
    """Author edge-specific Linear -> incoming sum -> GRU, same parameter keys."""
    def __init__(self, in_feats, out_feats, n_steps, n_etypes, bias=True):
        super().__init__()
        self._in_feats, self._out_feats = in_feats, out_feats
        self._n_steps, self._n_etypes = n_steps, n_etypes
        self.linears = nn.ModuleList(nn.Linear(out_feats, out_feats) for _ in range(n_etypes))
        self.gru = nn.GRUCell(out_feats, out_feats, bias=bias)

    def forward(self, graph, feat, etypes=None):
        feat = F.pad(feat, (0, self._out_feats - feat.shape[1]))
        for _ in range(self._n_steps):
            messages = feat.new_zeros((graph.num_edges(), self._out_feats))
            for i, linear in enumerate(self.linears):
                selected = torch.arange(graph.num_edges(), device=graph.device) if etypes is None else (
                    etypes == i).nonzero(as_tuple=True)[0]
                if len(selected):
                    messages[selected] = linear(feat[graph.src[selected]])
            incoming = feat.new_zeros((graph.num_nodes(), self._out_feats))
            incoming.index_add_(0, graph.dst, messages)
            feat = self.gru(incoming, feat)
        return feat


def build_author_iceberg_classes(source_root, *, native_dgl_reference=False):
    from src.models.forward_sim_wrapper import SOURCE_TREE_SHA256, source_tree_sha256
    root = Path(source_root)
    if source_tree_sha256(root) != SOURCE_TREE_SHA256:
        raise ValueError("Pinned author source tree failed integrity verification")
    suffix = "reference" if native_dgl_reference else "tensor"
    namespace = "_casmi26_iceberg_author_" + suffix
    cached = sys.modules.get(namespace + ".iceberg.joint_model")
    if cached is not None:
        return cached.JointModel, sys.modules[namespace + ".iceberg.gen_model"].FragGNN, sys.modules[namespace + ".iceberg.inten_model"].IntenGNN
    from rdkit import Chem
    src = root / "src/ms_pred"
    _package(namespace, src)
    common = _package(namespace + ".common", src / "common")
    chem = load_author_chemistry(namespace + ".common.chem_utils", src / "common/chem_utils.py", namespace)
    common.__dict__.update({k: v for k, v in vars(chem).items() if not k.startswith("_")})
    conditions = _load(namespace + ".common.adduct_validation", src / "common/adduct_validation.py", namespace)
    graph_api, fn, gate = TENSOR_DGL, TENSOR_FUNCTIONS, GatedGraphConv
    if native_dgl_reference:
        import dgl
        import dgl.container  # Register native FFI list/map objects for subgraphs.
        import dgl.function as fn
        if not hasattr(dgl, "reorder_graph"):
            from dgl.transforms.functional import reorder_graph as native_reorder_graph
            dgl.reorder_graph = native_reorder_graph
        graph_api = dgl
        native = _load(namespace + ".native_gated", src / "nn_utils/dgl_modules.py", namespace,
            names={"GatedGraphConv"}, globals_={"nn": nn, "torch": torch, "init": nn.init, "fn": fn})
        gate = native.GatedGraphConv
    utils = _package(namespace + ".nn_utils", src / "nn_utils")
    globals_ = {"torch": torch, "nn": nn, "copy": copy, "np": np, "math": math, "F": F,
        "dgl": graph_api, "DGLGraph": graph_api.DGLGraph, "fn": fn,
        "torch_scatter": SCATTER, "_TORCH_SP_SUPPORT": True,
        "dgl_mods": types.SimpleNamespace(GatedGraphConv=gate)}
    symbols = {"get_clones", "MoleculeGNN", "GGNN", "MLPBlocks", "SetTransformerEncoder",
        "pad_packed_tensor", "pack_padded_tensor", "random_walk_pe"}
    selected = _load(namespace + ".nn_utils.selected", src / "nn_utils/nn_utils.py", namespace,
        names=symbols, globals_=globals_)
    utils.__dict__.update({k: v for k, v in vars(selected).items() if not k.startswith("_")})
    embed = _load(namespace + ".nn_utils.form_embedder", src / "nn_utils/form_embedder.py", namespace)
    utils.__dict__.update({k: v for k, v in vars(embed).items() if not k.startswith("_")})
    transformer = _load(namespace + ".nn_utils.transformer_layer", src / "nn_utils/transformer_layer.py", namespace)
    utils.TransformerEncoderLayer = transformer.TransformerEncoderLayer
    # All graph manipulation/fragment selection bodies below are exact author AST.
    ops_symbols = {"connected_components", "batch_remove_single_atoms", "slice_batched_graph",
        "batched_mask_subgraph", "dec2bin", "bin2dec", "encode_bin_to_uint8", "decode_bin_from_uint8",
        "form_vec_to_mass", "frag_to_form_vec", "np_like_unique", "msg_passing_frag_graph_hash"}
    ops = _load(namespace + ".nn_utils.dgl_graph_ops", src / "nn_utils/dgl_graph_ops.py", namespace,
        names=ops_symbols, globals_={**globals_, "common": common, "Tuple": Tuple, "List": List})
    utils.__dict__.update({k: v for k, v in vars(ops).items() if not k.startswith("_")})
    _package(namespace + ".magma", src / "magma")
    fragmentation = _load(namespace + ".magma.fragmentation", src / "magma/fragmentation.py", namespace)
    _package(namespace + ".iceberg", src / "iceberg")
    dag = _load(namespace + ".iceberg.dag_data", src / "iceberg/dag_data.py", namespace,
        names={"TreeProcessor"}, globals_={"np": np, "torch": torch, "List": List,
            "common": common, "fragmentation": fragmentation, "nn_utils": utils, "dgl": graph_api})
    dag.IntenPredDataset = types.SimpleNamespace(get_collate_fn=lambda: None)
    model_globals = {"np": np, "torch": torch, "nn": nn, "copy": copy,
        "functools": functools, "Tuple": Tuple, "common": common, "fragmentation": fragmentation,
        "nn_utils": utils, "dag_data": dag, "dgl": graph_api,
        "dgl_nn": types.SimpleNamespace(AvgPooling=AvgPooling), "ts": SCATTER,
        "TrainingConditionsMixin": conditions.TrainingConditionsMixin,
        "pl": types.SimpleNamespace(LightningModule=InferenceModule)}
    gen = _load(namespace + ".iceberg.gen_model", src / "iceberg/gen_model.py", namespace,
        names={"FragGNN"}, globals_=model_globals)
    inten = _load(namespace + ".iceberg.inten_model", src / "iceberg/inten_model.py", namespace,
        names={"IntenGNN"}, globals_=model_globals)
    joint = _load(namespace + ".iceberg.joint_model", src / "iceberg/joint_model.py", namespace,
        names={"JointModel"}, globals_={**model_globals, "gen_model": gen, "inten_model": inten,
            "MAX_BROKEN_BONDS": fragmentation.FRAGMENT_ENGINE_PARAMS["max_broken_bonds"]})
    return joint.JointModel, gen.FragGNN, inten.IntenGNN


class IcebergTensorBackend:
    """Load exact author msg_all checkpoint tensors and execute real inference."""
    def __init__(self, model_name, checkpoints, source_root, device, *, native_dgl_reference=False,
                 max_nodes=100, threshold=0.):
        from src.models.forward_sim_wrapper import verify_checkpoints
        if model_name != "iceberg_msg_all":
            raise ValueError("Only the reviewed ICEBERG 2.1 msg_all release is supported")
        verified = verify_checkpoints(model_name, checkpoints)
        joint, gen, inten = build_author_iceberg_classes(source_root,
            native_dgl_reference=native_dgl_reference)
        models = []
        for role, cls in (("gen", gen), ("inten", inten)):
            # Python 3.13 moved the class implementation to pathlib._local;
            # the reviewed older pickle retains the public pathlib.PosixPath ID.
            with torch.serialization.safe_globals([PosixPath, (PosixPath, "pathlib.PosixPath")]):
                state = torch.load(checkpoints[role], map_location="cpu", weights_only=True)
            model = cls(**state["hyper_parameters"])
            model.load_state_dict(state["state_dict"], strict=True)
            model.on_load_checkpoint(state)
            model.freeze()
            models.append(model)
        self.model = joint(*models).to(device)
        self.model.freeze()
        self.device, self.max_nodes, self.threshold = str(device), int(max_nodes), float(threshold)
        if self.max_nodes != 100 or self.threshold != 0:
            raise ValueError("Stage5 fixes the reviewed author fragment inference budget")
        self.runtime = {"python": sys.version.split()[0], "torch": torch.__version__,
            "device": self.device, "adapter": ADAPTER_VERSION,
            "native_dgl_reference": native_dgl_reference, "state_dict_strict": True,
            "native_dgl_scatter_lightning_required": False,
            "precision": "float32", "max_nodes": self.max_nodes, "threshold": self.threshold,
            "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "checkpoint_sha256": {role: value["sha256"] for role, value in verified.items()},
            "generation_parameters": sum(p.numel() for p in models[0].parameters()),
            "intensity_parameters": sum(p.numel() for p in models[1].parameters())}
        if self.device.startswith("cuda"):
            self.runtime.update(cuda=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device))

    def predict_batch(self, requests):
        if not requests:
            return []
        with torch.inference_mode():
            out = self.model.predict_mol(smi=[r.smiles for r in requests],
                collision_eng=[r.collision_energy_ev for r in requests],
                precursor_mz=[r.precursor_mz for r in requests],
                adduct=[r.adduct for r in requests], instrument=[r.instrument for r in requests],
                threshold=self.threshold, device=self.device, max_nodes=self.max_nodes,
                binned_out=False)
        return [s.detach().float().cpu().numpy() for s in out["spec"]]
