"""Mask-safe hierarchical spectra and graph/fingerprint retrieval towers.

Masks are True for valid entries. Padding is removed before feature computation
and excluded as attention keys and pooling inputs. No SMILES token is a learned
input. Continuous m/z Fourier features are inspired by DreaMS, and the losses
combine JESTR-style mass matched contrastive learning and MIST fingerprints;
this is an independent implementation, not a reproduction of published weights.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

GRAPH_FEATURE_SCHEMA_VERSION = 'casmi26-graph-32-v2-atomic-number'
_molecular_graph_disk_cache = None


class ContinuousFourierEmbedding(nn.Module):
    def __init__(self, n_frequencies: int = 32, max_mass: float = 1500.):
        super().__init__()
        self.register_buffer('frequencies', torch.logspace(-3, 1, n_frequencies))
        self.max_mass = float(max_mass)
        self.output_dim = 2 * n_frequencies + 1

    def forward(self, values: Tensor) -> Tensor:
        phase = values.unsqueeze(-1) * self.frequencies * (2 * math.pi)
        return torch.cat((values.unsqueeze(-1) / self.max_mass,
                          phase.sin(), phase.cos()), dim=-1)


def _transformer(d_model: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    block = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                      activation='gelu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(d_model),
                                 enable_nested_tensor=False)


class HierarchicalSpectrumEncoder(nn.Module):
    """Encode 1..16 spectra per molecule without positional spectrum ordering.

    Inputs: mz/intensity/peak_mask [B,S,P], precursor_mz [B,S], metadata
    [B,S,metadata_dim], spectrum_mask [B,S]. Metadata encodes adduct, polarity,
    collision energy and source/instrument through the training feature schema.
    A condition/CLS token keeps empty peak lists numerically defined; a molecule
    must contain at least one real spectrum. Fingerprint outputs are raw logits.
    """
    def __init__(self, d_model: int = 512, num_layers: int = 6,
                 aggregation_layers: int = 2, embedding_dim: int = 256,
                 fingerprint_dim: int = 4263, metadata_dim: int = 8,
                 heads: int = 8, dropout: float = .1, n_frequencies: int = 32):
        super().__init__()
        self.metadata_dim = metadata_dim
        self.embedding_dim = embedding_dim
        self.fingerprint_dim = fingerprint_dim
        self.fourier = ContinuousFourierEmbedding(n_frequencies)
        self.peak_projection = nn.Sequential(
            nn.Linear(2 * self.fourier.output_dim + 3, d_model), nn.GELU(),
            nn.LayerNorm(d_model))
        self.condition_projection = nn.Sequential(nn.Linear(metadata_dim + 1, d_model),
                                                 nn.GELU(), nn.LayerNorm(d_model))
        self.peak_cls = nn.Parameter(torch.randn(1, 1, d_model) * .02)
        self.molecule_cls = nn.Parameter(torch.randn(1, 1, d_model) * .02)
        self.single_spectrum = _transformer(d_model, heads, num_layers, dropout)
        self.set_aggregation = _transformer(d_model, heads, aggregation_layers, dropout)
        self.retrieval_head = nn.Linear(d_model, embedding_dim)
        self.fingerprint_head = nn.Linear(d_model, fingerprint_dim)

    def forward(self, mz: Tensor, intensity: Tensor, peak_mask: Tensor,
                precursor_mz: Tensor, metadata: Tensor,
                spectrum_mask: Tensor) -> dict[str, Tensor]:
        if mz.ndim != 3 or intensity.shape != mz.shape or peak_mask.shape != mz.shape:
            raise ValueError('mz, intensity, peak_mask must share [B,S,P]')
        b, s, p = mz.shape
        if (precursor_mz.shape != (b, s) or spectrum_mask.shape != (b, s)
                or metadata.shape != (b, s, self.metadata_dim)):
            raise ValueError('invalid precursor, spectrum mask or metadata dimensions')
        valid_spectra = spectrum_mask.bool()
        if not valid_spectra.any(dim=1).all():
            raise ValueError('each molecule requires at least one valid spectrum')
        valid_peaks = peak_mask.bool() & valid_spectra.unsqueeze(-1)
        clean_mz = torch.where(valid_peaks, mz, 0.)
        clean_intensity = torch.where(valid_peaks, intensity, 0.).clamp_min(0.)
        clean_precursor = torch.where(valid_spectra, precursor_mz, 0.)
        clean_metadata = torch.where(valid_spectra.unsqueeze(-1), metadata, 0.)
        if not (torch.isfinite(clean_mz).all() and torch.isfinite(clean_intensity).all()
                and torch.isfinite(clean_precursor).all() and torch.isfinite(clean_metadata).all()):
            raise ValueError('non-finite observed spectrum features')
        normalized = clean_intensity / clean_intensity.sum(-1, keepdim=True).clamp_min(1e-12)
        intens_features = torch.stack((torch.log1p(1000 * normalized), normalized.sqrt(),
                                      -normalized * normalized.clamp_min(1e-12).log()), -1)
        neutral_loss = torch.where(valid_peaks,
                                   clean_precursor.unsqueeze(-1) - clean_mz, 0.)
        features = torch.cat((self.fourier(clean_mz), self.fourier(neutral_loss),
                              intens_features), -1)
        peaks = self.peak_projection(features)
        peaks = torch.where(valid_peaks.unsqueeze(-1), peaks, 0.)
        conditions = self.condition_projection(torch.cat(
            (clean_metadata, clean_precursor.unsqueeze(-1) / 1500.), -1))
        cls = self.peak_cls.expand(b * s, -1, -1) + conditions.reshape(b * s, 1, -1)
        sequence = torch.cat((cls, peaks.reshape(b * s, p, -1)), 1)
        mask = torch.cat((torch.zeros((b * s, 1), dtype=torch.bool, device=mz.device),
                          ~valid_peaks.reshape(b * s, p)), 1)
        encoded = self.single_spectrum(sequence, src_key_padding_mask=mask)[:, 0]
        encoded = encoded.reshape(b, s, -1)
        encoded = torch.where(valid_spectra.unsqueeze(-1), encoded, 0.)
        sequence = torch.cat((self.molecule_cls.expand(b, -1, -1), encoded), 1)
        mask = torch.cat((torch.zeros((b, 1), dtype=torch.bool, device=mz.device),
                          ~valid_spectra), 1)
        pooled = self.set_aggregation(sequence, src_key_padding_mask=mask)[:, 0]
        return {'embedding': F.normalize(self.retrieval_head(pooled), dim=-1),
                'fingerprint_logits': self.fingerprint_head(pooled)}


class GINELayer(nn.Module):
    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(()))
        self.edge = nn.Linear(edge_dim, hidden)
        self.update = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                    nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden))

    def forward(self, nodes: Tensor, edge_index: Tensor, edge_features: Tensor) -> Tensor:
        aggregate = torch.zeros_like(nodes)
        if edge_index.numel():
            src, dst = edge_index
            messages = F.relu(nodes[src] + self.edge(edge_features))
            aggregate.index_add_(0, dst, messages)
        return nodes + self.update((1 + self.epsilon) * nodes + aggregate)


class MolecularGraphEncoder(nn.Module):
    """2D GINE graph + Morgan(radius 0..2)/MACCS fingerprint tower."""
    def __init__(self, node_dim: int = 32, edge_dim: int = 8,
                 fingerprint_dim: int = 4263, hidden: int = 256,
                 embedding_dim: int = 256, layers: int = 5):
        super().__init__()
        self.node_projection = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(GINELayer(hidden, edge_dim) for _ in range(layers))
        self.fingerprint_projection = nn.Sequential(nn.Linear(fingerprint_dim, hidden),
                                                   nn.GELU(), nn.LayerNorm(hidden))
        self.output = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                    nn.Linear(hidden, embedding_dim))

    def forward(self, node_features: Tensor, edge_index: Tensor,
                edge_features: Tensor, batch: Tensor, fingerprints: Tensor) -> Tensor:
        if node_features.ndim != 2 or batch.shape != (len(node_features),):
            raise ValueError('node_features [N,F] and batch [N] required')
        if edge_index.shape != (2, len(edge_features)):
            raise ValueError('edge_index [2,E] and edge_features [E,F] required')
        graphs = fingerprints.shape[0]
        if not len(batch) or batch.min() < 0 or batch.max() >= graphs:
            raise ValueError('invalid graph assignments')
        nodes = self.node_projection(node_features)
        for layer in self.layers:
            nodes = layer(nodes, edge_index, edge_features)
        pooled = nodes.new_zeros((graphs, nodes.shape[-1]))
        pooled.index_add_(0, batch, nodes)
        counts = torch.bincount(batch, minlength=graphs).to(nodes.dtype).unsqueeze(-1)
        if (counts == 0).any():
            raise ValueError('empty molecular graph')
        pooled = pooled / counts
        return F.normalize(self.output(torch.cat(
            (pooled, self.fingerprint_projection(fingerprints)), -1)), dim=-1)


@lru_cache(maxsize=32768)
def _immutable_molecular_features(text, require_single_component, allow_unknown_elements, schema):
    """Cache only immutable bytes of mechanical chemistry, never model outputs."""
    import numpy as np
    from rdkit import Chem, DataStructs
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if schema != GRAPH_FEATURE_SCHEMA_VERSION:
        raise ValueError('Unsupported graph feature schema')
    symbols = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I')
    hybrids = (Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
               Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
               Chem.HybridizationType.SP3D2)
    with Chem.rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(text)
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError('invalid graph SMILES')
    Chem.RemoveStereochemistry(molecule)
    molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
    if Chem.GetFormalCharge(molecule) != 0:
        raise ValueError('graph tower requires a net-neutral molecular graph')
    if require_single_component and len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError('graph tower caller requires a single-component molecule')
    nodes, edges, edge_features = [], [], []
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if atom.GetAtomicNum() < 1 or (symbol not in symbols and not allow_unknown_elements):
            raise ValueError('unsupported graph element')
        feat = [float(symbol == x) for x in symbols]
        feat += [float(min(atom.GetDegree(), 5) == x) for x in range(6)]
        charge = atom.GetFormalCharge()
        feat += [float(charge < 0), float(charge == 0), float(charge > 0),
                 max(-4, min(4, charge)) / 4., atom.GetAtomicNum() / 118.]
        feat += [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        feat += [float(atom.GetHybridization() == x) for x in hybrids]
        feat += [float(min(atom.GetTotalNumHs(), 3) == x) for x in range(4)]
        nodes.append(feat)
    for bond in molecule.GetBonds():
        feat = [float(bond.GetBondTypeAsDouble() == x) for x in (1., 2., 3., 1.5)]
        feat += [float(bond.GetIsConjugated()), float(bond.IsInRing()), 0., 0.]
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((a, b), (b, a)))
        edge_features.extend((feat, feat))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    morgan = np.zeros(4096, dtype=np.uint8)
    maccs = np.zeros(167, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
    packed = np.packbits(np.concatenate((morgan, maccs)), bitorder='little').tobytes()
    return (len(nodes), np.asarray(nodes, dtype='<f4').tobytes(), len(edges),
            np.asarray(edges, dtype='<i8').reshape(-1, 2).tobytes(),
            np.asarray(edge_features, dtype='<f4').reshape(-1, 8).tobytes(), packed)


def configure_molecular_graph_cache(maxsize=32768, *, preserve_existing=False):
    """Bound CPU structural bytes; larger remote caches never change features.

    The default is suitable for offline inference; a large training machine can
    explicitly increase this. By default reconfiguration discards prior data;
    preserve_existing=True retains it only when the capacity is unchanged.
    """
    global _immutable_molecular_features
    if type(maxsize) is not int or not 0 <= maxsize <= 1_000_000:
        raise ValueError('Graph cache size must be an integer in0..1000000')
    if type(preserve_existing) is not bool:
        raise ValueError('preserve_existing must be a boolean')
    if preserve_existing and _immutable_molecular_features.cache_info().maxsize == maxsize:
        return
    original = _immutable_molecular_features.__wrapped__
    _immutable_molecular_features.cache_clear()
    _immutable_molecular_features = lru_cache(maxsize=maxsize)(original)


def molecular_graph_cache_info():
    return _immutable_molecular_features.cache_info()


def clear_molecular_graph_cache():
    _immutable_molecular_features.cache_clear()


def configure_molecular_graph_disk_cache(directory=None, *, read_only=True):
    """Opt in to hash-verified mechanical bytes, leaving default features intact.

    Read-only trainers may share a prebuild writer safely under SQLite WAL.
    Missing records use the existing exact-input helper and in-process LRU.
    """
    global _molecular_graph_disk_cache
    if directory is None:
        if _molecular_graph_disk_cache is not None:
            _molecular_graph_disk_cache.close()
        _molecular_graph_disk_cache = None
        return
    from pathlib import Path
    from src.data.stage3_graph_cache import GraphByteCache
    directory = Path(directory).resolve()
    previous = _molecular_graph_disk_cache
    if previous is not None and previous.directory == directory and previous.read_only == read_only:
        return
    current = GraphByteCache(directory, read_only=read_only)
    if previous is not None:
        previous.close()
    _molecular_graph_disk_cache = current


def molecular_graph_disk_cache_info():
    if _molecular_graph_disk_cache is None:
        return {"enabled": False}
    return {"enabled": True, **_molecular_graph_disk_cache.stats(),
            "source_bindings": dict(_molecular_graph_disk_cache.bindings)}


def molecular_graph_batch(smiles: Sequence[str], device=None, *, require_single_component=False,
                          allow_unknown_elements=True) -> dict[str, Tensor]:
    """Literal v14 2D graph and Morgan/MACCS, with isolated caller-owned tensors.

    All components of a net-neutral original molecule are preserved. Unknown
    elements have a zero CHNOPS/halogen one-hot plus explicit atomic number.
    External parent catalogs may require a single component/known elements.
    Cache keys bind exact input strings, both policy flags and feature schema.
    The cache holds immutable CPU bytes and bit-packed fingerprints only; every
    call allocates fresh tensors, so mutation cannot poison a later batch and no
    learned representations can leak across folds through this cache.
    """
    import numpy as np
    from ..chemistry.official_identity import assert_rdkit_version
    assert_rdkit_version()  # Also enforce the pinned version on cache hits.
    if (isinstance(smiles, (str, bytes)) or not isinstance(smiles, Sequence) or not len(smiles)
            or any(not isinstance(text, str) for text in smiles)):
        raise ValueError('At least one valid graph SMILES string sequence required')
    if type(require_single_component) is not bool or type(allow_unknown_elements) is not bool:
        raise ValueError('Graph policy flags must be booleans')
    nodes, edges, bonds, assignments, fingerprints, offset = [], [], [], [], [], 0
    for graph_index, text in enumerate(smiles):
        features = None
        if _molecular_graph_disk_cache is not None:
            features = _molecular_graph_disk_cache.get(
                text, require_single_component, allow_unknown_elements, GRAPH_FEATURE_SCHEMA_VERSION)
        if features is None:
            features = _immutable_molecular_features(
                text, require_single_component, allow_unknown_elements, GRAPH_FEATURE_SCHEMA_VERSION)
            if _molecular_graph_disk_cache is not None and not _molecular_graph_disk_cache.read_only:
                _molecular_graph_disk_cache.put(
                    text, require_single_component, allow_unknown_elements, GRAPH_FEATURE_SCHEMA_VERSION, features)
        n, node_bytes, e, edge_bytes, bond_bytes, packed = features
        nodes.append(np.frombuffer(node_bytes, dtype='<f4').reshape(n, 32))
        edges.append(np.frombuffer(edge_bytes, dtype='<i8').reshape(e, 2) + offset)
        bonds.append(np.frombuffer(bond_bytes, dtype='<f4').reshape(e, 8))
        assignments.append(np.full(n, graph_index, dtype=np.int64))
        fingerprints.append(np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder='little', count=4263))
        offset += n
    return {'node_features': torch.tensor(np.concatenate(nodes), dtype=torch.float32, device=device),
            'edge_index': torch.tensor(np.concatenate(edges).T.copy(), dtype=torch.long, device=device),
            'edge_features': torch.tensor(np.concatenate(bonds), dtype=torch.float32, device=device),
            'batch': torch.tensor(np.concatenate(assignments), dtype=torch.long, device=device),
            'fingerprints': torch.tensor(np.stack(fingerprints), dtype=torch.float32, device=device)}


def focal_fingerprint_loss(logits: Tensor, targets: Tensor, gamma: float = 2.,
                           alpha: float = .25) -> Tensor:
    if targets.shape != logits.shape:
        raise ValueError('fingerprint shapes differ')
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    prob = torch.sigmoid(logits)
    pt = torch.where(targets > .5, prob, 1 - prob)
    balance = torch.where(targets > .5, alpha, 1 - alpha)
    return (balance * (1 - pt).pow(gamma) * bce).mean()


def retrieval_multitask_loss(spectrum_embedding: Tensor, molecule_embedding: Tensor,
                            fingerprint_logits: Tensor, fingerprint_targets: Tensor,
                            hard_negative_embeddings: Tensor | None = None,
                            hard_negative_mask: Tensor | None = None,
                            identity_labels: Tensor | None = None,
                            temperature: float = .07, lambda_hard: float = 1.,
                            lambda_fp: float = 1.) -> dict[str, Tensor]:
    """Symmetric InfoNCE, explicit mass/formula negatives and focal fingerprints.

    identity_labels prevents same-identity off-diagonal examples becoming false
    negatives. Hard negatives must come from the fold-allowed candidate index;
    this function cannot infer chemical eligibility from embeddings alone.
    """
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    logits = spectrum_embedding @ molecule_embedding.T / temperature
    b = logits.shape[0]
    if logits.shape != (b, b):
        raise ValueError('paired embeddings required')
    if identity_labels is not None:
        duplicate = identity_labels[:, None] == identity_labels[None, :]
        duplicate.fill_diagonal_(False)
        logits = logits.masked_fill(duplicate, -torch.inf)
    targets = torch.arange(b, device=logits.device)
    info_nce = .5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
    hard_loss = logits.new_zeros(())
    if hard_negative_embeddings is not None:
        negatives = torch.einsum('bd,bkd->bk', spectrum_embedding, hard_negative_embeddings)
        positive = (spectrum_embedding * molecule_embedding).sum(-1, keepdim=True)
        if hard_negative_mask is not None:
            negatives = negatives.masked_fill(~hard_negative_mask.bool(), -torch.inf)
        hard_logits = torch.cat((positive, negatives), -1) / temperature
        hard_loss = F.cross_entropy(hard_logits, torch.zeros(b, dtype=torch.long, device=logits.device))
    fp_loss = focal_fingerprint_loss(fingerprint_logits, fingerprint_targets)
    return {'loss': info_nce + lambda_hard * hard_loss + lambda_fp * fp_loss,
            'info_nce': info_nce, 'hard_negative': hard_loss, 'fingerprint': fp_loss}


def domain_training_weights(sources: Sequence[str], instruments: Sequence[str],
                            timstof_weight: float = 5.) -> Tensor:
    """Fivefold weight only for Enveda timsTOF training observations."""
    if len(sources) != len(instruments) or timstof_weight <= 0:
        raise ValueError('aligned source and instrument vectors required')
    return torch.tensor([timstof_weight if 'enveda' in str(source).lower()
                         and 'timstof' in str(instrument).lower().replace(' ', '') else 1.
                         for source, instrument in zip(sources, instruments)], dtype=torch.float32)
