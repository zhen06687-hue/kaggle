"""Verified, picklable CPU graph bytes for prepared inference candidates.

The producer calls the exact frozen mechanical graph helper (or its verified
byte cache). It verifies each candidate's literal official identity, while mass
remains the caller's original value/override. Assembly performs no chemistry and
creates fresh tensors identical to molecular_graph_batch for arbitrary covered
candidate order/subsets. No embeddings, weights, fold roles or CUDA objects are
stored here. Pickle is a trusted-process transport, not an untrusted file format.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

from src.chemistry import official_identity
from src.data import stage3_graph_cache as byte_cache
from src.models import jestr_mist_retriever as graph_model

PREPARED_GRAPH_FORMAT = "casmi26-prepared-candidate-graphs-v1"
_KEY = re.compile(r"[A-Z]{14}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _bindings():
    return {**byte_cache.source_bindings(), "prepared_graph_format": PREPARED_GRAPH_FORMAT,
            "official_metric_version": official_identity.OFFICIAL_METRIC_VERSION,
            "official_identity_source_sha256": hashlib.sha256(Path(official_identity.__file__).read_bytes()).hexdigest(),
            "prepared_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _candidate_parts(candidate):
    try:
        smiles, key, mass = candidate.smiles, candidate.key, candidate.exact_mass
    except AttributeError as error:
        raise TypeError("Expected candidates with smiles, key and exact_mass attributes") from error
    if not isinstance(smiles, str) or not smiles:
        raise ValueError("Prepared graphs require exact nonempty candidate SMILES")
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError("Prepared graphs require a fourteen-letter official candidate key")
    if isinstance(mass, (bool, np.bool_)) or not isinstance(mass, (int, float, np.integer, np.floating)):
        raise ValueError("Prepared graphs require a finite positive candidate mass")
    mass = float(mass)
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Prepared graphs require a finite positive candidate mass")
    return smiles, key, mass.hex()


def _input_digest(smiles, key, mass_hex, single, unknown, schema):
    return hashlib.sha256(_json({"smiles": smiles, "official_key": key, "mass_hex": mass_hex,
        "require_single_component": single, "allow_unknown_elements": unknown,
        "graph_feature_schema": schema}).encode()).hexdigest()


@dataclass(frozen=True)
class PreparedGraphRecord:
    smiles: str
    official_key: str
    mass_hex: str
    input_sha256: str
    payload: bytes
    payload_sha256: str


def _records_digest(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(record.input_sha256.encode("ascii"))
        digest.update(record.payload_sha256.encode("ascii"))
    return digest.hexdigest()


def _decode_checked(record):
    if not isinstance(record, PreparedGraphRecord):
        raise TypeError("Invalid prepared molecular graph record")
    if type(record.payload) is not bytes or hashlib.sha256(record.payload).hexdigest() != record.payload_sha256:
        raise ValueError("Prepared molecular graph payload hash mismatch")
    result = byte_cache._decode(record.payload)
    n, nodes, e, edges, bonds, packed = result
    node_array = np.frombuffer(nodes, dtype="<f4").reshape(n, 32)
    edge_array = np.frombuffer(edges, dtype="<i8").reshape(e, 2)
    bond_array = np.frombuffer(bonds, dtype="<f4").reshape(e, 8)
    if (not np.isfinite(node_array).all() or not np.isfinite(bond_array).all()
            or (e and (edge_array.min() < 0 or edge_array.max() >= n))):
        raise ValueError("Invalid/nonfinite prepared molecular graph features or edge indices")
    if np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[4263:].any():
        raise ValueError("Invalid prepared fingerprint padding bits")
    return result


def _validate_header(prepared):
    if not isinstance(prepared, VerifiedPreparedGraphs):
        raise TypeError("Expected VerifiedPreparedGraphs")
    if prepared.format != PREPARED_GRAPH_FORMAT or prepared.bindings_json != _json(_bindings()):
        raise ValueError("Prepared graph source/schema/RDKit binding mismatch")
    if type(prepared.require_single_component) is not bool or type(prepared.allow_unknown_elements) is not bool:
        raise ValueError("Prepared graph policy flags must be booleans")


@dataclass(frozen=True)
class VerifiedPreparedGraphs:
    """Immutable source-bound records, with a local immutable O(1) input index.

    The index is excluded from pickle; reconstruction verifies all records once
    and rebuilds it. Assembly then verifies only the requested immutable bytes.
    """
    bindings_json: str
    require_single_component: bool
    allow_unknown_elements: bool
    records: tuple[PreparedGraphRecord, ...]
    records_sha256: str
    format: str = PREPARED_GRAPH_FORMAT
    _lookup: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _validate_header(self)
        if type(self.records) is not tuple or any(not isinstance(row, PreparedGraphRecord) for row in self.records):
            raise ValueError("Prepared graph records must be an immutable tuple")
        if not isinstance(self.records_sha256, str) or not _SHA.fullmatch(self.records_sha256):
            raise ValueError("Invalid prepared graph record digest")
        if _records_digest(self.records) != self.records_sha256:
            raise ValueError("Prepared graph record digest mismatch")
        schema = graph_model.GRAPH_FEATURE_SCHEMA_VERSION
        previous = None
        lookup = {}
        for record in self.records:
            # Reuse public candidate validation without changing literal strings.
            from types import SimpleNamespace
            smiles, key, mass_hex = _candidate_parts(SimpleNamespace(
                smiles=record.smiles, key=record.official_key, exact_mass=float.fromhex(record.mass_hex)))
            if mass_hex != record.mass_hex:
                raise ValueError("Noncanonical prepared candidate mass encoding")
            expected = _input_digest(smiles, key, mass_hex, self.require_single_component,
                                     self.allow_unknown_elements, schema)
            if expected != record.input_sha256 or (previous is not None and expected <= previous):
                raise ValueError("Prepared candidate input key/order/dedup mismatch")
            _decode_checked(record)
            lookup[expected] = record
            previous = expected
        object.__setattr__(self, "_lookup", MappingProxyType(lookup))

    def __reduce__(self):
        return (_restore_prepared_graphs, (self.bindings_json, self.require_single_component,
                self.allow_unknown_elements, self.records, self.records_sha256, self.format))

    def report(self):
        _validate_header(self)
        return {"format": self.format, "source_bindings": json.loads(self.bindings_json),
                "candidate_inputs": len(self.records), "unique_exact_smiles": len({r.smiles for r in self.records}),
                "records_sha256": self.records_sha256, "payload_bytes": sum(len(r.payload) for r in self.records),
                "require_single_component": self.require_single_component,
                "allow_unknown_elements": self.allow_unknown_elements,
                "learned_features": False, "fold_roles_used": False}


def _restore_prepared_graphs(*arguments):
    return VerifiedPreparedGraphs(*arguments)


def _make(records, single, unknown, bindings_json=None):
    ordered = tuple(sorted(records, key=lambda record: record.input_sha256))
    return VerifiedPreparedGraphs(bindings_json or _json(_bindings()), single, unknown,
                                  ordered, _records_digest(ordered))


def prepare_molecular_graph_features(candidates, *, identity_cache=None,
        require_single_component=False, allow_unknown_elements=True):
    """Prepare a flat candidate sequence, deduplicating exact SMILES work only.

    Different original masses remain distinct input tokens. A supplied identity
    cache must be one of the existing verified literal-input adapters. Graph
    source/flags are identical to the frozen molecular_graph_batch defaults.
    """
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise TypeError("Expected a candidate sequence")
    if type(require_single_component) is not bool or type(allow_unknown_elements) is not bool:
        raise ValueError("Prepared graph policy flags must be booleans")
    from src.pipeline.stage3_evaluation import _official_key, _verified_identity_cache
    identity_cache = _verified_identity_cache(identity_cache)
    bindings_json = _json(_bindings())
    schema = graph_model.GRAPH_FEATURE_SCHEMA_VERSION
    records, by_smiles, official_keys = {}, {}, {}
    for candidate in candidates:
        smiles, key, mass_hex = _candidate_parts(candidate)
        if smiles not in official_keys:
            official_keys[smiles] = _official_key(smiles, identity_cache)
        if not official_keys[smiles] or official_keys[smiles] != key:
            raise ValueError("Candidate key does not match its literal official identity")
        token = _input_digest(smiles, key, mass_hex, require_single_component, allow_unknown_elements, schema)
        if token in records:
            continue
        if smiles not in by_smiles:
            disk = graph_model._molecular_graph_disk_cache
            features = (disk.get(smiles, require_single_component, allow_unknown_elements, schema)
                        if disk is not None else None)
            if features is None:
                features = graph_model._immutable_molecular_features(
                    smiles, require_single_component, allow_unknown_elements, schema)
                if disk is not None and not disk.read_only:
                    disk.put(smiles, require_single_component, allow_unknown_elements, schema, features)
            by_smiles[smiles] = byte_cache._encode(features)
        payload = by_smiles[smiles]
        records[token] = PreparedGraphRecord(smiles, key, mass_hex, token, payload,
                                             hashlib.sha256(payload).hexdigest())
    if bindings_json != _json(_bindings()):
        raise ValueError("Graph helper/source changed during preparation")
    return _make(records.values(), require_single_component, allow_unknown_elements, bindings_json)


def merge_prepared_graphs(payloads):
    """Merge independently prepared payloads, rejecting conflicting bindings."""
    if isinstance(payloads, VerifiedPreparedGraphs):
        _validate_header(payloads)
        return payloads
    if not isinstance(payloads, Sequence) or isinstance(payloads, (str, bytes)):
        raise TypeError("Expected a sequence of verified graph payloads")
    if not payloads:
        return _make((), False, True)
    first = payloads[0]
    _validate_header(first)
    records = {}
    for prepared in payloads:
        _validate_header(prepared)
        if (prepared.bindings_json != first.bindings_json or
                prepared.require_single_component != first.require_single_component or
                prepared.allow_unknown_elements != first.allow_unknown_elements):
            raise ValueError("Cannot merge graph payloads with different source/policy bindings")
        for record in prepared.records:
            existing = records.get(record.input_sha256)
            if existing is not None and existing != record:
                raise ValueError("Conflicting immutable prepared graph records")
            records[record.input_sha256] = record
    return _make(records.values(), first.require_single_component,
                 first.allow_unknown_elements, first.bindings_json)


def assemble_prepared_graph_batch(candidates, prepared, *, device="cpu"):
    """Assemble exact legacy tensors from verified bytes, performing no RDKit work."""
    import torch
    _validate_header(prepared)
    if (not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes))
            or not len(candidates)):
        raise ValueError("At least one candidate is required for graph assembly")
    schema = graph_model.GRAPH_FEATURE_SCHEMA_VERSION
    nodes, edges, bonds, assignments, fingerprints = [], [], [], [], []
    offset = 0
    for graph_index, candidate in enumerate(candidates):
        smiles, key, mass_hex = _candidate_parts(candidate)
        token = _input_digest(smiles, key, mass_hex, prepared.require_single_component,
                              prepared.allow_unknown_elements, schema)
        record = prepared._lookup.get(token)
        if record is None or (record.smiles, record.official_key, record.mass_hex) != (smiles, key, mass_hex):
            raise ValueError("Candidate exact SMILES/key/mass is not covered by prepared graphs")
        n, node_bytes, e, edge_bytes, bond_bytes, packed = _decode_checked(record)
        nodes.append(np.frombuffer(node_bytes, dtype="<f4").reshape(n,32))
        edges.append(np.frombuffer(edge_bytes, dtype="<i8").reshape(e,2)+offset)
        bonds.append(np.frombuffer(bond_bytes, dtype="<f4").reshape(e,8))
        assignments.append(np.full(n,graph_index,dtype=np.int64))
        fingerprints.append(np.unpackbits(np.frombuffer(packed,dtype=np.uint8),bitorder="little",count=4263))
        offset += n
    return {'node_features':torch.tensor(np.concatenate(nodes),dtype=torch.float32,device=device),
            'edge_index':torch.tensor(np.concatenate(edges).T.copy(),dtype=torch.long,device=device),
            'edge_features':torch.tensor(np.concatenate(bonds),dtype=torch.float32,device=device),
            'batch':torch.tensor(np.concatenate(assignments),dtype=torch.long,device=device),
            'fingerprints':torch.tensor(np.stack(fingerprints),dtype=torch.float32,device=device)}


# Compatibility names for callers grouping both candidate-coverage contrasts.
def prepare_molecular_graphs(candidate_groups, **options):
    flattened = [candidate for group in candidate_groups for candidate in group]
    return prepare_molecular_graph_features(flattened, **options)


merge_prepared_molecular_graphs = merge_prepared_graphs
assemble_prepared_molecular_graphs = assemble_prepared_graph_batch
