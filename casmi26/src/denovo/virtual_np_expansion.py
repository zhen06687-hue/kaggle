"""Mass-indexed, on-demand natural-product reaction hypotheses.

No virtual library is materialized. The optional seed index stores only catalogue
row IDs and masses. Existing chemistry has 44 elementary rules and 24 explicitly
labelled two-step compositions; these are hypotheses, not a 45M-coverage claim.
Class-3 masks remove seed identities, not products legitimately reconstructed
from a different allowed parent. Generated structures always need dynamic
encoding when their key is denied in the catalogue evaluation view.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from src.analog.analog_propagation import enumerate_analog_candidates
from src.analog.transformations import transformation_specs
from src.chemistry.official_identity import canonicalize_smiles_to_ik14

NP_SOURCES = ("coconut", "lotus", "npatlas")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _catalog_identity(database):
    path = Path(database.directory) / "manifest.json" if hasattr(database, "directory") else None
    if path is not None and path.is_file():
        return _sha(path)
    return hashlib.sha256(json.dumps(database.manifest, sort_keys=True).encode()).hexdigest()


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + " must be a positive integer")


def _key(value):
    return value.decode("ascii") if isinstance(value, (bytes, np.bytes_)) else str(value)


def _np_scores(database, row_ids):
    """Read canonical scores without mutating the immutable base catalogue."""
    ids = np.asarray(row_ids, dtype=np.int64)
    scores = np.asarray(database.np_likeness[ids])
    overlay = getattr(database, "mass_overlay", None)
    return overlay.np_likeness(ids, scores) if overlay is not None else scores


def resolve_transformations(transforms=None, *, include_composed=False):
    """Select named, already witnessed rules without inventing mass-only rules."""
    all_specs = transformation_specs()
    by_id = {spec.id: spec for spec in all_specs}
    if transforms is None:
        return tuple(spec for spec in all_specs if include_composed or not spec.steps)
    selected = []
    for item in transforms:
        name = item if isinstance(item, str) else getattr(item, "id", None)
        if name not in by_id or (not isinstance(item, str) and item != by_id[name]):
            raise ValueError("Only the existing witnessed transformations are accepted")
        if by_id[name].steps and not include_composed:
            raise ValueError("Two-step compositions need include_composed=True")
        if name not in {spec.id for spec in selected}:
            selected.append(by_id[name])
    if not selected:
        raise ValueError("At least one transformation is required")
    return tuple(selected)


@dataclass
class NaturalProductSeedIndex:
    row_ids: np.ndarray
    masses: np.ndarray
    catalog_rows: int
    source_mask: int
    catalog_manifest_sha256: str
    canonical_properties_overlay_sha256: str | None = None

    def __post_init__(self):
        if self.canonical_properties_overlay_sha256 is not None and (
                not isinstance(self.canonical_properties_overlay_sha256, str)
                or len(self.canonical_properties_overlay_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.canonical_properties_overlay_sha256)):
            raise ValueError("NP seed correction provenance requires an exact SHA-256")
        if (self.row_ids.ndim != 1 or self.masses.shape != self.row_ids.shape
                or not np.issubdtype(self.row_ids.dtype, np.integer)
                or np.any(self.row_ids < 0) or np.any(self.row_ids >= self.catalog_rows)
                or len(np.unique(self.row_ids)) != len(self.row_ids)
                or not np.isfinite(self.masses).all() or np.any(self.masses <= 0)
                or np.any(np.diff(self.masses) < 0)):
            raise ValueError("NP seed rows must be unique, valid and mass sorted")

    @classmethod
    def from_catalog(cls, database, *, chunk_rows=1_000_000):
        _positive(chunk_rows, "chunk_rows")
        mapping = database.manifest.get("source_flags", {})
        defined = list(mapping.values())
        if (any(type(bit) is not int or bit < 1 or bit & (bit - 1) for bit in defined)
                or len(set(defined)) != len(defined)):
            raise ValueError("Catalogue source bits must be distinct powers of two")
        bits = [mapping[name] for name in NP_SOURCES if name in mapping]
        if not bits or any(type(bit) is not int or bit < 1 or bit & (bit - 1) for bit in bits):
            raise ValueError("Catalogue needs real NP source-bit definitions")
        if len(set(bits)) != len(bits):
            raise ValueError("NP source flags overlap")
        mask = int(np.bitwise_or.reduce(bits))
        selected = []
        for start in range(0, len(database), chunk_rows):
            flags = np.asarray(database.source_flags[start:start + chunk_rows])
            if not np.issubdtype(flags.dtype, np.integer) or np.any(flags < 0):
                raise ValueError("Source flags must be nonnegative integers")
            selected.append(np.flatnonzero(flags & mask).astype(np.int64) + start)
        rows = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
        masses = np.asarray(database.masses[rows], dtype=np.float64)
        overlay = getattr(database, "mass_overlay", None)
        if overlay is not None:
            masses = overlay.values(rows, original=masses)
            order = np.lexsort((rows, masses))
            rows, masses = rows[order], masses[order]
        return cls(rows, masses, len(database), mask, _catalog_identity(database),
                   overlay.sha256 if overlay is not None else None)

    def audit(self):
        return {"actual_seed_rows": len(self.row_ids), "catalog_rows": self.catalog_rows,
            "np_source_names": list(NP_SOURCES), "np_source_mask": self.source_mask,
            "array_bytes": self.row_ids.nbytes + self.masses.nbytes,
            "catalog_manifest_sha256": self.catalog_manifest_sha256,
            "canonical_properties_overlay_sha256": self.canonical_properties_overlay_sha256,
            "virtual_structures_persisted": 0, "virtual_coverage_claim": None}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError("Choose an empty seed-index directory")
        for name, array in (("row_ids.npy", self.row_ids), ("masses.npy", self.masses)):
            np.save(directory / name, array, allow_pickle=False)
        manifest = {"format": "casmi26-stage4-np-seeds-v1", **self.audit(), "files": {
            name: {"sha256": _sha(directory / name), "bytes": (directory / name).stat().st_size}
            for name in ("row_ids.npy", "masses.npy")}}
        temporary = directory / "manifest.pending.json"
        temporary.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        temporary.replace(directory / "manifest.json")
        return manifest

    @classmethod
    def load(cls, directory, database):
        directory = Path(directory)
        m = json.loads((directory / "manifest.json").read_text())
        if (m.get("format") != "casmi26-stage4-np-seeds-v1"
                or m.get("catalog_manifest_sha256") != _catalog_identity(database)):
            raise ValueError("Seed index belongs to a different catalogue")
        for name in ("row_ids.npy", "masses.npy"):
            if _sha(directory / name) != m["files"][name]["sha256"]:
                raise ValueError("Seed-index array checksum mismatch")
        index = cls(np.load(directory / "row_ids.npy", mmap_mode="r", allow_pickle=False),
            np.load(directory / "masses.npy", mmap_mode="r", allow_pickle=False),
            m["catalog_rows"], m["np_source_mask"], m["catalog_manifest_sha256"],
            m.get("canonical_properties_overlay_sha256"))
        expected = cls.from_catalog(database)
        if (index.catalog_rows != expected.catalog_rows or index.source_mask != expected.source_mask
                or not np.array_equal(index.row_ids, expected.row_ids)
                or not np.array_equal(index.masses, expected.masses)
                or index.canonical_properties_overlay_sha256 != expected.canonical_properties_overlay_sha256):
            raise ValueError("Seed index does not cover exactly the actual NP rows")
        return index


class VirtualNPExpander:
    def __init__(self, index, database, *, include_composed=False, transforms=None):
        if index.catalog_rows != len(database) or index.catalog_manifest_sha256 != _catalog_identity(database):
            raise ValueError("Seed index/catalogue provenance mismatch")
        overlay = getattr(database, "mass_overlay", None)
        if index.canonical_properties_overlay_sha256 != (overlay.sha256 if overlay is not None else None):
            raise ValueError("Seed index/canonical properties overlay provenance mismatch")
        if not np.isfinite(_np_scores(database, index.row_ids)).all():
            raise ValueError("NP seed tie-breaker scores must be finite")
        self.index, self.database = index, database
        self.specs = resolve_transformations(transforms, include_composed=include_composed)

    def expand(self, target_neutral_mass, *, excluded_seed_keys=(), denied_catalog_keys=(),
            excluded_product_keys=(), query_spectra=None, parent_ppm=12., product_ppm=10.,
            max_parent_rows=64, max_seed_hits_per_rule=128, max_candidates=128,
            max_products_per_transform=8, max_heavy_atoms=128, max_seconds=2., clock=None):
        """Generate one indexed expansion round with a cooperative time budget.

        ``denied_catalog_keys`` never removes a newly reconstructed product.
        Generated products are always dynamically encoded; the denied flag
        additionally records that its masked row must not be recovered by key.
        RDKit calls are product/atom bounded; the wall budget is cooperative,
        checked between calls, and is not advertised as a process timeout.
        """
        clock = time.monotonic if clock is None else clock
        started = clock()
        target = float(target_neutral_mass)
        if not math.isfinite(target) or target <= 0:
            raise ValueError("Target neutral mass must be finite and positive")
        if not 0 < parent_ppm <= 12 or not 0 < product_ppm <= 10:
            raise ValueError("Parent/product ppm limits are at most 12/10")
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")
        for name, value in (("max_parent_rows", max_parent_rows), ("max_seed_hits_per_rule", max_seed_hits_per_rule),
                ("max_candidates", max_candidates), ("max_products_per_transform", max_products_per_transform),
                ("max_heavy_atoms", max_heavy_atoms)):
            _positive(value, name)
        blocked_seeds, denied_rows, blocked_products = (
            {_key(value) for value in values}
            for values in (excluded_seed_keys, denied_catalog_keys, excluded_product_keys))
        audit = {**self.index.audit(), "selected_rules": len(self.specs),
            "elementary_rules": sum(not s.steps for s in self.specs),
            "composed_rules": sum(bool(s.steps) for s in self.specs), "candidate_mass_ppm": product_ppm,
            "seed_window_ppm": parent_ppm, "seed_hits_in_windows": 0, "seed_hit_cap_applied": False,
            "seed_window_ppm_reference": "expected_parent_mass",
            "excluded_seed_hits": 0, "parent_rows_executed": 0, "reaction_calls": 0,
            "deadline_reached": False, "candidate_cap_reached": False, "budget_type": "cooperative_between_bounded_calls"}
        parents = {}
        for spec in self.specs:
            center = target - spec.delta_mass
            if center <= 0:
                continue
            width = center * parent_ppm * 1e-6
            lo = int(np.searchsorted(self.index.masses, center - width, side="left"))
            hi = int(np.searchsorted(self.index.masses, center + width, side="right"))
            audit["seed_hits_in_windows"] += hi - lo
            if hi - lo > max_seed_hits_per_rule:
                middle = int(np.searchsorted(self.index.masses, center))
                lo = max(lo, min(hi - max_seed_hits_per_rule, middle - max_seed_hits_per_rule // 2))
                hi = lo + max_seed_hits_per_rule
                audit["seed_hit_cap_applied"] = True
            for position in range(lo, hi):
                row = int(self.index.row_ids[position])
                key = _key(self.database.keys[row])
                if key in blocked_seeds:
                    audit["excluded_seed_hits"] += 1
                    continue
                parents.setdefault(row, []).append(spec)
        # Real catalogue NP-score breaks mass-compatible seed ties; it is not a
        # claim that this score proves a molecule's biological origin.
        scores = dict(zip(parents, _np_scores(self.database, list(parents))))
        ordered = sorted(parents, key=lambda row: (-float(scores[row]), row))
        candidates = {}
        for row in ordered[:max_parent_rows]:
            if clock() - started >= max_seconds:
                audit["deadline_reached"] = True
                break
            parent_key = _key(self.database.keys[row])
            parent_smiles = self.database.smiles(row)
            audit["parent_rows_executed"] += 1
            for spec in parents[row]:
                if clock() - started >= max_seconds:
                    audit["deadline_reached"] = True
                    break
                audit["reaction_calls"] += 1
                products = enumerate_analog_candidates(parent_smiles, target, transforms=[spec.id],
                    ppm_tolerance=product_ppm, max_products_per_transform=max_products_per_transform,
                    max_intermediates=max_products_per_transform, max_candidates=max_candidates,
                    max_heavy_atoms=max_heavy_atoms, query_spectra=query_spectra)
                for product in products:
                    key = canonicalize_smiles_to_ik14(product["smiles"])
                    if not key or key == parent_key or key in blocked_products:
                        continue
                    steps = list(spec.steps or (spec.id,))
                    item = {**product, "key": key, "tautomer_inchikey14": key,
                        "candidate_source": "virtual_np", "origin": "virtual_np", "catalog_row_id": None,
                        "catalog_lookup_permitted": False, "product_catalog_key_denied": key in denied_rows,
                        "parent_key": parent_key, "parent_catalog_row_id": row,
                        "parent_source_flags": int(self.database.source_flags[row]),
                        "parent_np_source_flags": int(self.database.source_flags[row]) & self.index.source_mask,
                        "transform_steps": steps, "reaction_step_count": len(steps),
                        "virtual_route_prior": 1. / len(steps), "is_virtual_np": True}
                    old = candidates.get(key)
                    if old is None or (len(steps), row, spec.id) < (old["reaction_step_count"], old["parent_catalog_row_id"], old["transform_id"]):
                        candidates[key] = item
                if len(candidates) >= max_candidates:
                    audit["candidate_cap_reached"] = True
                    break
            if audit["candidate_cap_reached"]:
                break
        result = sorted(candidates.values(), key=lambda item: (-item["virtual_route_prior"],
            abs(item["mass_error_ppm"]), item["key"]))[:max_candidates]
        audit.update(generated_unique_candidates=len(result), elapsed_seconds=clock() - started,
            excluded_seed_keys=len(blocked_seeds), parent_row_cap_applied=len(ordered) > max_parent_rows)
        return {"candidates": result, "audit": audit}
