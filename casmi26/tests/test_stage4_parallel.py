"""Tiny real CPU/mmap/process checks, not evidence of 400-query performance."""
import hashlib
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.pipeline import stage4_parallel as P


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def details(path): return {"sha256": sha(path), "size_bytes": path.stat().st_size}


def _sources(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    catalog = tmp_path / "catalog"; catalog.mkdir()
    library = tmp_path / "library"; library.mkdir()
    texts = ["CCO", "CCCO"]
    masses = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in texts]
    keys = [canonicalize_smiles_to_ik14(s) for s in texts]
    data = {"masses": np.asarray(masses, dtype="<f8"), "keys": np.asarray(keys, dtype="S14"),
        "source_flags": np.asarray([2, 4], dtype="<u4"), "np_likeness": np.asarray([1, 1], dtype="<f2"),
        "formula_hashes": np.asarray([1, 2], dtype="<u8"),
        "smiles_offsets": np.asarray([0, 3, 7], dtype="<u8")}
    for name, value in data.items(): np.save(catalog / (name + ".npy"), value)
    (catalog / "smiles.utf8").write_bytes(b"CCOCCCO")
    pq.write_table(pa.table({"tautomer_inchikey14": keys, "molecular_formula": ["C2H6O", "C3H8O"]}), catalog / "structures.parquet")
    manifest = {"format_version": 1, "rows": 2, "source_flags": {"train": 1, "coconut": 2, "lotus": 4, "npatlas": 8},
        "files": {p.name: details(p) for p in catalog.iterdir()}}
    (catalog / "manifest.json").write_text(json.dumps(manifest))
    precursor = masses[0] + 1.007276452320935
    metadata = {"row_id": [0], "tautomer_inchikey14": [keys[0]], "normalized_smiles": [texts[0]],
        "exact_neutral_mass": [masses[0]], "precursor_mz": [precursor], "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"], "instrument_type": ["timsTOF"], "collision_energy_ev": [[20.]],
        "ingest_lib": ["fixture"], "base_peak_intensity": [1000.]}
    pq.write_table(pa.table(metadata), library / "metadata.parquet")
    for name, value in {"mz": np.asarray([15.023, 31.018], dtype="<f4"),
            "intensity": np.asarray([.4, .6], dtype="<f4"), "entropy_intensity": np.asarray([.4, .6], dtype="<f4"),
            "offsets": np.asarray([0, 2], dtype="<u8"), "mass_order": np.asarray([0], dtype="<i8"),
            "sorted_masses": np.asarray([masses[0]], dtype="<f8"), "row_id_to_index": np.asarray([0], dtype="<i8")}.items():
        np.save(library / (name + ".npy"), value)
    lm = {"schema_version": 1, "files": [{"name": p.name, **details(p)} for p in library.iterdir()]}
    (library / "manifest.json").write_text(json.dumps(lm))
    obs = [{"molecule_id": "fixture-query", "spectrum_id": "fixture-spectrum", "precursor_mz": precursor,
        "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF",
        "collision_energy_ev": [20.], "base_peak_intensity": 1000.,
        "ms2_mzs": [15.023, 31.018], "ms2_normalized_intensities": [.4, .6]}]
    mask = tmp_path / "mask.npy"; np.save(mask, np.asarray([True]))
    descriptor = P.CPUWorkerDescriptor(str(catalog), str(library), str(tmp_path / "cache"),
        sha(catalog / "manifest.json"), sha(library / "manifest.json"),
        options={"enable_analog": False, "enable_virtual_np": False})
    task = {"query_id": "fixture-query", "observed_spectra": obs,
        "reference_mask_path": str(mask), "reference_mask_sha256": sha(mask),
        "denied_reference_keys": [], "denied_catalog_keys": [], "denied_seed_keys": []}
    return descriptor, task, keys, masses


def _scope_probe(_):
    import socket
    try:
        socket.socket(socket.AF_INET)
    except PermissionError:
        blocked = True
    else:
        blocked = False
    local = socket.socket(socket.AF_UNIX); local.close()
    return {"blocked": blocked, "cuda_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "threads": [os.environ.get(name) for name in P.THREAD_ENV]}


def test_spawn_workers_readonly_mmap_masks_cache_and_no_ip(tmp_path):
    spec, task, keys, _ = _sources(tmp_path)
    previous_visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    with P.ParallelChemistry(spec, max_workers=2) as pool:
        first = pool.prepare_queries([task])[0]
        result = P.load_prepared_result(first)
        assert [row["key"] for row in result["pool"]] == [keys[0]]
        assert result["raw"]["multi"] and not first["cache_hit"]
        again = pool.prepare_queries([task])[0]
        assert again["cache_hit"] and again["key"] == first["key"]
        denied = {**task, "denied_catalog_keys": [keys[0]]}
        other = P.load_prepared_result(pool.prepare_queries([denied])[0])
        assert other["pool"] == []
        assert other["audit"]["stage2_evidence_cache_hit"] is True
        scopes = list(pool.executor.map(_scope_probe, range(2)))
        assert all(s["blocked"] and s["cuda_visibility"] == "" and set(s["threads"]) == {"1"} for s in scopes)
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == previous_visibility
    report = pool.report()
    assert report["max_workers"] == 2 and report["start_method"] == "spawn"
    assert 1 <= report["actual_initialized_worker_count"] <= 2
    assert report["tasks_submitted"] == report["tasks_completed"] == 3 and report["failures"] == 0
    assert report["task_result_cache_hits"] == 1
    assert all(w["readonly_mmap"] and not w["cuda_initialized"] and w["python_ip_audit_guard_installed"] for w in report["worker_initializations"])
    assert all(w["catalogue"]["learned_embeddings_opened"] is False for w in report["worker_initializations"])
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == previous_visibility


def test_known_mechanical_rows_do_not_need_learned_vectors_or_rdkit(tmp_path, monkeypatch):
    spec, _, keys, _ = _sources(tmp_path)
    table = P._mechanical_catalogue(spec.catalog_root, spec.catalog_manifest_sha256)
    import src.chemistry.official_identity as identity
    monkeypatch.setattr(identity, "canonicalize_smiles_to_ik14", lambda *_: pytest.fail("Known row must use bound mechanical identity"))
    rows = table.candidate_records([1, 0])
    assert [row["key"] for row in rows] == keys[::-1]
    assert [row["formula"] for row in rows] == ["C3H8O", "C2H6O"]
    assert table.report()["read_only_mmaps"]
    assert not hasattr(table, "embeddings") and not hasattr(table, "packed_fingerprints")


def test_cache_singleflight_binding_and_corruption_fail_closed(tmp_path):
    cache = P.EvidenceCache(tmp_path / "cache", {"source": "fixture-v1"})
    calls = []
    a = cache.get_or_compute("prepare", {"mask": "a"}, lambda: calls.append(1) or {"value": 7})
    b = cache.get_or_compute("prepare", {"mask": "a"}, lambda: pytest.fail("Cache hit must not compute"))
    c = cache.get_or_compute("prepare", {"mask": "b"}, lambda: {"value": 8})
    assert calls == [1] and b["cache_hit"] and a["key"] != c["key"]
    path = Path(a["path"]); path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        cache.get_or_compute("prepare", {"mask": "a"}, lambda: pytest.fail("Corruption is not a recompute permission"))


def test_unavailable_observed_numbers_roundtrip_without_scientific_replacement(tmp_path):
    cache = P.EvidenceCache(tmp_path / "cache", {})
    desc = cache.get_or_compute("prepare", {"observed": [float("nan"), float("inf"), -float("inf")]},
        lambda: {"measurement": float("nan")})
    got = P.load_prepared_result(desc)
    assert math.isnan(got["measurement"])
    again = cache.get_or_compute("prepare", {"observed": [float("nan"), float("inf"), -float("inf")]}, lambda: pytest.fail("Exact unavailable inputs must hit"))
    assert again["cache_hit"]


def test_cpu_pool_rejects_cuda_fork_and_invalid_worker_counts(tmp_path):
    spec, _, _, _ = _sources(tmp_path)
    with pytest.raises(ValueError, match="must not fork"):
        P.ParallelChemistry(spec, start_method="fork")
    for n in (0, 21, True):
        with pytest.raises(ValueError): P.ParallelChemistry(spec, max_workers=n)


def test_round_robin_virtual_work_does_not_starve_later_rules(monkeypatch):
    class Catalog:
        keys = np.asarray([c * 14 for c in "ABC"], dtype="S14")
        np_likeness = np.asarray([3., 2., 1.]); source_flags = np.asarray([2, 2, 2])
        def smiles(self, row): return "fixture-parent-" + str(row)
    index = SimpleNamespace(row_ids=np.arange(3), masses=np.asarray([100., 100., 100.]), source_mask=2,
        audit=lambda: {"actual_seed_rows": 3})
    specs = [SimpleNamespace(id="rule" + str(i), delta_mass=0., steps=()) for i in range(3)]
    expander = P.DeterministicVirtualNPExpander(SimpleNamespace(index=index, database=Catalog(), specs=specs))
    import src.analog.analog_propagation as analog
    seen = []
    monkeypatch.setattr(analog, "enumerate_analog_candidates", lambda parent, target, **kw: seen.append((parent, kw["transforms"][0])) or [])
    got = expander.expand(100., max_parent_rows=2, max_reaction_calls=4)
    assert seen == [("fixture-parent-0", "rule0"), ("fixture-parent-0", "rule1"),
                    ("fixture-parent-0", "rule2"), ("fixture-parent-1", "rule0")]
    assert got["audit"]["reaction_calls"] == 4 and got["audit"]["rules_executed"] == 3
    assert got["audit"]["wallclock_selects_candidates"] is False
    seen.clear()
    expander.expand(100., excluded_seed_keys={"A" * 14}, max_parent_rows=1)
    assert all(parent == "fixture-parent-1" for parent, _ in seen)
    with pytest.raises(ValueError, match="rejects clock"):
        expander.expand(100., max_seconds=2.)


def test_real_virtual_mask_can_reconstruct_only_from_an_allowed_other_parent():
    from test_stage4_virtual_np_expansion import CatalogFixture, mass
    from src.denovo.virtual_np_expansion import NaturalProductSeedIndex, VirtualNPExpander
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    db = CatalogFixture([("CCO", 2), ("CCOC", 2)])
    truth = canonicalize_smiles_to_ik14("CCO")
    expander = P.DeterministicVirtualNPExpander(VirtualNPExpander(NaturalProductSeedIndex.from_catalog(db), db, transforms=["o_methyl_remove"]))
    got = expander.expand(mass("CCO"), excluded_seed_keys={truth}, denied_catalog_keys={truth})
    candidate = next(row for row in got["candidates"] if row["key"] == truth)
    assert candidate["parent_key"] != truth and candidate["catalog_row_id"] is None
    assert candidate["catalog_lookup_permitted"] is False and candidate["product_catalog_key_denied"] is True


def test_fragment_cache_separates_ppm_models_but_reuses_raw_bond_cuts(tmp_path, monkeypatch):
    spec, task, keys, masses = _sources(tmp_path)
    from src.reranker.metfrag_shield import AsymmetricPPMModel
    cache = P.EvidenceCache(tmp_path / "fragment-cache", {"source": "fixture"})
    monkeypatch.setattr(P, "_WORKER", {"cache": cache, "shield": None, "tasks": 0})
    monkeypatch.setattr(P, "_worker_profile", lambda: {"pid": 1, "cuda_initialized": False})
    candidate = {"key": keys[0], "smiles": "CCO", "catalog_row_id": None, "exact_mass": masses[0]}
    ppm = AsymmetricPPMModel(location_ppm=0., sigma_left_ppm=.5, sigma_right_ppm=.5, empirical_mean_ppm=0.,
        molecules=8, excluded_folds=(0,), purpose="cv", training_manifest_sha256="a" * 64,
        training_keys_sha256="b" * 64, by_polarity={}, diagnostics={}).report()
    base = {"query_id": "fixture-query", "observed_spectra": task["observed_spectra"], "candidates": [candidate],
        "selected_by_view": {"view": [[keys[0], "CCO"]]}, "ppm_model": ppm, "reporting_fold": 0,
        "catalogue_manifest_sha256": spec.catalog_manifest_sha256, "shield_config": {"use_numba": False}}
    first = P.fragment_task(base); a = P.load_fragment_result(first)
    changed = {**base, "ppm_model": {**ppm, "location_ppm": 2.}}
    second = P.fragment_task(changed); b = P.load_fragment_result(second)
    assert first["key"] != second["key"]
    assert a["features"][0]["metfrag_precursor_ppm_log_likelihood"] != b["features"][0]["metfrag_precursor_ppm_log_likelihood"]
    assert len(list((tmp_path / "fragment-cache/fragment_record").rglob("*.json"))) == 1
    assert P.fragment_task(base)["cache_hit"]
    with pytest.raises(ValueError, match="at most 80"):
        P.fragment_task({**base, "selected_by_view": {"view": [[keys[0], "CCO"]] * 81}})


def test_cpu_worker_revalidates_cached_reference_mask_file_entity(tmp_path):
    spec, task, _, _ = _sources(tmp_path)
    with P.ParallelChemistry(spec, max_workers=1) as pool:
        pool.prepare_queries([task])
        # The same path/SHA is not permission to keep reading a changed mmap.
        np.save(task["reference_mask_path"], np.asarray([False]))
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            pool.prepare_queries([task])
    report = pool.report()
    assert report["tasks_submitted"] == 2 and report["tasks_completed"] == 1 and report["failures"] == 1


def test_network_dynamic_graph_preparation_stays_in_cpu_workers(tmp_path):
    spec, _, _, _ = _sources(tmp_path)
    spec = replace(spec, graph_cache_root=str(tmp_path / "graphs"))
    with P.ParallelChemistry(spec, max_workers=1) as pool:
        result = pool.prepare_graphs([{"query_id": "network-query", "smiles": ["CCO", "CCN"]}])
        assert result[0]["prepared_graphs"] == 2 and result[0]["worker"]["cuda_initialized"] is False
        assert "descriptors" not in result[0]  # No graph payload or catalogue crosses IPC.
    from src.inference.stage4_mechanical_cache import MechanicalGraphCache
    cache = MechanicalGraphCache(tmp_path / "graphs", readonly=True)
    try:
        assert len(cache.get_many(["CCO", "CCN"])) == 2
    finally:
        cache.close()


def test_pure_reaction_primitives_share_work_but_scores_keep_exact_original_arithmetic(tmp_path, monkeypatch):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import src.analog.analog_propagation as analog
    import src.denovo.test_network_overlay as network
    target = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCOC"))
    options = {"transforms": ["o_methyl_add"], "query_spectra": []}
    oracle_a = analog.enumerate_analog_candidates("CCO", target, parent_score=.1, **options)
    oracle_b = analog.enumerate_analog_candidates("CCO", target, parent_score=.8, **options)
    assert oracle_a and oracle_b
    original_single = analog._apply_single
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        yield from original_single(*args, **kwargs)
    monkeypatch.setattr(analog, "_apply_single", counted)
    original_network_alias = network.enumerate_analog_candidates
    cache = P.install_reaction_cache(tmp_path / "reactions", {"rdkit": "fixture-source-bound"})
    try:
        a = analog.enumerate_analog_candidates("CCO", target, parent_score=.1, **options)
        b = network.enumerate_analog_candidates("CCO", target, parent_score=.8, **options)
        assert a == oracle_a and b == oracle_b
        assert calls == [1], "Different parent confidence must reuse pure SMARTS chemistry"
        assert cache.cache_hits == 0  # Full confidence-dependent results are separate.
        assert cache.primitives.cache_hits["reaction_primitive"] == 1
        assert cache.primitives.cache_hits["normalization"] >= 1
        assert cache.primitives.cache_hits["np_descriptor"] >= 1
        assert cache.primitives.report()["score_arithmetic_cached"] is False
    finally:
        cache.uninstall()
    assert network.enumerate_analog_candidates is original_network_alias


def test_prepared_query_hit_repairs_missing_dynamic_graph_in_cpu_scope(tmp_path, monkeypatch):
    _, task, _, _ = _sources(tmp_path)
    from src.inference.stage4_mechanical_cache import MechanicalGraphCache
    cache = P.EvidenceCache(tmp_path / "query-cache", {"fixture": True})
    payload = {"raw": {}, "hypotheses": [], "pool": [{"key": "A" * 14, "smiles": "CCN", "catalog_row_id": None}],
        "virtual_audits": [], "audit": {}}
    cache.get_or_compute("prepare", P._task_inputs(task, kind="prepare"), lambda: payload)
    graph = MechanicalGraphCache(tmp_path / "graphs")
    monkeypatch.setattr(P, "_WORKER", {"cache": cache, "graph_cache": graph, "tasks": 0})
    monkeypatch.setattr(P, "_reference_mask", lambda _: np.asarray([True]))
    monkeypatch.setattr(P, "_worker_profile", lambda: {"pid": 1, "cuda_initialized": False})
    try:
        descriptor = P.prepare_task(task)
        assert descriptor["cache_hit"]
        assert len(graph.get_many(["CCN"])) == 1
        assert P.load_prepared_result(descriptor) == payload
    finally:
        graph.close()


def test_concurrent_same_query_is_singleflight_across_spawned_workers(tmp_path):
    spec, task, _, _ = _sources(tmp_path)
    with P.ParallelChemistry(spec, max_workers=2) as pool:
        a, b = pool.prepare_queries([task, task])
        assert sorted([a["cache_hit"], b["cache_hit"]]) == [False, True]
        assert a["key"] == b["key"] and a["sha256"] == b["sha256"]
    assert len(list((tmp_path / "cache/prepare").rglob("*.json"))) == 1
    assert pool.report()["failures"] == 0


def test_virtual_window_filters_denied_and_incompatible_seeds_before_hit_caps(monkeypatch):
    class Catalog:
        keys = np.asarray(["A" + str(i).zfill(13) for i in range(129)], dtype="S14")
        np_likeness = np.zeros(129); source_flags = np.full(129, 2)
        def smiles(self, row): return "fixture-parent-" + str(row)
    db = Catalog()
    index = SimpleNamespace(row_ids=np.arange(129), masses=np.full(129, 100.), source_mask=2,
        audit=lambda: {"actual_seed_rows": 129})
    specs = [SimpleNamespace(id="rule", delta_mass=0., steps=())]
    expander = P.DeterministicVirtualNPExpander(SimpleNamespace(index=index, database=db, specs=specs))
    import src.analog.analog_propagation as analog
    seen = []
    monkeypatch.setattr(analog, "enumerate_analog_candidates", lambda parent, target, **kw: seen.append(parent) or [])
    denied = {key.decode() for key in db.keys[:128]}
    got = expander.expand(100., excluded_seed_keys=denied, max_parent_rows=1, max_seed_hits_per_rule=128)
    assert seen == ["fixture-parent-128"]
    assert got["audit"]["excluded_seed_hits"] == 128
    assert got["audit"]["seed_hit_cap_after_view_and_product_mass_exclusions"] is True
    # In the 12ppm parent window but outside the 10ppm actual product window:
    # it must not consume the reaction work budget or invoke chemistry.
    index.row_ids = np.asarray([128]); index.masses = np.asarray([100.0011])
    seen.clear()
    got = expander.expand(100.)
    assert not seen and got["audit"]["reaction_calls"] == 0
    assert got["audit"]["mass_incompatible_seed_hits"] == 1


def test_virtual_eligible_work_budget_is_same_with_cold_and_full_result_cache(tmp_path):
    from test_stage4_virtual_np_expansion import CatalogFixture, mass
    from src.denovo.virtual_np_expansion import NaturalProductSeedIndex, VirtualNPExpander
    db = CatalogFixture([("CCO", 2)])
    expander = P.DeterministicVirtualNPExpander(VirtualNPExpander(NaturalProductSeedIndex.from_catalog(db), db, transforms=["o_methyl_add"]))
    cache = P.install_reaction_cache(tmp_path / "reactions", {"fixture": True})
    try:
        a = expander.expand(mass("CCOC"), max_reaction_calls=1)
        uncached = {kind: count - cache.primitives.cache_hits.get(kind, 0)
                    for kind, count in cache.primitives.calls.items()}
        b = expander.expand(mass("CCOC"), max_reaction_calls=1)
        assert a["candidates"] and a["candidates"] == b["candidates"]
        assert a["audit"]["reaction_calls"] == b["audit"]["reaction_calls"] == 1
        assert {kind: count - cache.primitives.cache_hits.get(kind, 0)
                for kind, count in cache.primitives.calls.items()} == uncached
        assert cache.last_call_eligible is True
        rejected = expander.expand(mass("CCOC"), max_reaction_calls=1, max_heavy_atoms=1)
        assert not rejected["candidates"] and rejected["audit"]["reaction_calls"] == 0
        assert rejected["audit"]["eligibility_rejected_enumerations"] == 1
    finally:
        cache.uninstall()


def test_compatible_pure_evidence_keeps_original_leaf_and_rejects_derived_adoption(tmp_path):
    root = tmp_path / 'evidence'
    old_binding = {'producer': 'source11-fixture'}
    new_binding = {'producer': 'source12-fixture', 'properties_overlay': 'bound'}
    old = P.EvidenceCache(root, old_binding)
    original = old.get_or_compute('normalization', {'exact_smiles': 'CCO'}, lambda: {'value': 7})
    original_bytes = Path(original['path']).read_bytes()
    old.get_or_compute('prepare', {'observed': 'fixture'}, lambda: {'pool': ['old']})
    old.get_or_compute('fragment', {'observed': 'fixture'}, lambda: {'features': ['old']})
    new = P.EvidenceCache(root, new_binding, compatible_bindings=[old_binding])
    adopted = new.get_or_compute('normalization', {'exact_smiles': 'CCO'}, lambda: pytest.fail('Pure evidence should be adopted'))
    assert adopted['path'] == original['path'] and adopted['sha256'] == original['sha256']
    assert adopted['key'] == original['key'] and adopted['cache_hit']
    receipt = adopted['origin_preserving_reuse']
    assert receipt['original_input_binding_sha256'] == original['key']
    assert receipt['original_implementation_sha256'] == P._digest(old_binding)
    assert receipt['requested_input_binding_sha256'] != original['key']
    assert receipt['original_bytes_rewritten'] is False
    assert Path(original['path']).read_bytes() == original_bytes
    assert len(list((root / 'normalization').rglob('*.json'))) == 1
    assert P.load_prepared_result(new.get_or_compute('prepare', {'observed': 'fixture'}, lambda: {'pool': ['corrected']}))['pool'] == ['corrected']
    assert P.load_fragment_result(new.get_or_compute('fragment', {'observed': 'fixture'}, lambda: {'features': ['corrected']}))['features'] == ['corrected']
    assert new.report()['compatible_pure_evidence_reuse_counts'] == {'normalization': 1}
    Path(original['path']).write_bytes(original_bytes + b'broken')
    with pytest.raises((ValueError, json.JSONDecodeError)):
        new.get_or_compute('normalization', {'exact_smiles': 'CCO'}, lambda: pytest.fail('Do not recompute corrupt original evidence'))


def test_source11_pure_compatibility_is_exact_and_checks_transitive_dependencies(monkeypatch):
    import src.pipeline.stage4_evaluation as E
    names = set(P.SOURCE_NAMES) | {'data/spectra.py', 'inference/stage4_runtime.py',
        'inference/stage4_mechanical_cache.py', 'models/jestr_mist_retriever.py'}
    old = {name: 'a' * 64 for name in names}
    monkeypatch.setattr(P, 'SOURCE11_IMPLEMENTATIONS_SHA256', P._digest(old))
    current_sources = {**old, 'pipeline/stage4_parallel.py': 'b' * 64,
        'retrieval/stage4_catalog.py': 'c' * 64, 'denovo/virtual_np_expansion.py': 'd' * 64}
    monkeypatch.setattr(E, 'inference_implementation_binding', lambda: current_sources)
    current = {'format': P.FORMAT, 'rdkit': 'same-version', 'versions': {'numpy': 'same'},
        'sources': {name: current_sources[name] for name in P.SOURCE_NAMES}}
    restored = P.compatible_implementation_binding(old, current=current)
    assert restored['sources'] == {name: old[name] for name in P.SOURCE_NAMES}
    assert restored['versions'] == current['versions']
    assert current['sources']['pipeline/stage4_parallel.py'] == 'b' * 64
    with pytest.raises(ValueError, match='exact immutable Source11'):
        P.compatible_implementation_binding({**old, 'chemistry/mol_utils.py': 'e' * 64}, current=current)
    current_sources['data/spectra.py'] = 'e' * 64
    with pytest.raises(ValueError, match='scientific dependency changed'):
        P.compatible_implementation_binding(old, current=current)


def test_virtual_seed_overlay_moves_mass_windows_and_np_parent_priority(tmp_path, monkeypatch):
    from test_stage4_virtual_np_expansion import CatalogFixture, mass
    from src.denovo import virtual_np_expansion as V
    db = CatalogFixture([('CCO', 2), ('CCCO', 2)])
    original_masses = db.masses.copy()
    class Overlay:
        sha256 = 'f' * 64
        def values(self, ids, original=None):
            values = np.asarray(original if original is not None else db.masses[ids], dtype=float).copy()
            values[np.asarray(ids) == 0] = original_masses[1] + 1.
            return values
        def np_likeness(self, ids, original):
            return np.asarray([5. if int(row) == 1 else 1. for row in ids])
    db.mass_overlay = Overlay()
    index = V.NaturalProductSeedIndex.from_catalog(db)
    assert list(index.row_ids) == [1, 0]
    assert np.array_equal(index.masses, [original_masses[1], original_masses[1] + 1.])
    assert np.array_equal(db.masses, original_masses)
    assert index.audit()['canonical_properties_overlay_sha256'] == 'f' * 64
    index.save(tmp_path / 'corrected-index')
    assert V.NaturalProductSeedIndex.load(tmp_path / 'corrected-index', db).canonical_properties_overlay_sha256 == 'f' * 64
    old = V.NaturalProductSeedIndex(index.row_ids, index.masses, index.catalog_rows, index.source_mask, index.catalog_manifest_sha256)
    with pytest.raises(ValueError, match='overlay provenance'):
        V.VirtualNPExpander(old, db)
    del db.mass_overlay
    with pytest.raises(ValueError, match='actual NP rows'):
        V.NaturalProductSeedIndex.load(tmp_path / 'corrected-index', db)
    db.mass_overlay = Overlay()
    fake_index = SimpleNamespace(row_ids=np.arange(2), masses=np.asarray([100., 100.]), source_mask=2, audit=lambda: {})
    rules = [SimpleNamespace(id='fixture-rule', delta_mass=0., steps=())]
    expander = P.DeterministicVirtualNPExpander(SimpleNamespace(index=fake_index, database=db, specs=rules))
    import src.analog.analog_propagation as analog
    seen = []
    monkeypatch.setattr(analog, 'enumerate_analog_candidates', lambda parent, target, **kw: seen.append(parent) or [])
    expander.expand(100., max_parent_rows=1)
    assert seen == [db._smiles[1]]


def test_real_properties_overlay_corrects_cpu_mmap_search_and_spawn_without_mutation(tmp_path):
    spec, task, keys, masses = _sources(tmp_path)
    root = Path(spec.catalog_root)
    mass_array = np.load(root / 'masses.npy')
    mass_array[0] -= .99746522
    np.save(root / 'masses.npy', mass_array)
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest['files']['masses.npy'] = details(root / 'masses.npy')
    (root / 'manifest.json').write_text(json.dumps(manifest))
    base_sha = sha(root / 'manifest.json')
    from src.retrieval.stage4_catalog import FINGERPRINT_BYTES
    packed = bytes(FINGERPRINT_BYTES)
    overlay = tmp_path / 'properties.json'
    overlay.write_text(json.dumps({'format': 'casmi26-canonical-catalogue-properties-overlay-v1',
        'rdkit_version': '2026.03.3',
        'base_catalog_manifest_sha256': base_sha, 'candidate_count': 2, 'correction_count': 1,
        'fingerprint_bytes_per_row': FINGERPRINT_BYTES, 'fingerprint_bitorder': 'little',
        'audit_summary_sha256': 'a' * 64,
        'rows': [{'catalog_row_id': 0, 'key': keys[0], 'old_mass': float(mass_array[0]),
            'new_mass': masses[0], 'smiles_sha256': hashlib.sha256(b'CCO').hexdigest(),
            'new_fingerprint_hex': packed.hex(), 'new_fingerprint_sha256': hashlib.sha256(packed).hexdigest(),
            'old_fingerprint_sha256': hashlib.sha256(packed).hexdigest(),
            'old_np_likeness': 1., 'new_np_likeness': 3., 'old_formula': 'C2H6O', 'new_formula': 'C2H6O'}]}))
    spec = replace(spec, catalog_manifest_sha256=base_sha,
        mass_overlay=str(overlay), mass_overlay_sha256=sha(overlay))
    base_bytes = (root / 'masses.npy').read_bytes()
    table = P._mechanical_catalogue(root, base_sha, mass_overlay=str(overlay), mass_overlay_sha256=sha(overlay))
    assert list(table.search_mass(masses[0], 15.)) == [0]
    assert list(table.search_mass(float(mass_array[0]), 15.)) == []
    row = table.candidate_records([0])[0]
    assert row['exact_mass'] == masses[0] and row['np_likeness'] == 3.
    with P.ParallelChemistry(spec, max_workers=1) as pool:
        result = P.load_prepared_result(pool.prepare_queries([task])[0])
        candidate = next(row for row in result['pool'] if row.get('catalog_row_id') == 0)
        assert candidate['exact_mass'] == masses[0] and candidate['np_likeness'] == 3.
    assert (root / 'masses.npy').read_bytes() == base_bytes
    report = pool.report()['worker_profiles'][0]['catalogue']
    assert report['canonical_properties_overlay']['corrected_rows'] == 1
    assert report['learned_embeddings_opened'] is False and report['fingerprints_opened'] is False
