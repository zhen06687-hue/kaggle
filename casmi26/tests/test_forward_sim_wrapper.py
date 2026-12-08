from dataclasses import replace
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.models import forward_sim_wrapper as forward

REAL_ROOT_VALIDATOR = forward.iceberg_root_unavailable_reason
# Public MSG4M input, not a CASMI query or ground-truth structure. The original
# TSV SHA is 1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f.
AUTHOR_EMPTY_ROOT_SMILES = "CC[N+]1(CCCC(C1)C)CCOS(=O)(=O)O"


def test_rejects_unknown_release_and_wrong_checkpoint(tmp_path):
    path = tmp_path / "unreviewed.ckpt"
    path.write_bytes(b"not an author checkpoint")
    with pytest.raises(ValueError, match="Unreviewed"):
        forward.verify_checkpoints("NIST23", {"joint": path})
    with pytest.raises(ValueError, match="hash mismatch"):
        forward.verify_checkpoints("glacier_msg", {"joint": path})


@pytest.fixture
def simulator(tmp_path, monkeypatch):
    """A deliberately tiny unit fixture, never a simulated author score."""
    path = tmp_path / "fixture"
    path.write_bytes(b"unit fixture")
    release = {"family": "iceberg", "url": "https://example.invalid/test-only",
               "checkpoints": {"gen": hashlib.sha256(path.read_bytes()).hexdigest()},
               "adducts": ("[M+H]+",), "instruments": ("QTOF",)}
    monkeypatch.setitem(forward.WEIGHT_ALLOWLIST, "test-only", release)
    monkeypatch.setattr(forward, "iceberg_root_unavailable_reason", lambda *args: None)
    calls = []
    class UnitBackend:
        runtime = {"unit_fixture": True}
        def __init__(self, *args):
            pass
        def predict_batch(self, requests):
            calls.append(requests)
            return [np.array([[100., 1.], [125., .3]]) for _ in requests]
    monkeypatch.setattr(forward, "OfficialMsPredBackend", UnitBackend)
    sim = forward.VerifiedForwardSimulator("test-only", {"gen": path}, tmp_path,
                                          batch_size=2, cache_dir=tmp_path / "cache")
    return sim, calls


def request(**kwargs):
    return forward.ForwardRequest(**{"candidate_key": "fixture-a", "smiles": "CCO",
        "adduct": "[M+H]+", "collision_energy_ev": 20., "precursor_mz": 150., **kwargs})


def test_unsupported_conditions_do_not_initialize_backend(simulator):
    sim, calls = simulator
    output = sim.predict_batch([request(adduct="[M-H]-"), request(collision_energy_ev=None),
                                request(instrument="unknown")])
    assert not calls and sim._backend is None
    assert [p.reason for p in output] == ["unsupported_adduct", "missing_collision_energy_ev",
                                        "unsupported_instrument"]
    assert all(not p.available and not p.mz.size for p in output)


def test_batch_dedup_and_cache_bind_every_condition_and_model(simulator):
    sim, calls = simulator
    base = request()
    result = sim.predict_batch([base, base, replace(base, collision_energy_ev=30.),
                               replace(base, precursor_mz=151.)])
    assert [len(x) for x in calls] == [2, 1]
    assert all(p.available for p in result)
    assert sim._key(base) != sim._key(replace(base, smiles="CCC"))
    sim._cache.clear()
    assert sim.predict_batch([base])[0].available
    assert len(calls) == 2  # Actual computed cache survived memory eviction.
    first_key = sim._key(base)
    sim.fingerprint = "different-reviewed-weights"
    assert first_key != sim._key(base)


def test_actual_backend_error_is_not_replaced_by_zero(simulator, monkeypatch):
    sim, _ = simulator
    class BrokenBackend:
        runtime = {}
        def __init__(self, *args):
            raise forward.ForwardBackendUnavailable("missing native dependency")
    monkeypatch.setattr(forward, "OfficialMsPredBackend", BrokenBackend)
    with pytest.raises(forward.ForwardBackendUnavailable):
        sim.predict_batch([request()])


def test_view_top40_and_missing_values_excluded_from_zscore():
    candidates = [{"key": "a", "smiles": "CC"}, {"key": "b", "smiles": "CCC"},
                  {"key": "c", "smiles": "CCCC"}]
    observation = forward.ObservedSpectrum([100.], [1.], "[M+H]+", 20., 150.)
    class UnitScores:
        def __init__(self):
            self.calls = []
        def predict_batch(self, requests):
            self.calls.append(requests)
            return [forward.ForwardPrediction(np.array([100. if r.candidate_key == "a" else 120.]),
                       np.array([1.]), True, "unit-test", "unit-test") for r in requests]
    sim = UnitScores()
    result = forward.score_candidates_many({"view1": candidates, "view2": candidates[1:]},
        {"view1": [observation], "view2": [observation]}, {"iceberg": sim}, top_k=2)
    assert len(sim.calls) == 1 and len(sim.calls[0]) == 4
    first = result["view1"]
    assert first["a"]["iceberg_entropy"] == pytest.approx(1.)
    assert first["a"]["iceberg_cosine"] == pytest.approx(1.)
    assert first["b"]["iceberg_available"] == 1.
    assert first["c"]["forward_any_available"] == 0.
    assert first["a"]["z_iceberg"] == pytest.approx(1.)
    assert first["b"]["z_iceberg"] == pytest.approx(-1.)
    assert first["c"]["z_iceberg"] == 0.
    assert all(set(row) == set(forward.FEATURE_NAMES) for group in result.values() for row in group.values())
    assert all(row["glacier_available"] == 0. for group in result.values() for row in group.values())


def test_model_release_channel_and_bundle_path_validation(tmp_path):
    with pytest.raises(ValueError, match="channel/release"):
        forward.from_deployment_config({"source_root": "vendor/ms-pred", "models": {
            "glacier": {"release": "NIST23", "checkpoints": {}}}}, tmp_path)
    with pytest.raises(ValueError, match="leaves its bundle"):
        forward.from_deployment_config({"source_root": "vendor/ms-pred", "models": {
            "glacier": {"release": "glacier_msg", "checkpoints": {"joint": "../outside"}}}}, tmp_path)


def test_tampered_cache_is_rejected(simulator):
    sim, _ = simulator
    r = request()
    sim.predict_batch([r]); sim._cache.clear()
    key = sim._key(r)
    np.savez_compressed(sim.cache_dir / (key + ".npz"), key="another-input",
                        model_fingerprint=sim.fingerprint, mz=np.array([100.]), intensity=np.array([1.]))
    with pytest.raises(ValueError, match="cache binding mismatch"):
        sim.predict_batch([r])


def test_invalid_spectrum_is_not_observed(simulator):
    sim, _ = simulator
    with pytest.raises(ValueError, match="Invalid actual"):
        sim._prediction([100.], [float("nan")])
    with pytest.raises(ValueError, match="Invalid actual"):
        sim._prediction([100.], [-1.])
    empty = sim._prediction([], [])
    assert empty.available  # A supported model can genuinely predict no peaks.


def test_one_unsupported_author_root_does_not_drop_valid_batch(simulator, monkeypatch):
    sim, calls = simulator
    monkeypatch.setattr(forward, "iceberg_root_unavailable_reason", lambda smiles, root:
        "iceberg_empty_author_root" if smiles == AUTHOR_EMPTY_ROOT_SMILES else None)
    good = request(smiles="O=N(=O)N")
    bad = request(candidate_key="public-unsupported", smiles=AUTHOR_EMPTY_ROOT_SMILES)
    result = sim.predict_batch([bad, good, bad])
    assert [p.available for p in result] == [False, True, False]
    assert result[0].reason == result[2].reason == "iceberg_empty_author_root"
    assert result[0].mz.size == result[2].intensity.size == 0
    assert len(calls) == 1 and calls[0] == [good]
    assert calls[0][0].smiles == "O=N(=O)N"  # No replacement by author-canonical text.
    assert not (sim.cache_dir / (sim._key(bad) + ".npz")).exists()
    assert sim.input_validation_statistics == {"policy": forward.ICEBERG_ROOT_POLICY,
        "root_checks_computed": 2, "requests_rejected": 2,
        "rejection_reasons": {"iceberg_empty_author_root": 2}}


def test_structural_gate_precedes_old_numeric_cache(simulator, monkeypatch):
    sim, calls = simulator
    bad = request(smiles=AUTHOR_EMPTY_ROOT_SMILES)
    sim._remember(sim._key(bad), sim._prediction([100.], [1.]))
    monkeypatch.setattr(forward, "iceberg_root_unavailable_reason", lambda *args: "iceberg_empty_author_root")
    result = sim.predict_batch([bad])
    assert not result[0].available and not calls


def test_genuine_valid_request_backend_value_error_still_propagates(simulator):
    sim, _ = simulator
    class BrokenPrediction:
        def predict_batch(self, requests):
            raise ValueError("need at least one array to concatenate")
    sim._backend = BrokenPrediction()
    with pytest.raises(ValueError, match="need at least one array"):
        sim.predict_batch([request()])


def test_glacier_does_not_receive_iceberg_root_gate(simulator, monkeypatch):
    sim, calls = simulator
    sim.spec = {**sim.spec, "family": "glacier"}
    def forbidden(*args):
        raise AssertionError("ICEBERG's InChI roundtrip is not GLACIER's raw-Mol path")
    monkeypatch.setattr(forward, "iceberg_root_unavailable_reason", forbidden)
    result = sim.predict_batch([request(smiles=AUTHOR_EMPTY_ROOT_SMILES)])
    assert result[0].available and len(calls) == 1
    assert sim.input_validation_statistics["root_checks_computed"] == 0


def test_root_helper_does_not_turn_integrity_or_unexpected_errors_into_unavailable(monkeypatch):
    def source_failure(*args):
        raise ValueError("author SHA mismatch")
    monkeypatch.setattr(forward, "_iceberg_author_chemistry", source_failure)
    with pytest.raises(ValueError, match="author SHA"):
        REAL_ROOT_VALIDATOR("CCO", ".")
    def bad_method(*args):
        raise RuntimeError("unexpected chemistry implementation failure")
    monkeypatch.setattr(forward, "_iceberg_author_chemistry", lambda *args:
        SimpleNamespace(rm_stereo=bad_method))
    with pytest.raises(RuntimeError, match="unexpected chemistry"):
        REAL_ROOT_VALIDATOR("CCO", ".")


def test_numeric_model_fingerprint_matches_original_wrapper(simulator, tmp_path):
    sim, _ = simulator
    old_path = Path(__file__).resolve().parents[1] / "docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py"
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == "c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037"
    spec = importlib.util.spec_from_file_location("_original_stage5_forward_wrapper_test", old_path)
    old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
    old.WEIGHT_ALLOWLIST["test-only"] = sim.spec
    original = old.VerifiedForwardSimulator("test-only", {"gen": tmp_path / "fixture"}, tmp_path)
    assert original.fingerprint == sim.fingerprint
    assert sim.provenance["input_admissibility"]["wrapper_sha256"] == hashlib.sha256(Path(forward.__file__).read_bytes()).hexdigest()


@pytest.fixture
def real_author_source():
    research = os.getenv("CASMI26_FORWARD_RESEARCH")
    if not research:
        pytest.skip("Exact author chemistry requires an explicit local research source directory")
    return Path(research) / "source/ms-pred-e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6"


def test_real_rdkit_readable_public_structure_has_empty_author_root(real_author_source):
    from rdkit import Chem
    raw = Chem.MolFromSmiles(AUTHOR_EMPTY_ROOT_SMILES)
    assert raw is not None and raw.GetNumAtoms() == 16
    chemistry = forward._iceberg_author_chemistry(str(real_author_source.resolve()))
    author_root = chemistry.smiles_from_inchi(chemistry.inchi_from_smiles(chemistry.rm_stereo(AUTHOR_EMPTY_ROOT_SMILES)))
    assert author_root == "" and Chem.MolFromSmiles(author_root).GetNumAtoms() == 0
    with pytest.raises(ValueError, match="need at least one array"):
        np.vstack([])  # Exact failure reached by the old author's zero-node featurizer.
    assert REAL_ROOT_VALIDATOR(AUTHOR_EMPTY_ROOT_SMILES, real_author_source) == "iceberg_empty_author_root"


@pytest.mark.parametrize("smiles", ["CCO", "[H+]", "[N+](C)(C)(C)C", "O=N(=O)N"])
def test_real_author_valid_roots_are_not_reclassified(real_author_source, smiles):
    assert REAL_ROOT_VALIDATOR(smiles, real_author_source) is None
