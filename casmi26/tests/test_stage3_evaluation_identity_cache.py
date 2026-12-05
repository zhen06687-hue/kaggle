"""Verified CV identity reuse preserves literal candidates and blacklist rules."""
import json
import shutil

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.data.stage3_identity_cache import build_identity_cache, load_identity_cache
from src.pipeline import stage3_evaluation as evaluation
from src.utils.artifacts import sha256_file

KNOWN = ("CCO", "C=C(O)C", "CC(C)=O", "CCO.O", "C=C(O[2H])C",
         "C[C@H](O)C(=O)O", "c1ccccc1")
UNKNOWN = "CCN"


def _mass(smiles):
    return float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))


def _observed(smiles):
    return [{"precursor_mz": _mass(smiles) + 1.007276452, "adduct": "[M+H]+",
             "ionization_mode": "positive", "ms2_mzs": [20., 30.],
             "ms2_normalized_intensities": [.3, 1.], "collision_energy_ev": [10.]}]


@pytest.fixture(scope="module")
def verified_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("evaluation_identity")
    metadata, cache = root / "metadata.parquet", root / "identity_cache"
    pl.DataFrame({"normalized_smiles": list(KNOWN),
                  "tautomer_inchikey14": [evaluation.canonicalize_smiles_to_ik14(s) for s in KNOWN]}).write_parquet(metadata)
    build_identity_cache(metadata, cache, workers=1, batch_size=2)
    return metadata, cache


def _adapter(verified_files):
    metadata, cache = verified_files
    return evaluation.VerifiedEvaluationIdentityCache(cache, metadata)


def _fold(path, structures, *, class3=False):
    path.mkdir()
    key = evaluation.canonicalize_smiles_to_ik14("c1ccccc1")
    pl.DataFrame({"normalized_smiles": list(structures),
                  "exact_neutral_mass": [_mass(s) + (.002 if "@" in s else 0.) for s in structures]}).write_parquet(path / "candidate_structures.parquet")
    pl.DataFrame({"tautomer_inchikey14": [key] if class3 else []},
                 schema={"tautomer_inchikey14": pl.String}).write_parquet(path / "forbidden_candidate_keys.parquet")
    pl.DataFrame({"normalized_smiles": ["c1ccccc1"], "tautomer_inchikey14": [key],
                  "novelty_class": [3 if class3 else 2], "molecule_id": ["q"]}).write_parquet(path / "ground_truth.parquet")
    return path


def test_verified_exact_lookup_avoids_canonicalize_and_keeps_candidate_attributes(verified_files, monkeypatch):
    baseline = [evaluation.candidate_from_smiles(s, np_likeness=.3, source_flags=5) for s in (*KNOWN, UNKNOWN)]
    adapter = _adapter(verified_files)
    literal, calls = evaluation.canonicalize_smiles_to_ik14, []
    def counted(smiles):
        assert smiles not in KNOWN, "An exact verified input must not be canonicalized again"
        calls.append(smiles)
        return literal(smiles)
    monkeypatch.setattr(evaluation, "canonicalize_smiles_to_ik14", counted)
    actual = [evaluation.candidate_from_smiles(s, np_likeness=.3, source_flags=5,
                                               identity_cache=adapter) for s in (*KNOWN, UNKNOWN)]
    assert actual == baseline
    assert calls == [UNKNOWN]
    with pytest.raises(TypeError):
        adapter._keys["CCO"] = "SPOOFEDKEYXXXX"
    report = adapter.report()
    assert report["hits"] == len(KNOWN) and report["misses"] == 1
    assert report["identity_cache_manifest_sha256"] == sha256_file(verified_files[1] / "manifest.json")
    assert report["reused_attributes"] == ["official_key"]
    assert not report["learned_features_cached"] and not report["fold_roles_used"]


def test_isotopic_tautomer_regression_uses_original_formula_and_explicit_row_mass(verified_files):
    smiles = "C=C(O[2H])C"
    raw = load_identity_cache(verified_files[1], verified_files[0])[smiles]
    original = evaluation.candidate_from_smiles(smiles)
    assert original.formula == "C3H6O" and raw["formula"] == "C3H7O"
    assert raw["exact_mass"] != original.exact_mass
    adapter = _adapter(verified_files)
    assert evaluation.candidate_from_smiles(smiles, identity_cache=adapter) == original
    explicit = evaluation.candidate_from_smiles(smiles, mass=123.456, identity_cache=adapter)
    assert explicit.exact_mass == 123.456 and explicit.formula == original.formula
    assert explicit.smiles == smiles and explicit.key == original.key


class _Retriever:
    provenance = {"excluded_training_folds": [0]}
    def score(self, observed, candidates):
        return np.asarray([[.2, .3] for _ in candidates]).reshape((-1, 2))


def test_catalogue_features_and_class3_generated_prediction_policy_are_identical(tmp_path, verified_files):
    metadata, _ = verified_files
    folder = _fold(tmp_path / "fold_0", (*KNOWN, UNKNOWN), class3=True)
    baseline = evaluation.OriginalCandidateCatalogue(folder / "candidate_structures.parquet")
    adapter = _adapter(verified_files)
    cached = evaluation.OriginalCandidateCatalogue(folder / "candidate_structures.parquet", identity_cache=adapter)
    assert cached.candidates == baseline.candidates and cached.keys == baseline.keys
    assert np.array_equal(cached.masses, baseline.masses)
    assert next(c for c in cached.candidates if "@" in c.smiles).exact_mass == _mass(KNOWN[5]) + .002
    plain_policy = evaluation.FoldCandidatePolicy(folder, metadata_path=metadata)
    cached_policy = evaluation.FoldCandidatePolicy(folder, metadata_path=metadata, identity_cache=adapter)
    assert cached_policy.forbidden == plain_policy.forbidden and cached_policy.audit == plain_policy.audit
    # Independent products remain predictions even if a database identity is blocked.
    def stage2(observed):
        return [{"smiles": "c1ccccc1", "fused_score": .8,
                 "candidate_origin": "generated_from_allowed_reference_parent"},
                {"smiles": UNKNOWN, "fused_score": .1,
                 "candidate_origin": "generated_from_allowed_reference_parent"}]
    for smiles in ("C=C(O)C", "CCO.O", "C=C(O[2H])C", "c1ccccc1", UNKNOWN):
        observed = _observed(smiles)
        plain = evaluation.collect_query_features(observed, baseline, plain_policy, _Retriever(), stage2_predictor=stage2)
        reused = evaluation.collect_query_features(observed, cached, cached_policy, _Retriever(),
                                                    stage2_predictor=stage2, identity_cache=adapter)
        assert reused == plain
        if smiles != "c1ccccc1":
            assert any(row["database_candidate"] for row in reused["candidates"])
    benzene = evaluation.candidate_from_smiles("c1ccccc1", identity_cache=adapter)
    assert not cached_policy.permits(benzene)
    spoof = evaluation.Candidate("c1ccccc1", evaluation.canonicalize_smiles_to_ik14("CCO"), _mass("c1ccccc1"), "C6H6")
    with pytest.raises(ValueError, match="serialized official identity"):
        cached_policy.permits(spoof)
    assert adapter.report()["hits"] > len(KNOWN) and adapter.report()["misses"] > 0


def test_expanded_stored_key_corruption_remains_rejected(tmp_path, verified_files):
    folder = _fold(tmp_path / "fold_0", ["CCO"])
    adapter = _adapter(verified_files)
    originals = evaluation.OriginalCandidateCatalogue(folder / "candidate_structures.parquet", identity_cache=adapter)
    policy = evaluation.FoldCandidatePolicy(folder, identity_cache=adapter)
    class Database:
        masses, np_likeness, source_flags = [_mass(UNKNOWN)], [.4], [3]
        keys = [evaluation.canonicalize_smiles_to_ik14(UNKNOWN)]
        def search_mass(self, mass, ppm): return [0]
        def smiles(self, index): return UNKNOWN
    database = Database()
    args = (_observed(UNKNOWN), originals, policy)
    expected = evaluation.database_candidates(*args, expanded_database=database)
    assert evaluation.database_candidates(*args, expanded_database=database, identity_cache=adapter) == expected
    database.keys = [evaluation.canonicalize_smiles_to_ik14("CCO")]
    with pytest.raises(ValueError, match="Expanded DB key"):
        evaluation.database_candidates(*args, expanded_database=database, identity_cache=adapter)


@pytest.mark.parametrize("field,value", [("identity_method", "wrong"), ("rdkit_version", "wrong"),
                                         ("cache_implementation_sha256", "0" * 64)])
def test_adapter_rejects_manifest_binding_changes(tmp_path, verified_files, field, value):
    cache = tmp_path / "changed_cache"
    shutil.copytree(verified_files[1], cache)
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, field: value}))
    with pytest.raises(ValueError, match="method/source/RDKit"):
        evaluation.VerifiedEvaluationIdentityCache(cache, verified_files[0])


def test_adapter_rejects_changed_output_metadata_and_runtime_rdkit(tmp_path, verified_files, monkeypatch):
    cache = tmp_path / "changed_cache"
    shutil.copytree(verified_files[1], cache)
    with (cache / "identities.parquet").open("ab") as output:
        output.write(b"tampered")
    with pytest.raises(ValueError, match="output hash"):
        evaluation.VerifiedEvaluationIdentityCache(cache, verified_files[0])
    changed_metadata = tmp_path / "changed.parquet"
    pl.DataFrame({"normalized_smiles": ["CCO"]}).write_parquet(changed_metadata)
    with pytest.raises(ValueError, match="metadata provenance"):
        evaluation.VerifiedEvaluationIdentityCache(verified_files[1], changed_metadata)
    adapter = _adapter(verified_files)
    import rdkit
    monkeypatch.setattr(rdkit, "__version__", "changed")
    with pytest.raises(RuntimeError, match="required for official scoring"):
        adapter.official_key("CCO")
    with pytest.raises(RuntimeError, match="required for official scoring"):
        evaluation.VerifiedEvaluationIdentityCache(verified_files[1], verified_files[0])


def test_bare_maps_cannot_bypass_verification(tmp_path):
    with pytest.raises(TypeError, match="verified evaluation identity cache"):
        evaluation.candidate_from_smiles("CCO", identity_cache={"CCO": "FAKE"})
    with pytest.raises(TypeError, match="verified evaluation identity cache"):
        evaluation.OriginalCandidateCatalogue(tmp_path / "unused", identity_cache={})
    with pytest.raises(TypeError, match="verified evaluation identity cache"):
        evaluation.FoldCandidatePolicy(tmp_path / "unused", identity_cache={})
    with pytest.raises(TypeError, match="verified evaluation identity cache"):
        evaluation.database_candidates([], None, None, identity_cache={})


def test_runner_reuses_one_verified_adapter_and_no_manifest_option_keeps_default(tmp_path, verified_files, monkeypatch):
    from scripts import evaluate_stage3 as script
    metadata, cache = verified_files
    cv = tmp_path / "cv"
    cv.mkdir()
    for fold in (0, 1):
        _fold(cv / f"fold_{fold}", ["CCO", "CCO.O"])
    runner = script.EvaluationRunner.__new__(script.EvaluationRunner)
    runner.base, runner.metadata, runner.cv = tmp_path, metadata, cv
    runner.spec = {"identity_cache": str(cache)}
    runner._originals, runner._validation_keys = {}, {}
    runner.configure_identity_cache()
    adapter = runner.identity_cache
    first = runner.originals(0)
    second = runner.originals(1)
    runner.validation_keys(0)
    assert runner.originals(0) is first and first.candidates == second.candidates
    assert runner.identity_cache is adapter and runner.identity_cache_report()["hits"] >= 5
    assert runner.identity_cache_report()["identity_cache_manifest_sha256"] == sha256_file(cache / "manifest.json")
    def forbidden(*args, **kwargs):
        pytest.fail("No identity-cache option must retain the literal/default path")
    monkeypatch.setattr(script, "VerifiedEvaluationIdentityCache", forbidden)
    runner.spec = {}
    runner.configure_identity_cache()
    assert runner.identity_cache is None and runner.identity_cache_report() is None
