"""Literal official identity conformance on public and author-created molecules.

No competition data examples are embedded. Poly-ketones below are generated
from a simple author-written SMILES pattern to exercise both default RDKit caps.
"""

import ast
import hashlib
import json
import os
from pathlib import Path

import pytest
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.chemistry import official_identity
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.evaluation.metrics import SubmissionValidationError, compute_mrr_at_25, deduplicate_candidates
from src.inference.submission import validate_submission


def _literal_reference(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            canonical_mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
            return Chem.MolToInchiKey(canonical_mol)[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


@pytest.mark.parametrize("smiles", [
    "CCO", "C=C(O)C", "CC(=O)C", "[NH4+]", "[Na+].[Cl-]", "c1ccccc1",
    "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CCO ethanol",
    "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1", "bad", "", " ", None, [], 123,
])
def test_exact_official_operation_semantics(smiles):
    assert canonicalize_smiles_to_ik14(smiles) == _literal_reference(smiles)


@pytest.mark.parametrize("units,expected_status", [(6, "MaxTransformsReached"), (10, "MaxTautomersReached")])
def test_author_created_poly_ketones_use_unchanged_default_caps(units, expected_status):
    smiles = "CC(=O)" * units + "C"
    enum = rdMolStandardize.TautomerEnumerator()
    assert enum.GetMaxTautomers() == enum.GetMaxTransforms() == 1000
    with rdBase.BlockLogs():
        enumeration = enum.Enumerate(Chem.MolFromSmiles(smiles))
    assert str(enumeration.status) == expected_status
    assert canonicalize_smiles_to_ik14(smiles) == _literal_reference(smiles)
    # Serialization is the scoring boundary. Recheck an author-created enol
    # spelling directly rather than assuming any previous key survives a cap.
    enol = "C=C(O)" + "CC(=O)" * (units - 1) + "C"
    assert canonicalize_smiles_to_ik14(enol) == _literal_reference(enol)


def test_version_is_checked_even_after_a_cached_success(monkeypatch):
    assert canonicalize_smiles_to_ik14("CCO") == "LFQSCWFLJHTTHZ"
    monkeypatch.setattr(official_identity.rdkit, "__version__", "2025.09.1")
    with pytest.raises(RuntimeError, match="2026.03.3"):
        canonicalize_smiles_to_ik14("CCO")


def test_metric_and_submission_boundary_ignore_stored_stage1_key_implementations(monkeypatch):
    import src.chemistry.mol_utils as stage1

    def wrong_boundary(*args, **kwargs):
        raise AssertionError("Stage 1 normalization is not the official submission identity boundary")

    monkeypatch.setattr(stage1, "normalize_smiles", wrong_boundary)
    monkeypatch.setattr(stage1, "smiles_to_tautomer_inchikey14", wrong_boundary)
    predictions = [{"molecule_id": "m", "smiles": "CCN;CC(=O)C"}]
    truth = [{"molecule_id": "m", "smiles": "C=C(O)C"}]
    assert compute_mrr_at_25(predictions, truth)["mrr_at_25"] == 0.5
    assert deduplicate_candidates(["C=C(O)C", "CC(=O)C", "CCO"]) == ["C=C(O)C", "CCO"]
    assert validate_submission(predictions, ["m"])["all_passed"]
    with pytest.raises(SubmissionValidationError, match="unique_canonical_candidates"):
        validate_submission([{"molecule_id": "m", "smiles": "C=C(O)C;CC(=O)C"}], ["m"])


def test_empty_molecule_key_is_never_treated_as_a_valid_answer():
    assert not canonicalize_smiles_to_ik14("")
    with pytest.raises(SubmissionValidationError, match="Unparseable ground truth"):
        compute_mrr_at_25([{"molecule_id": "m", "smiles": "CCO"}], [{"molecule_id": "m", "smiles": ""}])


def test_actual_official_notebook_ast_conformance():
    """Compile only the reviewed canonicalizer from the SHA-pinned public asset.

    No install commands, notebook execution, or data-dependent code is run.
    This external comparison is optional when the public snapshot is absent.
    """
    configured = os.environ.get("CASMI_OFFICIAL_METRIC_NOTEBOOK")
    candidates = [Path(configured)] if configured else [
        Path("/tmp/casmi26-metric/casmi-mean-reciprocal-rank.ipynb"),
        Path("/tmp/casmi26-official-metric-v14.ipynb"),
    ]
    path = next((path for path in candidates if path.is_file()), None)
    if path is None:
        pytest.skip("Public metric-v14 notebook snapshot unavailable for external AST conformance")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == official_identity.OFFICIAL_NOTEBOOK_SHA256
    notebook = json.loads(raw)
    code = "\n".join("".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
                     for cell in notebook["cells"] if cell["cell_type"] == "code")
    function = next(node for node in ast.parse(code).body
                    if isinstance(node, ast.FunctionDef) and node.name == "canonicalize_smiles_to_ik14")
    namespace = {"Chem": Chem, "_tautomer_canonicalizer": rdMolStandardize.TautomerEnumerator()}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    external = namespace["canonicalize_smiles_to_ik14"]
    fixtures = ["CCO", "C=C(O)C", "CC(=O)C", "[NH4+]", "[Na+].[Cl-]",
                "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1", "bad", "", None,
                "CC(=O)" * 6 + "C", "CC(=O)" * 10 + "C",
                "C=C(O)" + "CC(=O)" * 9 + "C"]
    for smiles in fixtures:
        with rdBase.BlockLogs():
            expected = external(smiles)
        assert canonicalize_smiles_to_ik14(smiles) == expected
