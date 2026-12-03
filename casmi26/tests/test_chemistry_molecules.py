import ast
from pathlib import Path
import hashlib
import os

import pytest
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.chemistry.mol_utils import (
    OFFICIAL_NOTEBOOK_SHA256, build_molecule_mapping, enumerator_settings,
    normalize_smiles, normalize_unique_molecules, smiles_to_tautomer_inchikey14,
)


@pytest.mark.parametrize("a,b", [
    ("CC(=O)C", "C=C(O)C"),
    ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),
    ("C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"),
])
def test_metric_equivalent_structures(a, b):
    assert smiles_to_tautomer_inchikey14(a) == smiles_to_tautomer_inchikey14(b)


@pytest.mark.parametrize("bad", [None, float("nan"), "", " ", "not a molecule", "C(C", 123])
def test_invalid_inputs_do_not_gain_keys(bad):
    record = normalize_smiles(bad)
    assert record.normalization_status == "invalid"
    assert record.tautomer_inchikey14 is None


def test_mass_is_derived_from_structure_not_tautomer_spelling():
    assert normalize_smiles("CC(=O)C").exact_neutral_mass == pytest.approx(58.041864812, abs=1e-9)
    assert normalize_smiles("C=C(O)C").exact_neutral_mass == normalize_smiles("CC(=O)C").exact_neutral_mass
    assert normalize_smiles("[NH4+]").exact_neutral_mass is None
    assert normalize_smiles("[NH4+]").formal_charge == 1


def test_default_enumerator_limits_are_not_customized():
    settings = enumerator_settings()
    assert settings["rdkit_version"] == "2026.03.3"
    assert settings["max_tautomers"] == 1000
    assert settings["max_transforms"] == 1000
    assert settings["remove_stereo_before_enumeration"]


def test_deduplicated_mapping_and_parquet(tmp_path):
    import polars as pl

    output = tmp_path / "mapping.parquet"
    frame = build_molecule_mapping(["CCO", "CCO", "C=C(O)C", "bad", None], output, workers=1, timeout_seconds=None)
    assert frame.height == 4
    assert pl.read_parquet(output).equals(frame)
    assert frame.filter(pl.col("normalized_smiles") == "CCO")["normalization_status"].item() == "ok"
    train = tmp_path / "train.parquet"
    pl.DataFrame({"normalized_smiles": ["CCO", "CCO", "CCN"]}).write_parquet(train)
    assert normalize_unique_molecules(train, tmp_path / "unique.parquet", workers=1).height == 2


def test_multiprocessing_preserves_results():
    inputs = ["CCO", "CC(=O)C", "bad"]
    a = build_molecule_mapping(inputs, workers=1, timeout_seconds=None)
    b = build_molecule_mapping(inputs, workers=2, timeout_seconds=30)
    assert a.equals(b)


def test_slow_worker_is_terminated_instead_of_assigning_key():
    frame = build_molecule_mapping(["CCO"], workers=1, timeout_seconds=0.001)
    assert frame["normalization_status"].item() == "timeout"
    assert frame["tautomer_inchikey14"].item() is None


def test_official_v14_canonicalizer_conformance():
    """Optional integration with the actual public notebook, never vendored.

    Only the reviewed canonicalization function is compiled, not notebook shell
    cells or installation code. SHA pin ensures that a changed reference is not
    silently compared as if it were v14.
    """
    import json

    path = Path(os.environ.get("CASMI_OFFICIAL_METRIC_NOTEBOOK", "/tmp/casmi26-official-metric-v14.ipynb"))
    if not path.exists():
        pytest.skip("Official notebook snapshot unavailable; fetch API v14 for external conformance")
    source = path.read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == OFFICIAL_NOTEBOOK_SHA256
    notebook = json.loads(source)
    code = "\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"]
                     for c in notebook["cells"] if c["cell_type"] == "code")
    parsed = ast.parse(code)
    function = next(n for n in parsed.body if isinstance(n, ast.FunctionDef)
                    and n.name == "canonicalize_smiles_to_ik14")
    namespace = {"Chem": Chem, "_tautomer_canonicalizer": rdMolStandardize.TautomerEnumerator()}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    official = namespace["canonicalize_smiles_to_ik14"]
    for smiles in ["CCO", "CC(=O)C", "C=C(O)C", "[NH4+]", "c1ccccc1", "C[C@H](N)C(=O)O",
                   "C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1", "bad", None]:
        assert smiles_to_tautomer_inchikey14(smiles) == official(smiles)
