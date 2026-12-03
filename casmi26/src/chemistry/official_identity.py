"""Literal CASMI metric-v14 identity for the final serialized SMILES.

This boundary deliberately calls RDKit's default ``Canonicalize`` directly.
Do not substitute a cached Stage 1 structure key, pre-normalize the input, tune
enumeration limits, or replace Canonicalize with Enumerate/PickCanonical. The
official bounded enumeration can depend on the submitted representation.
"""

from __future__ import annotations

from functools import lru_cache

import rdkit
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize


EXPECTED_RDKIT_VERSION = "2026.03.3"
OFFICIAL_METRIC_VERSION = 14
OFFICIAL_METRIC_URL = "https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank"
OFFICIAL_NOTEBOOK_SHA256 = "bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd"


def assert_rdkit_version() -> None:
    if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        raise RuntimeError(
            f"RDKit {EXPECTED_RDKIT_VERSION} is required for official scoring identity; "
            f"found {rdkit.__version__}. Install rdkit==2026.3.3."
        )


@lru_cache(maxsize=500_000)
def _canonicalize_cached(smiles: str) -> str | None:
    try:
        # Log suppression changes diagnostics only. The molecule operations and
        # their order match the public metric's canonicalize_smiles_to_ik14.
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            canonical_mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
            inchikey = Chem.MolToInchiKey(canonical_mol)
            return inchikey[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def canonicalize_smiles_to_ik14(smiles) -> str | None:
    """Official key for this exact string, or a falsy value when it has no key.

    Non-string inputs and parse failures return None. The official operation
    yields an empty string for an empty RDKit molecule; callers must therefore
    test key truthiness rather than only ``key is not None``. The version check
    runs even on cache hits so a changed runtime can never reuse a stale key.
    """
    assert_rdkit_version()
    if not isinstance(smiles, str):
        return None
    return _canonicalize_cached(smiles)
