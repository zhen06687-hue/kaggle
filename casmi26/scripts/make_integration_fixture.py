#!/usr/bin/env python3
"""Create 1,000 SYNTHETIC spectra for integration testing, never official EDA."""
from pathlib import Path
import argparse
import sys

import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chemistry.adducts import neutral_mass_to_precursor_mz


def make_fixture(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    examples = []
    for index in range(80):
        smiles = "c1ccccc1" + "C" * (8 + index // 4) + ["O", "N", "F", "Cl"][index % 4]
        mol = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(mol)
        mass = Descriptors.ExactMolWt(mol)
        base_lib = "enveda-np-examples" if index < 20 else "enveda-180"
        for spectrum in range(10 + (5 if index < 40 else 0)):
            lib = base_lib if spectrum < 10 else "gnps"
            adduct = "[M+H]+" if spectrum % 2 == 0 else "[M-H]-"
            precursor = neutral_mass_to_precursor_mz(mass, adduct)
            row = {
                "ingest_lib": lib, "normalized_smiles": smiles, "inchikey": key,
                "inchikey14": key[:14], "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
                "ionization_mode": "positive" if spectrum % 2 == 0 else "negative",
                "instrument_type": "timsTOF" if lib == base_lib else "Orbitrap",
                "adduct": adduct, "adduct_orig": adduct, "precursor_mz": precursor,
                "precursor_error_ppm": 0.0,
                "ms2_mzs": [30 + index * .01 + spectrum * .0001, 65.0 + spectrum * .001, precursor - 18.010564684],
                "ms2_normalized_intensities": [.1, .5, 1.0], "num_peaks": 3,
                "base_peak_intensity": 5000.0, "collision_energy_ev": [20.0 + 10 * (spectrum % 4)],
                "collision_energy_orig": str(20 + 10 * (spectrum % 4)), "collision_energy_orig_units": "eV",
            }
            rows.append(row)
            if index < 8 and spectrum < 3:
                test = {k: v for k, v in row.items() if k in {
                    "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
                    "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
                    "collision_energy_orig", "collision_energy_orig_units"}}
                test.update(molecule_id=f"synthetic-{index}", spectrum_id=f"synthetic-{index}-{spectrum}")
                examples.append(test)
    assert len(rows) == 1000
    pl.DataFrame(rows).write_parquet(output_dir / "train.parquet")
    pl.DataFrame(examples).write_parquet(output_dir / "test.parquet")
    pl.DataFrame({"molecule_id": [f"synthetic-{i}" for i in range(8)],
                  "smiles": [rows[15*i]["normalized_smiles"] for i in range(8)]}).write_csv(output_dir / "sample_submission.csv")
    (output_dir / "SYNTHETIC_FIXTURE.txt").write_text("Generated for pipeline testing. Not competition data.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    make_fixture(parser.parse_args().output_dir)
