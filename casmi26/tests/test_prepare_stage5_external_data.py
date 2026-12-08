"""Real text-to-Parquet-to-readonly-index acquisition boundaries."""
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import numpy as np

from src.retrieval.stage4_catalog import OnceSHA256Verifier
from src.retrieval.stage5_external_data import file_sha256
from src.retrieval.stage5_spectral_library import from_descriptors


def _script():
    path = Path(__file__).parents[1] / "scripts" / "prepare_stage5_external_data.py"
    spec = importlib.util.spec_from_file_location("authored_stage5_data_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(accession, license):
    return (f"ACCESSION: {accession}\nAUTHORS: Authored Fixture\nLICENSE: {license}\n"
            "AC$INSTRUMENT: Example QTOF\nCH$SMILES: CC(=O)Oc1ccccc1C(=O)O\n"
            "AC$MASS_SPECTROMETRY: MS_TYPE MS2\nAC$MASS_SPECTROMETRY: ION_MODE POSITIVE\n"
            "AC$MASS_SPECTROMETRY: COLLISION_ENERGY 20 eV\n"
            "MS$FOCUSED_ION: PRECURSOR_M/Z 181.0495\nMS$FOCUSED_ION: PRECURSOR_TYPE [M+H]+\n"
            "PK$PEAK: m/z int. rel.int.\n  100 20 999\n  120 10 500\n//\n").encode()


def test_ccby_records_complete_real_index_and_noncolliding_virtual_library(tmp_path):
    module = _script()
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        for name, data in (("source/record01.txt", _record("FIXTURE01", "CC BY 4.0")),
                           ("source/record02.txt", _record("FIXTURE02", "CC BY-SA 4.0")),
                           ("source/README.txt", b"Readme: not a spectrum\n")):
            info = tarfile.TarInfo(name); info.size = len(data)
            handle.addfile(info, BytesIO(data))
    filtered = tmp_path / "filtered"
    report = module.massbank_filter(SimpleNamespace(archive=archive, sha256=file_sha256(archive),
                                                    release="authored-fixture", output=filtered))
    assert report["counts"]["records_seen"] == 2
    assert report["counts"]["license_unknown_or_not_ccby_cc0"] == 1
    assert report["counts"]["nonrecord_text_files"] == 1
    chemistry = tmp_path / "chemistry"
    chemistry_report = module.prepare_massbank(SimpleNamespace(accepted=filtered / "accepted-records.jsonl",
        sha256=report["accepted_records_sha256"], output=chemistry, workers=2))
    assert chemistry_report["counts"]["indexed_input_rows"] == 1
    index = tmp_path / "index"
    index_report = module.build_massbank_index(SimpleNamespace(spectra=chemistry / "massbank_spectra.parquet",
        chemistry_receipt=chemistry / "massbank_chemistry_receipt.json",
        filter_receipt=filtered / "massbank_filter_receipt.json", output=index))
    assert index_report["indexed_spectra"] == 1
    from src.retrieval.spectral_library import SpectrumLibrary
    base = SpectrumLibrary(index)
    wrapper = from_descriptors(base, [index_report["descriptor"]], verifier=OnceSHA256Verifier())
    assert wrapper.metadata["row_id"].to_list() == [0, 1]
    identity = wrapper.metadata["tautomer_inchikey14"][0]
    assert not wrapper.mask_for_view([0], [identity]).any()
    assert wrapper.prepare_reference_mask([0]).tolist() == [True, True]
    assert np.array_equal(wrapper._reference(1)[0], np.array([100., 120.], dtype=np.float32))


def test_unrelated_massbank_input_cannot_reuse_filtered_receipt(tmp_path):
    import pytest
    module = _script()
    path = tmp_path / "changed.tar.gz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive SHA mismatch"):
        module.massbank_filter(SimpleNamespace(archive=path, sha256="0" * 64, release="fixture", output=tmp_path / "out"))
