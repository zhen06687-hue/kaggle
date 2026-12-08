"""Distinct factual priors, fail-closed provenance, and real chemistry isolation."""
import hashlib
from io import StringIO
import json
import math
import sqlite3

import pytest

from src.retrieval.stage5_external_data import (
    ReviewedInput, collect_pubchem_pmid_counts, file_sha256, gnps_record_decision,
    iter_massbank_records, massbank_record_decision, validate_esearch_selection,
    write_identity_pubchem_priors, prepare_structure_rows,
)


def _counts_source(tmp_path, text="1\t101\t1\n1\t101\t2\n1\t102\t4\n2\t101\t1\n2\t103\t3\n"):
    path = tmp_path / "CID-PMID.tsv"
    path.write_text(text)
    return ReviewedInput(str(path), file_sha256(path), "pubchem",
                         "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-PMID.gz",
                         "PubChem-public-counts", "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882",
                         "Marie Killian 2026-10-14: per-compound counts permitted", True)


def test_same_publication_link_types_and_alias_cids_do_not_inflate_prior(tmp_path):
    source = _counts_source(tmp_path)
    db = tmp_path / "counts.sqlite"
    result = collect_pubchem_pmid_counts(source, db, commit_every=2)
    assert result["distinct_cid_pmid_pairs"] == 4
    assert result["cids_with_publications"] == 2
    out = tmp_path / "priors.tsv"
    summary = write_identity_pubchem_priors(db, [(1, "A" * 14), (2, "A" * 14), (3, "B" * 14)], out)
    lines = out.read_text().splitlines()
    assert summary["rows"] == 2
    assert lines[1].split("\t")[:2] == ["A" * 14, "3"]
    assert float(lines[1].split("\t")[2]) == pytest.approx(math.log1p(3))
    assert lines[2].split("\t")[1:] == ["0", "0"]
    assert collect_pubchem_pmid_counts(source, db) == result


def test_snapshot_or_selection_changes_cannot_reuse_count_cache(tmp_path):
    source = _counts_source(tmp_path)
    db = tmp_path / "counts.sqlite"
    collect_pubchem_pmid_counts(source, db, selected_cids=[1])
    with pytest.raises(ValueError, match="different snapshot or CID selection"):
        collect_pubchem_pmid_counts(source, db, selected_cids=[2])


def test_incomplete_bad_rows_never_export_success_priors(tmp_path):
    source = _counts_source(tmp_path, "1\t101\t1\ninvalid\n")
    db = tmp_path / "counts.sqlite"
    with pytest.raises(ValueError, match="CID-PMID rows"):
        collect_pubchem_pmid_counts(source, db, commit_every=1)
    with pytest.raises(ValueError, match="incomplete"):
        write_identity_pubchem_priors(db, [(1, "A" * 14)], tmp_path / "out.tsv")


def test_ambiguous_cid_to_identity_rejected(tmp_path):
    source = _counts_source(tmp_path)
    db = tmp_path / "counts.sqlite"
    collect_pubchem_pmid_counts(source, db)
    with pytest.raises(ValueError, match="two official identities"):
        write_identity_pubchem_priors(db, [(1, "A" * 14), (1, "B" * 14)], tmp_path / "out.tsv")


@pytest.mark.parametrize("source_name,license_id,structures,whitelist", [
    ("hmdb", "CC-BY-4.0", False, None),
    ("pubchem", "CC-BY-NC-4.0", False, None),
    ("pubchem", "PubChem-public-counts", True, None),
    ("pubchem", "CC-BY-4.0", True, None),
])
def test_reachable_or_relabelled_data_not_permission(tmp_path, source_name, license_id, structures, whitelist):
    old = _counts_source(tmp_path)
    source = ReviewedInput(old.path, old.sha256, source_name, old.source_url, license_id,
                           old.license_url, old.review_reference, True, whitelist)
    with pytest.raises(ValueError):
        source.validate(structures=structures)


def test_query_translation_has_to_preserve_meaning():
    good = {"esearchresult": {"count": "12", "querytranslation":
        '"Google Patents"[SourceName] AND 140:1200[MonoisotopicMass] AND 0[TotalFormalCharge] AND 1[CovalentUnitCount]'}}
    assert validate_esearch_selection(good) == 12
    good["esearchresult"]["querytranslation"] += " AND 0[All Fields]"
    with pytest.raises(ValueError):
        validate_esearch_selection(good)


def _massbank_text(license="CC BY 4.0", comment="Primary acquisition"):
    return ("ACCESSION: TEST0001\nAUTHORS: Fixture Author\nLICENSE: " + license + "\n"
            "AC$INSTRUMENT: Example MS\nCH$SMILES: CC(=O)Oc1ccccc1C(=O)O\n"
            "AC$MASS_SPECTROMETRY: MS_TYPE MS2\nAC$MASS_SPECTROMETRY: ION_MODE NEGATIVE\n"
            "COMMENT: " + comment + "\nPK$PEAK: m/z int. rel.int.\n  100 20 999\n//\n")


def test_massbank_ccby_primary_record_and_negative_mode_eligible():
    record = next(iter_massbank_records(StringIO(_massbank_text())))
    assert record["peaks"] == [(100., 20.)]
    assert massbank_record_decision(record)[0] is True


@pytest.mark.parametrize("license,comment", [
    ("CC BY-SA 4.0", "Primary acquisition"),
    ("CC BY-NC 4.0", "Primary acquisition"),
    ("CC BY 4.0", "Imported NIST23 record"),
    ("CC BY 4.0", "Simulated spectrum"),
])
def test_massbank_per_record_license_and_measurement_source_filter(license, comment):
    record = next(iter_massbank_records(StringIO(_massbank_text(license, comment))))
    assert massbank_record_decision(record)[0] is False


def test_massbank_truncation_is_error():
    with pytest.raises(ValueError, match="Truncated"):
        list(iter_massbank_records(StringIO(_massbank_text().replace("//\n", ""))))


def test_gnps_requires_exact_reviewed_original_record():
    record = {"spectrum_id": "fixture", "library_membership": "GNPS-LIBRARY", "peaks_json": "[[100,10]]"}
    assert gnps_record_decision(record, {})[0] is False
    digest = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    review = {"fixture": {"record_sha256": digest, "original_experimental_measurement": True,
                          "nist_or_proprietary_derived": False, "original_source_url": "https://example.org/fixture-study",
                          "license_id": "CC-BY-4.0", "review_reference": "authored fixture"}}
    assert gnps_record_decision(record, review)[0] is True
    record["library_membership"] = "NIST"
    assert gnps_record_decision(record, review)[0] is False


def test_parallel_chemistry_preserves_order_and_uses_official_identity():
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    rows = [(1, "CC(=O)Oc1ccccc1C(=O)O"), (2, "CCO"),
            (3, "Cn1c(=O)c2c(ncn2C)n(C)c1=O")]
    result = list(prepare_structure_rows(rows, workers=2, chunksize=1))
    assert [None if value is None else value["cid"] for value in result] == [1, None, 3]
    for value in result:
        if value is not None:
            assert 140 <= value["mass"] <= 1200
            assert value["tautomer_inchikey14"] == canonicalize_smiles_to_ik14(value["smiles"])
