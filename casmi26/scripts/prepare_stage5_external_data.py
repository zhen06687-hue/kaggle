#!/usr/bin/env python3
"""Prepare bounded, resumable PubChem inputs and record-filtered MassBank data.

No network access occurs unless ``fetch-properties`` is explicitly selected.
Run on the authorized compute host; this script does not manage that host.
Raw rows/identities, inputs, outputs and receipts must remain private.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
import json
import os
import math
import re
from pathlib import Path
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.stage5_external_data import (
    ReviewedInput, collect_pubchem_pmid_counts, file_sha256, iter_massbank_records,
    massbank_record_decision, prepare_structure_rows, validate_esearch_selection,
    write_identity_pubchem_priors,
)


def _write_receipt(output, document):
    output = Path(output)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.chmod(temporary, 0o600)
    temporary.replace(output)


def _selection(args):
    selection_path, cids_path = Path(args.selection), Path(args.cids)
    selection = json.loads(selection_path.read_text())
    count = validate_esearch_selection(selection)
    cids = [int(x) for x in cids_path.read_text().splitlines()]
    if (count != len(cids) or len(cids) != len(set(cids)) or min(cids, default=0) < 1
            or set(map(str, cids)) != set(selection["esearchresult"]["idlist"])):
        raise ValueError("Complete CID whitelist differs from source-qualified ESearch response")
    # This path is specifically the reviewed Google donation CC-BY source, not
    # an arbitrary aggregate PubChem query assigned the same license.
    translation = selection["esearchresult"]["querytranslation"]
    if '"Google Patents"[SourceName]' not in translation or '"pccompound_pubmed"[Filter]' not in translation:
        raise ValueError("Expected the reviewed Google-Patents AND literature-linked selection")
    return cids


def fetch_properties(args):
    cids = _selection(args)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    binding = {"selection_sha256": file_sha256(args.selection), "cid_list_sha256": file_sha256(args.cids)}
    binding_path = root / "selection_binding.json"
    if binding_path.exists() and json.loads(binding_path.read_text()) != binding:
        raise ValueError("Property cache belongs to a different CID selection")
    _write_receipt(binding_path, binding)
    records = []
    for start in range(0, len(cids), args.batch_size):
        batch = cids[start:start + args.batch_size]
        target = root / f"properties-{start:09d}.csv"
        receipt_path = target.with_suffix(".receipt.json")
        if target.exists() and receipt_path.exists():
            cached = json.loads(receipt_path.read_text())
            if cached["sha256"] != file_sha256(target):
                raise ValueError("Cached PubChem property batch hash mismatch")
        else:
            # Small POST lists avoid URI length limits. No token or third-party
            # client intermediates are involved; CID membership is independently pinned.
            url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/"
                   "ConnectivitySMILES,MonoisotopicMass,MolecularFormula/CSV")
            request = urllib.request.Request(url, data=urllib.parse.urlencode({
                "cid": ",".join(map(str, batch))}).encode(), headers={"User-Agent": "CASMI26-Stage5-provenance/1"})
            response_bytes = None
            for attempt in range(7):
                try:
                    with urllib.request.urlopen(request, timeout=90) as response:
                        response_bytes = response.read(8 * 1024 * 1024 + 1)
                    break
                except urllib.error.HTTPError as error:
                    if error.code not in {429, 500, 502, 503, 504} or attempt == 6:
                        raise
                    time.sleep(min(30, 2 ** attempt))
            if response_bytes is None or len(response_bytes) > 8 * 1024 * 1024:
                raise ValueError("PubChem property response exceeds bounded batch budget")
            parsed = list(csv.DictReader(StringIO(response_bytes.decode())))
            if sorted(int(row["CID"]) for row in parsed) != sorted(batch):
                raise ValueError("PubChem returned missing, duplicate or unexpected CIDs")
            if any(not row.get("ConnectivitySMILES") for row in parsed):
                raise ValueError("PubChem batch lacks the requested structure property")
            temp = target.with_suffix(".partial")
            temp.write_bytes(response_bytes)
            os.chmod(temp, 0o600)
            temp.replace(target)
            cached = {"path": target.name, "rows": len(batch), "sha256": file_sha256(target),
                      "bytes": target.stat().st_size, "source_url": url}
            _write_receipt(receipt_path, cached)
            # Stay under PUG REST 5 req/s; retry throttling applies independently.
            time.sleep(0.35)
        records.append(cached)
        _write_receipt(root / "properties_progress.json", {
            **binding, "status": "complete" if start + len(batch) == len(cids) else "partial",
            "expected_cids": len(cids), "acquired_cids": sum(r["rows"] for r in records), "batches": records})
    return {"status": "complete", "acquired_cids": len(cids), "batches": len(records)}


def prepare_pubchem(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cids = _selection(args)
    root = Path(args.properties)
    progress = json.loads((root / "properties_progress.json").read_text())
    if (progress.get("status") != "complete" or progress["cid_list_sha256"] != file_sha256(args.cids)
            or progress["selection_sha256"] != file_sha256(args.selection)):
        raise ValueError("PubChem source-qualified property acquisition is incomplete or changed")
    wanted = set(cids)
    seen = set()

    def rows():
        for entry in progress["batches"]:
            path = root / entry["path"]
            if file_sha256(path) != entry["sha256"]:
                raise ValueError("Acquired PubChem property snapshot changed")
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    cid = int(row["CID"])
                    if cid not in wanted or cid in seen:
                        raise ValueError("Duplicate/unqualified PubChem CID")
                    seen.add(cid)
                    yield cid, row["ConnectivitySMILES"]

    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Choose a new PubChem chemistry output; preserve the prior snapshot")
    output.mkdir(parents=True, mode=0o700)
    target = output / "pubchem_structures.parquet"
    schema = pa.schema([("cid", pa.int64()), ("tautomer_inchikey14", pa.string()),
                        ("normalized_smiles", pa.string()), ("exact_neutral_mass", pa.float64()),
                        ("molecular_formula", pa.string())])
    counts, buffer = Counter(), []
    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for result in prepare_structure_rows(rows(), workers=args.workers):
            counts["processed"] += 1
            if result is None:
                counts["rejected_chemistry"] += 1
                continue
            counts["accepted_cids_before_ik14_dedup"] += 1
            buffer.append({"cid": result["cid"], "tautomer_inchikey14": result["tautomer_inchikey14"],
                           "normalized_smiles": result["smiles"], "exact_neutral_mass": result["mass"],
                           "molecular_formula": result["formula"]})
            if len(buffer) >= 8192:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema)); buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    if seen != wanted:
        raise ValueError("PubChem completed chemistry did not consume the full qualified whitelist")
    receipt = {"status": "complete", "counts": dict(counts), "workers": args.workers,
               "selection_sha256": file_sha256(args.selection), "cid_list_sha256": file_sha256(args.cids),
               "structures_sha256": file_sha256(target), "structures_bytes": target.stat().st_size,
               "source_flag": "pubchem", "structure_source_license": "CC-BY-4.0 (Google Patents donation)",
               "identity": "official metric Canonicalize IK14 via CandidateChemistry; pinned RDKit2026.03.3",
               "existing_catalogue_modified": False,
               "claim": "literature-linked public patent chemistry; not necessarily natural products"}
    _write_receipt(output / "pubchem_chemistry_receipt.json", receipt)
    _write_receipt(output / "pubchem_candidate_source_spec.json", {
        "name": "pubchem", "path": str(target.resolve()), "sha256": receipt["structures_sha256"],
        "provenance_url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Other/GooglePatents/description.txt",
        "license_id": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_reviewed": True, "training_allowed": True, "redistribution_allowed": True,
        "review_date": "2026-12-07", "smiles_column": "normalized_smiles", "format": "parquet",
        "redistribution_scope": "public", "snapshot_metadata": {
            "selection_sha256": receipt["selection_sha256"], "cid_list_sha256": receipt["cid_list_sha256"],
            "provider_attribution": "Google Patents Research Data by Google, based on IFI CLAIMS Patent Services and OntoChem data",
            "selection": "Google Patents source AND PubMed linked AND 140–1200 monoisotopic Da AND charge zero AND one covalent unit",
            "source_license_description_sha256": "d54f8e1deb3e725944ed0954e7f814584ca7eca45e889b4f17f8966c12abaa0d",
            "transformations": "neutral largest organic parent; uncharged; legal elements; official metric IK14; aliases preserved for PMID union",
            "not_a_pure_natural_product_library": True}})
    return receipt


def massbank_filter(args):
    """Write only eligible raw records, keeping exact author/license metadata."""
    archive = Path(args.archive)
    if file_sha256(archive) != args.sha256:
        raise ValueError("MassBank acquired release archive SHA mismatch")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    counts = Counter()
    # Sequential tar reading never extracts pathnames or links to the filesystem.
    with tarfile.open(archive, "r|*") as handle, (output / "accepted-records.jsonl").open("w") as writer:
        for member in handle:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            if member.size > 4 * 1024 * 1024:
                counts["rejected_oversized_record_file"] += 1
                continue
            stream = handle.extractfile(member)
            # README/configuration .txt files are not spectral records. Read one
            # bounded record file rather than mistaking their colon text for a
            # truncated accession record.
            text = stream.read().decode("utf-8")
            if not text.startswith("ACCESSION: "):
                counts["nonrecord_text_files"] += 1
                continue
            for record in iter_massbank_records(StringIO(text)):
                counts["records_seen"] += 1
                allowed, reason = massbank_record_decision(record)
                counts[reason] += 1
                if allowed:
                    writer.write(json.dumps({"source_member": member.name, "record": record},
                                            ensure_ascii=False, allow_nan=False) + "\n")
    target = output / "accepted-records.jsonl"
    receipt = {"status": "complete", "source_archive_sha256": args.sha256, "release": args.release,
               "counts": dict(counts), "accepted_records_sha256": file_sha256(target),
               "stage2_index_built": False,
               "scope": "individual CC-BY/CC0 primary experimental MS2 records only; not entire MassBank release"}
    _write_receipt(output / "massbank_filter_receipt.json", receipt)
    return receipt


def prepare_massbank(args):
    """Create aligned raw/clean Parquet inputs for the existing Stage 2 writer."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    accepted = Path(args.accepted)
    if file_sha256(accepted) != args.sha256:
        raise ValueError("Filtered MassBank record SHA mismatch")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)

    def records():
        with accepted.open() as stream:
            for line in stream:
                yield json.loads(line)["record"]

    def chemistry_rows():
        for i, record in enumerate(records()):
            if not massbank_record_decision(record)[0]:
                raise ValueError("Accepted MassBank record no longer passes source/license checks")
            yield i + 1, record["CH$SMILES"][0]

    schema = pa.schema([
        ("row_id", pa.int64()), ("is_clean", pa.bool_()), ("tautomer_inchikey14", pa.string()),
        ("normalized_smiles", pa.string()), ("exact_neutral_mass", pa.float64()),
        ("ingest_lib", pa.string()), ("instrument_type", pa.string()), ("adduct", pa.string()),
        ("collision_energy_ev", pa.list_(pa.float64())), ("precursor_mz", pa.float64()),
        ("ionization_mode", pa.string()), ("base_peak_intensity", pa.float64()),
        ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float64())),
    ])
    target = output / "massbank_spectra.parquet"
    counts, buffer = Counter(), []
    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for record, chemistry in zip(records(), prepare_structure_rows(chemistry_rows(), workers=args.workers), strict=True):
            counts["accepted_source_records"] += 1
            if chemistry is None:
                counts["rejected_structure"] += 1
                continue
            focused = dict(x.split(" ", 1) for x in record.get("MS$FOCUSED_ION", []) if " " in x)
            try:
                precursor = float(focused["PRECURSOR_M/Z"])
                peaks = [(float(m), float(p)) for m, p in record["peaks"]]
                if (not math.isfinite(precursor) or precursor <= 0
                        or any(not math.isfinite(m) or not math.isfinite(p) or m <= 0 or p <= 0 for m, p in peaks)):
                    raise ValueError("invalid observed precursor/peaks")
            except (KeyError, ValueError, TypeError):
                counts["rejected_peak_or_precursor"] += 1
                continue
            ms = dict(x.split(" ", 1) for x in record["AC$MASS_SPECTROMETRY"] if " " in x)
            energy_text = ms.get("COLLISION_ENERGY", "")
            energy_match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*eV\s*", energy_text)
            energy = [float(energy_match[1])] if energy_match else None
            maximum = max(p for _, p in peaks)
            row = {"row_id": counts["indexed_input_rows"], "is_clean": True,
                   "tautomer_inchikey14": chemistry["tautomer_inchikey14"],
                   "normalized_smiles": chemistry["smiles"], "exact_neutral_mass": chemistry["mass"],
                   "ingest_lib": "massbank-stage5-record-reviewed-CCBY-CC0",
                   "instrument_type": record["AC$INSTRUMENT"][0], "adduct": focused.get("PRECURSOR_TYPE"),
                   "collision_energy_ev": energy, "precursor_mz": precursor,
                   "ionization_mode": "positive" if ms["ION_MODE"] == "POSITIVE" else "negative",
                   "base_peak_intensity": maximum, "ms2_mzs": [m for m, _ in peaks],
                   "ms2_normalized_intensities": [p / maximum for _, p in peaks]}
            counts["indexed_input_rows"] += 1
            buffer.append(row)
            if len(buffer) >= 8192:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema)); buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    receipt = {"status": "complete", "accepted_records_sha256": args.sha256, "counts": dict(counts),
               "spectra_sha256": file_sha256(target), "spectra_bytes": target.stat().st_size,
               "workers": args.workers, "stage2_index_built": False,
               "fold_mask_policy": "Before retrieval, exclude all validation/class-specific forbidden IK14 reference identities, including these external records."}
    _write_receipt(output / "massbank_chemistry_receipt.json", receipt)
    return receipt


def import_pmid(args):
    reviewed = ReviewedInput(**json.loads(Path(args.review).read_text()))
    selected = [int(x) for x in Path(args.cids).read_text().splitlines()]
    result = collect_pubchem_pmid_counts(reviewed, args.database, selected_cids=selected)
    _write_receipt(str(args.database) + ".receipt.json", result)
    return result


def export_priors(args):
    import pyarrow.parquet as pq

    def identities():
        for batch in pq.ParquetFile(args.structures).iter_batches(columns=["cid", "tautomer_inchikey14"]):
            yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True)

    result = write_identity_pubchem_priors(args.database, identities(), args.output)
    _write_receipt(str(args.output) + ".receipt.json", result)
    return result


def build_massbank_index(args):
    from src.retrieval.index import prepare_library
    spectra = Path(args.spectra)
    chemistry_path, filter_path = Path(args.chemistry_receipt), Path(args.filter_receipt)
    chemistry, filtering = json.loads(chemistry_path.read_text()), json.loads(filter_path.read_text())
    if (chemistry.get("status") != "complete" or filtering.get("status") != "complete"
            or chemistry["spectra_sha256"] != file_sha256(spectra)
            or chemistry["accepted_records_sha256"] != filtering["accepted_records_sha256"]
            or chemistry["counts"].get("indexed_input_rows", 0) < 1):
        raise ValueError("Actual filtered MassBank chemistry/record source receipts disagree")
    output = Path(args.output)
    manifest = prepare_library(spectra, spectra, output, batch_size=8192)
    source = {"source": "massbank", "release": filtering["release"],
              "original_archive_sha256": filtering["source_archive_sha256"],
              "record_filtering_verified": True,
              "record_license_scope": "Explicit CC-BY/CC0 primary experimental MS2 records only",
              "record_filter_counts": filtering["counts"],
              "record_filter_receipt_sha256": file_sha256(filter_path),
              "chemistry_receipt_sha256": file_sha256(chemistry_path),
              "accepted_records_sha256": filtering["accepted_records_sha256"],
              "provenance_url": "https://github.com/MassBank/MassBank-data/releases/tag/" + filtering["release"],
              "identity": "official CASMI metric Canonicalize IK14 / pinned RDKit2026.03.3",
              "fold_policy": "External references must be filtered by every current-view forbidden reference IK14 before scoring"}
    manifest["stage5_external_source"] = source
    for original, name in ((chemistry_path, "source_chemistry_receipt.json"), (filter_path, "source_record_filter_receipt.json")):
        target = output / name
        target.write_bytes(original.read_bytes())
        if not any(x["name"] == name for x in manifest["files"]):
            manifest["files"].append({"name": name, "size_bytes": target.stat().st_size, "sha256": file_sha256(target)})
    _write_receipt(output / "manifest.json", manifest)
    return {"status": "complete", "manifest_sha256": file_sha256(output / "manifest.json"),
            "root": str(output.resolve()), "indexed_spectra": manifest["counts"]["indexed_spectra"],
            "source": source, "descriptor": {"root": str(output.resolve()), "manifest_sha256": file_sha256(output / "manifest.json")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch-properties")
    prepare = sub.add_parser("prepare-pubchem")
    for child in (fetch, prepare):
        child.add_argument("--selection", required=True)
        child.add_argument("--cids", required=True)
        child.add_argument("--output", required=True)
    fetch.add_argument("--batch-size", type=int, default=1000)
    prepare.add_argument("--properties", required=True)
    prepare.add_argument("--workers", type=int, default=20)
    mb = sub.add_parser("filter-massbank")
    for name in ("archive", "sha256", "release", "output"):
        mb.add_argument("--" + name, required=True)
    mb_prepare = sub.add_parser("prepare-massbank")
    for name in ("accepted", "sha256", "output"):
        mb_prepare.add_argument("--" + name, required=True)
    mb_prepare.add_argument("--workers", type=int, default=20)
    pmid = sub.add_parser("import-pmid")
    for name in ("review", "cids", "database"):
        pmid.add_argument("--" + name, required=True)
    priors = sub.add_parser("export-priors")
    for name in ("database", "structures", "output"):
        priors.add_argument("--" + name, required=True)
    index = sub.add_parser("build-massbank-index")
    for name in ("spectra", "chemistry-receipt", "filter-receipt", "output"):
        index.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if args.command == "fetch-properties":
        if not 1 <= args.batch_size <= 1000:
            raise ValueError("Use PubChem property batches of 1–1000 CIDs")
        result = fetch_properties(args)
    elif args.command == "prepare-pubchem":
        result = prepare_pubchem(args)
    elif args.command == "filter-massbank":
        result = massbank_filter(args)
    elif args.command == "prepare-massbank":
        result = prepare_massbank(args)
    elif args.command == "import-pmid":
        result = import_pmid(args)
    elif args.command == "export-priors":
        result = export_priors(args)
    else:
        result = build_massbank_index(args)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
