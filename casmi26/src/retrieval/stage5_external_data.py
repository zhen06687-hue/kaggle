"""Auditable Stage 5 external data, without assuming an aggregate source license.

This module never downloads, submits, changes the existing catalogue or starts a
remote process. Importers require acquired, SHA-bound inputs and a reviewed
source record. PMID counts count distinct publications, including when several
PubChem CIDs canonicalize to the same official CASMI identity.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import sqlite3
from typing import Iterable, Iterator


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReviewedInput:
    path: str
    sha256: str
    source_name: str
    source_url: str
    license_id: str
    license_url: str
    review_reference: str
    redistribution_allowed: bool
    # PubChem structure selection must be backed by a source-qualified CID list.
    source_qualified_cids_sha256: str | None = None

    def validate(self, *, structures: bool = False) -> None:
        if (len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256)
                or not self.review_reference or not self.redistribution_allowed
                or not self.source_url.startswith("https://")
                or not self.license_url.startswith("https://")):
            raise ValueError("Acquired input requires reviewed provenance, permission and SHA-256")
        # These direct-source paths have not obtained a competition-specific
        # exception. A public URL or an inherited aggregate MIT label is not one.
        if self.source_name.lower() == "hmdb":
            raise ValueError("Direct HMDB import is blocked pending documented applicable permission")
        if self.license_id not in {"CC-BY-4.0", "CC-BY-3.0", "CC0-1.0", "PubChem-public-counts"}:
            raise ValueError("Unsupported or restrictive direct-source license")
        if structures and self.source_name == "pubchem":
            if not self.source_qualified_cids_sha256 or self.license_id == "PubChem-public-counts":
                raise ValueError("PubChem structures require source-qualified licensed CID membership")
        if file_sha256(self.path) != self.sha256:
            raise ValueError("Acquired input SHA-256 mismatch")


def _text(path: str | Path):
    path = Path(path)
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def validate_esearch_selection(document: dict) -> int:
    """Reject silently translated/invalid PubChem filters before acquiring CIDs."""
    result = document.get("esearchresult", {})
    translation = result.get("querytranslation", "")
    if (result.get("errorlist") or result.get("warninglist") or not translation
            or "[All Fields]" in translation
            or "SourceName" not in translation
            or "MonoisotopicMass" not in translation
            or "TotalFormalCharge" not in translation
            or "CovalentUnitCount" not in translation):
        raise ValueError("PubChem source-qualified query did not preserve the requested fields")
    return int(result["count"])


def collect_pubchem_pmid_counts(source: ReviewedInput, database_path: str | Path,
                                *, selected_cids: Iterable[int] | None = None,
                                commit_every: int = 100_000) -> dict:
    """Stream the official CID-PMID table into an idempotent distinct-pair DB.

    SQLite and the raw gzip remain private. Repeating an interrupted import is
    safe: duplicates are ignored and ``complete`` is written only after EOF. A
    different source snapshot or CID selection cannot reuse that progress DB.
    """
    source.validate()
    if source.source_name != "pubchem" or source.license_id != "PubChem-public-counts":
        raise ValueError("Use the specifically approved public PubChem count source")
    if commit_every < 1:
        raise ValueError("commit_every must be positive")
    selected = None if selected_cids is None else frozenset(int(v) for v in selected_cids)
    if selected is not None and any(v < 1 for v in selected):
        raise ValueError("CIDs must be positive")
    selection_sha = None if selected is None else hashlib.sha256(
        "\n".join(map(str, sorted(selected))).encode()).hexdigest()
    binding = {"source_sha256": source.sha256, "selection_sha256": selection_sha}
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA cache_size=-65536")
        conn.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT) WITHOUT ROWID")
        old = dict(conn.execute("SELECT key,value FROM metadata"))
        if old and json.loads(old["binding"]) != binding:
            raise ValueError("PMID cache belongs to a different snapshot or CID selection")
        conn.execute("INSERT OR IGNORE INTO metadata VALUES('binding',?)", (json.dumps(binding, sort_keys=True),))
        conn.execute("CREATE TABLE IF NOT EXISTS links(cid INTEGER,pmid INTEGER,PRIMARY KEY(cid,pmid)) WITHOUT ROWID")
        if old.get("complete") != "true":
            counts = Counter()
            batch = []
            with _text(source.path) as stream:
                for line in stream:
                    values = line.rstrip("\n").split("\t")
                    if len(values) != 3:
                        raise ValueError("CID-PMID rows must be CID, PMID, link-type")
                    cid, pmid, link_type = map(int, values)
                    if cid < 1 or pmid < 1 or link_type not in {1, 2, 3, 4}:
                        raise ValueError("Invalid official CID-PMID identifiers/type")
                    counts["raw_links"] += 1
                    if selected is not None and cid not in selected:
                        continue
                    batch.append((cid, pmid))
                    if len(batch) >= commit_every:
                        conn.executemany("INSERT OR IGNORE INTO links VALUES(?,?)", batch)
                        conn.commit()
                        batch.clear()
            conn.executemany("INSERT OR IGNORE INTO links VALUES(?,?)", batch)
            conn.execute("INSERT OR REPLACE INTO metadata VALUES('counts',?)", (json.dumps(dict(counts)),))
            conn.execute("INSERT OR REPLACE INTO metadata VALUES('complete','true')")
            conn.commit()
        result = {"status": "complete", **binding,
                  "distinct_cid_pmid_pairs": conn.execute("SELECT COUNT(*) FROM links").fetchone()[0],
                  "cids_with_publications": conn.execute("SELECT COUNT(DISTINCT cid) FROM links").fetchone()[0],
                  "count_semantics": "distinct PMID per CID; link types do not inflate counts",
                  "contains_article_or_patent_content": False}
        return result
    finally:
        conn.close()


def write_identity_pubchem_priors(database_path: str | Path,
                                 identities: Iterable[tuple[int, str]], output: str | Path) -> dict:
    """Union distinct PMIDs across all source CIDs sharing an official IK14.

    The exported private TSV contains only IK14, count and log1p(count), no PMID
    identities. It must be joined using the official canonical identity.
    """
    conn = sqlite3.connect(database_path)
    try:
        if dict(conn.execute("SELECT key,value FROM metadata")).get("complete") != "true":
            raise ValueError("PMID import is incomplete")
        conn.execute("DROP TABLE IF EXISTS identity_map")
        conn.execute("CREATE TABLE identity_map(cid INTEGER PRIMARY KEY,ik14 TEXT) WITHOUT ROWID")
        for cid, key in identities:
            if type(cid) is not int or cid < 1 or not re.fullmatch("[A-Z]{14}", key):
                raise ValueError("Official identity mapping must contain positive CID and IK14")
            old = conn.execute("SELECT ik14 FROM identity_map WHERE cid=?", (cid,)).fetchone()
            if old is not None and old[0] != key:
                raise ValueError("A PubChem CID cannot map to two official identities")
            conn.execute("INSERT OR IGNORE INTO identity_map VALUES(?,?)", (cid, key))
        conn.commit()
        output = Path(output)
        temp = output.with_suffix(output.suffix + ".partial")
        rows = 0
        with temp.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["tautomer_inchikey14", "pubchem_pmid_count", "pubchem_log1p_pmid_count"])
            query = """SELECT m.ik14,COUNT(DISTINCT l.pmid) FROM identity_map m
                       LEFT JOIN links l ON m.cid=l.cid GROUP BY m.ik14 ORDER BY m.ik14"""
            for key, count in conn.execute(query):
                writer.writerow([key, count, format(math.log1p(count), ".12g")])
                rows += 1
        temp.replace(output)
        return {"rows": rows, "sha256": file_sha256(output), "bytes": output.stat().st_size,
                "counts": "COUNT(DISTINCT PMID) after merging all CIDs per official IK14"}
    finally:
        conn.close()


def iter_massbank_records(stream) -> Iterator[dict]:
    """Parse original text records; preserve metadata needed for record review."""
    record, peaks, in_peaks = {}, [], False
    for line in stream:
        line = line.rstrip("\r\n")
        if line == "//":
            if record:
                record["peaks"] = peaks
                yield record
            record, peaks, in_peaks = {}, [], False
        elif line.startswith("PK$PEAK:"):
            in_peaks = True
        elif line.startswith("  ") and in_peaks:
            fields = line.split()
            if len(fields) >= 2:
                peaks.append((float(fields[0]), float(fields[1])))
        elif ": " in line:
            in_peaks = False
            key, value = line.split(": ", 1)
            record.setdefault(key, []).append(value)
    if record:
        raise ValueError("Truncated MassBank record (missing //)")


def massbank_record_decision(record: dict) -> tuple[bool, str]:
    """Fail closed on restrictive/unknown licenses and non-primary provenance.

    The actual raw record and archive SHA must accompany accepted records. No
    substring test can certify an entire library is NIST-free; this checks a
    positive experimental-acquisition record plus explicit deny-list evidence.
    """
    licenses = record.get("LICENSE", [])
    accepted = {"CC BY 4.0", "CC BY 3.0", "CC0", "CC0 1.0",
                "https://creativecommons.org/licenses/by/4.0/",
                "http://creativecommons.org/licenses/by/4.0/",
                "https://creativecommons.org/publicdomain/zero/1.0/"}
    if len(licenses) != 1 or licenses[0].strip() not in accepted:
        return False, "license_unknown_or_not_ccby_cc0"
    text = " ".join(value for key, values in record.items() if key != "peaks"
                    for value in values).lower()
    if any(token in text for token in ("nist", "metlin", "predicted spectrum", "simulated spectrum")):
        return False, "prohibited_or_nonexperimental_provenance"
    if not all(record.get(k) for k in ("ACCESSION", "AUTHORS", "AC$INSTRUMENT", "CH$SMILES")):
        return False, "missing_primary_acquisition_metadata"
    ms = record.get("AC$MASS_SPECTROMETRY", [])
    if "MS_TYPE MS2" not in ms:
        return False, "not_ms2"
    if not any(v.startswith("ION_MODE ") and v.split()[-1] in {"POSITIVE", "NEGATIVE"} for v in ms):
        return False, "unknown_ion_mode"
    if not record.get("peaks"):
        return False, "no_peaks"
    return True, "ccby_cc0_primary_massbank_experimental_record"


def gnps_record_decision(record: dict, reviewed_records: dict[str, dict]) -> tuple[bool, str]:
    """GNPS membership alone is insufficient: every external row needs review.

    A review binds the exact record bytes, original experimental source URL and
    applicable license. Unknown or changed entries are rejected, including a
    perfectly plausible SMILES/peaks record without its original provenance.
    """
    key = str(record.get("spectrum_id", ""))
    review = reviewed_records.get(key, {})
    checksum = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if (review.get("record_sha256") != checksum or review.get("original_experimental_measurement") is not True
            or review.get("nist_or_proprietary_derived") is not False
            or not str(review.get("original_source_url", "")).startswith("https://")
            or review.get("license_id") not in {"CC-BY-4.0", "CC-BY-3.0", "CC0-1.0"}
            or not review.get("review_reference")):
        return False, "unreviewed_changed_or_ineligible_gnps_record"
    metadata = " ".join(str(v) for k, v in record.items() if k not in {"peaks_json", "smiles"}).lower()
    if any(v in metadata for v in ("nist", "metlin", "hmdb")):
        return False, "prohibited_or_restricted_upstream"
    return True, "reviewed_original_experimental_gnps_record"


_worker_chemistry = None


def _chemistry_init():
    global _worker_chemistry
    from .candidate_db import CandidateChemistry
    _worker_chemistry = CandidateChemistry()


def _prepare_structure(row):
    cid, smiles = row
    molecule = _worker_chemistry.canonicalize(smiles)
    if molecule is None:
        return None
    molecule.pop("molecule")
    return {"cid": cid, **molecule}


def prepare_structure_rows(rows: Iterable[tuple[int, str]], *, workers: int = 20,
                           chunksize: int = 64) -> Iterator[dict | None]:
    """Bounded streaming chemistry; one pinned RDKit context per worker.

    This leaves the existing 4.23M catalogue and learned embeddings unchanged.
    Upstream callers must establish source-qualified CID selection first. Each
    output is official neutral-parent IK14/140–1200Da/legal-element chemistry.
    """
    if workers < 1 or chunksize < 1:
        raise ValueError("Worker/chunk counts must be positive")
    if workers == 1:
        _chemistry_init()
        for row in rows:
            yield _prepare_structure(row)
        return
    # executor.map eagerly consumes its iterable on older supported Python.
    # Explicit bounded submission prevents millions of queued row arguments.
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_chemistry_init) as executor:
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) == chunksize:
                pending.append(executor.submit(_prepare_structure_batch, batch))
                batch = []
                if len(pending) >= workers * 2:
                    yield from pending.popleft().result()
        if batch:
            pending.append(executor.submit(_prepare_structure_batch, batch))
        while pending:
            yield from pending.popleft().result()


def _prepare_structure_batch(rows):
    return [_prepare_structure(row) for row in rows]
