"""Build a separate, record-licensed MassBank companion from the original tar.

No old derived tables are read; no archive entry is extracted to disk. Only
explicit CC-BY-4.0/CC0 primary LC-ESI MS2 records enter freshly computed assets.
Search deliberately calls the same library_core scoring method as official data.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
from urllib.parse import quote

import numpy as np

try:
    from . import library_core as core
except ImportError:
    import library_core as core

ARCHIVE_SHA256 = "ba5937bc83018a229e486657bdfd9cb21a6b2ab8c50542fd9b18d540613f2a1d"
SOURCE_REF = "72980b3af504cfd1e89ac54d7698d3da45d85a58"
SOURCE_URL = "https://api.github.com/repos/MassBank/MassBank-data/tarball/" + SOURCE_REF
SCHEMA = "casmi26-clean-massbank-library-v1"
ORIGINAL_MASSBANK_MANIFEST = "f10de796d8f3ea8231f11614ff1475d1da6b6708f9e2e13fd651626ec7d22c49"
APPEND_ONLY_ADDUCT_CORE = "6628d83c16530ca73eabff06cd74eb6160733d29394bdb7c676827e79ed2d7cd"
FORMAT_REFERENCE = "https://github.com/MassBank/MassBank-documentation/blob/dev/MassBankRecordFormat.md"
MAX_MEMBER_BYTES = 4 * 1024**2
LICENSES = {
    "CC BY 4.0": "CC-BY-4.0", "CC-BY-4.0": "CC-BY-4.0",
    "Creative Commons Attribution 4.0 International": "CC-BY-4.0",
    "https://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
    "CC0": "CC0-1.0", "CC0 1.0": "CC0-1.0", "CC0-1.0": "CC0-1.0",
    "https://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
}
LICENSE_URLS = {"CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
                "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/"}
ARRAY_SCHEMA = {
    "mzs": "<f4", "weights": "<f4", "length": "u1", "neutral_mass": "<f8",
    "structure_id": "<i4", "adduct_id": "<i4", "source_id": "<i4",
    "polarity": "<i4", "valid": "?",
}
BASE_FILES = {name + ".npy" for name in ARRAY_SCHEMA} | {
    "mass_order.npy", "mass_sorted.npy", "catalogue.json", "source_table.json",
    "adduct_table.json", "config.json"}
EXTRA_FILES = {"attribution.jsonl", "MASSBANK_ATTRIBUTION_NOTICE.md",
               "reference_metadata.parquet", "source_receipt.json"}


class RecordRejected(ValueError):
    pass


def one(fields, name):
    values = fields.get(name, [])
    if len(values) != 1 or not values[0].strip():
        raise RecordRejected("missing_or_duplicate_" + name)
    return values[0].strip()


def subfields(fields, tag):
    result = {}
    for value in fields.get(tag, []):
        parts = value.split(None, 1)
        if len(parts) != 2 or parts[0] in result:
            raise RecordRejected("malformed_or_duplicate_" + tag)
        result[parts[0]] = parts[1].strip()
    return result


def parse_records(data):
    """Preserve metadata before interpreting any peaks. One // terminates each record."""
    buffer = []
    for line in data.splitlines(keepends=True):
        buffer.append(line)
        if line.strip() == b"//":
            raw = b"".join(buffer)
            buffer = []
            text = raw.decode("utf-8", errors="strict")
            fields, peaks, in_peaks = {}, [], False
            for value in text.splitlines():
                if value == "//":
                    break
                if value.startswith("PK$PEAK: "):
                    fields.setdefault("PK$PEAK", []).append(value.split(": ", 1)[1])
                    in_peaks = True
                elif value.startswith("  ") and in_peaks:
                    peaks.append(value.strip())
                elif ": " in value and not value.startswith(" "):
                    in_peaks = False
                    tag, content = value.split(": ", 1)
                    fields.setdefault(tag, []).append(content)
                elif value.strip() and in_peaks:
                    raise RecordRejected("malformed_peak_line")
            yield fields, peaks, hashlib.sha256(raw).hexdigest()
    if any(part.strip() for part in buffer):
        raise RecordRejected("truncated_record_missing_terminator")


def iter_archive(archive, counts):
    with tarfile.open(archive, "r|gz") as handle:
        for member in handle:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                raise ValueError("unsafe MassBank archive member name")
            if not member.isfile():
                if not member.isdir():
                    counts["skipped_nonregular_members"] += 1
                continue
            if not member.name.endswith(".txt"):
                continue
            if not 0 < member.size <= MAX_MEMBER_BYTES:
                counts["rejected_oversized_or_empty_member"] += 1
                continue
            stream = handle.extractfile(member)
            if stream is None:
                raise ValueError("cannot read regular archive member")
            data = stream.read(MAX_MEMBER_BYTES + 1)
            if len(data) != member.size:
                raise ValueError("archive member size/read mismatch")
            if not data.startswith(b"ACCESSION: "):
                counts["nonrecord_text_members"] += 1
                continue
            try:
                for fields, peaks, raw_sha in parse_records(data):
                    counts["records_seen"] += 1
                    yield member.name, fields, peaks, raw_sha
            except (RecordRejected, UnicodeDecodeError) as error:
                counts["rejected_parse_" + (str(error) if isinstance(error, RecordRejected)
                                             else "invalid_utf8")] += 1


def parse_energy(value):
    """Keep explicit observed units; never invent scalar eV from NCE, V or ramps."""
    if not isinstance(value, str):
        raise RecordRejected("missing_collision_energy")
    match = re.fullmatch(
        r"\s*(?:Ramp\s+)?(\d+(?:\.\d+)?(?:\s*[-,]\s*\d+(?:\.\d+)?)*)"
        r"\s*(eV|kV|V|NCE|%)(?:\s*\(nominal\))?\s*", value, re.I)
    if not match:
        raise RecordRejected("unknown_collision_energy_units_or_format")
    numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", match[1])]
    if not numbers or not all(math.isfinite(x) and x >= 0 for x in numbers):
        raise RecordRejected("invalid_collision_energy")
    raw_unit = match[2].lower()
    unit = {"ev": "eV", "kv": "kV", "v": "V", "nce": "NCE", "%": "%"}[raw_unit]
    return {"original": value, "unit": unit, "values": numbers,
            "scalar_ev": numbers[0] if unit == "eV" and len(numbers) == 1 else None}


def source_record_path(member):
    parts = PurePosixPath(member).parts
    # GitHub tarballs have one archive-root directory; don't include it in blob URLs.
    if len(parts) < 2:
        raise RecordRejected("missing_archive_root_directory")
    return "/".join(parts[1:])


def prepare_record(member, fields, peak_lines, raw_sha, canonicalizer, max_peaks):
    raw_license = one(fields, "LICENSE")
    license_id = LICENSES.get(raw_license)
    if license_id is None:
        raise RecordRejected("license_not_explicit_ccby4_or_cc0")
    # Record metadata and its source path are checked, not just a release-wide label.
    provenance = " ".join([member] + [x for values in fields.values() for x in values])
    if re.search(r"\bnist|national institute of standards|metlin|\bmainlib\b|\breplib\b|predicted spectrum|simulated spectrum|in.?silico spectrum",
                 provenance, re.I):
        raise RecordRejected("restricted_or_nonexperimental_provenance")
    accession = one(fields, "ACCESSION")
    if not re.fullmatch(r"(?:MSBNK-[A-Za-z0-9_]{1,32}-[A-Za-z0-9_]{1,64}|[A-Z]{2}\d{6})", accession):
        raise RecordRejected("malformed_accession")
    authors = one(fields, "AUTHORS")
    instrument = one(fields, "AC$INSTRUMENT")
    instrument_type = one(fields, "AC$INSTRUMENT_TYPE")
    if not re.fullmatch(r"LC-ESI-[A-Z0-9]+", instrument_type):
        raise RecordRejected("not_explicit_lc_esi")
    ms = subfields(fields, "AC$MASS_SPECTROMETRY")
    if ms.get("MS_TYPE") != "MS2":
        raise RecordRejected("not_ms2")
    if "IONIZATION" in ms and ms["IONIZATION"] != "ESI":
        raise RecordRejected("ionization_conflicts_with_lc_esi")
    if ms.get("ION_MODE") not in ("POSITIVE", "NEGATIVE"):
        raise RecordRejected("unknown_polarity")
    mode = 1 if ms["ION_MODE"] == "POSITIVE" else -1
    energy = parse_energy(ms.get("COLLISION_ENERGY"))
    focused = subfields(fields, "MS$FOCUSED_ION")
    adduct = focused.get("PRECURSOR_TYPE")
    adduct_id, _ = core.adduct_definition(adduct, mode)
    try:
        precursor = float(focused["PRECURSOR_M/Z"])
    except (KeyError, ValueError, TypeError) as error:
        raise RecordRejected("invalid_precursor") from error
    mass = core.neutral_mass(precursor, adduct, mode)
    header = one(fields, "PK$PEAK")
    if header.split() != ["m/z", "int.", "rel.int."]:
        raise RecordRejected("unsupported_peak_columns")
    try:
        declared = int(one(fields, "PK$NUM_PEAK"))
    except ValueError as error:
        raise RecordRejected("invalid_declared_peak_count") from error
    if declared != len(peak_lines) or declared < 1:
        raise RecordRejected("peak_count_mismatch")
    mz, intensity = [], []
    for value in peak_lines:
        parts = value.split()
        if len(parts) != 3:
            raise RecordRejected("malformed_peak_columns")
        try:
            m, p, relative = map(float, parts)
        except ValueError as error:
            raise RecordRejected("nonnumeric_peak") from error
        if not all(math.isfinite(x) for x in (m, p, relative)) or m <= 0 or p < 0 or not 0 <= relative <= 999:
            raise RecordRejected("invalid_peak_values")
        mz.append(m)
        intensity.append(p)
    cleaned_mz, weights = core.clean_peaks(mz, intensity, max_peaks)
    try:
        structure = canonicalizer(one(fields, "CH$SMILES"))
    except (ValueError, RuntimeError) as error:
        raise RecordRejected("invalid_canonical_structure") from error
    relative_path = source_record_path(member)
    source_url = ("https://github.com/MassBank/MassBank-data/blob/" + SOURCE_REF + "/"
                  + quote(relative_path, safe="/"))
    attribution = {
        "accession": accession, "authors": authors, "original_license": raw_license,
        "license_id": license_id, "license_url": LICENSE_URLS[license_id],
        "copyright": fields.get("COPYRIGHT", []), "publication": fields.get("PUBLICATION", []),
        "record_date": fields.get("DATE", []), "source_member": member,
        "source_ref": SOURCE_REF, "source_url": source_url, "record_sha256": raw_sha,
        "modifications": "canonical metric identity; deterministic identity-preserving representative; "
                         "top-intensity peak selection and sqrt-intensity L2 normalization; "
                         "observed adduct neutral-mass calculation; no mass/CE correction"}
    return {"structure": structure, "mz": cleaned_mz, "weights": weights, "mass": mass,
            "adduct_id": adduct_id, "adduct": core.ADDUCTS[adduct_id].name,
            "mode": mode, "precursor": precursor, "energy": energy,
            "instrument": instrument, "instrument_type": instrument_type, "attribution": attribution}


def verify_receipt(archive, receipt_path, verify_sha256):
    if verify_sha256 != ARCHIVE_SHA256:
        raise ValueError("only the independently reviewed original MassBank archive is admitted")
    receipt = json.loads(Path(receipt_path).read_text("utf-8"))
    if (receipt.get("status") != "DOWNLOADED_INTEGRITY_VERIFIED"
            or receipt.get("sha256") != ARCHIVE_SHA256
            or receipt.get("source_url") != SOURCE_URL
            or receipt.get("bytes") != Path(archive).stat().st_size):
        raise ValueError("MassBank acquisition receipt does not bind this reviewed release")
    if core.sha256_file(archive) != ARCHIVE_SHA256:
        raise ValueError("current original MassBank archive SHA mismatch")
    return receipt


def build_massbank_library(archive, receipt_path, output_dir, *, verify_sha256, config=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    config = config or core.BuildConfig(workers=1)
    config.validate()
    if config.correct_enveda_positive_ms2 or config.correct_enveda_positive_precursor:
        raise ValueError("Enveda-only correction cannot be applied to MassBank")
    archive = Path(archive).resolve(strict=True)
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("MassBank output-dir must be NEW")
    if not output.parent.is_dir():
        raise FileNotFoundError("output parent must exist")
    receipt = verify_receipt(archive, receipt_path, verify_sha256)
    stat_before = archive.stat()
    started = time.monotonic()
    canonicalizer = core.Canonicalizer()
    counts, prepared, structures, accessions = Counter(), [], {}, set()
    for member, fields, peaks, raw_sha in iter_archive(archive, counts):
        try:
            row = prepare_record(member, fields, peaks, raw_sha, canonicalizer, config.max_peaks)
            accession = row["attribution"]["accession"]
            if accession in accessions:
                raise RecordRejected("duplicate_accession")
            accessions.add(accession)
            structure = row["structure"]
            key = structure.candidate_id
            if key in structures:
                structures[key] = core.choose_representative(structures[key], structure)
            else:
                structures[key] = structure
            prepared.append(row)
            counts["accepted"] += 1
        except (RecordRejected, core.InvalidSpectrum, core.UnsupportedAdduct) as error:
            counts["rejected_" + str(error)] += 1
        if counts["records_seen"] and counts["records_seen"] % 20000 == 0:
            print(json.dumps({"phase": "massbank_record_filter", "seen": counts["records_seen"],
                              "accepted": len(prepared)}), flush=True)
    n = len(prepared)
    if not n:
        raise ValueError("no MassBank records passed explicit licence/measurement/chemistry checks")
    estimated = n * (8 * config.max_peaks + 64) + sum(len(json.dumps(r["attribution"])) for r in prepared) + 16 * 1024**2
    if estimated > config.max_artifact_bytes or shutil.disk_usage(output.parent).free - estimated < config.min_free_bytes:
        raise OSError("MassBank build would breach artifact/headroom budget")
    output.mkdir(exist_ok=False)
    catalogue = [asdict(structures[key]) for key in sorted(structures)]
    key_ids = {r["candidate_id"]: i for i, r in enumerate(catalogue)}
    sources = sorted({"massbank-primary-" + r["attribution"]["license_id"] for r in prepared})
    source_ids = {name: i for i, name in enumerate(sources)}
    arrays = {}
    for name, dtype in ARRAY_SCHEMA.items():
        shape = (n, config.max_peaks) if name in ("mzs", "weights") else (n,)
        arrays[name] = np.lib.format.open_memmap(output / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)
        arrays[name][:] = 0
    metadata = []
    with (output / "attribution.jsonl").open("w", encoding="utf-8", newline="\n") as credits:
        for index, row in enumerate(prepared):
            length = len(row["mz"])
            arrays["mzs"][index, :length], arrays["weights"][index, :length] = row["mz"], row["weights"]
            for name, value in (("length", length), ("neutral_mass", row["mass"]),
                                ("structure_id", key_ids[row["structure"].candidate_id]),
                                ("adduct_id", row["adduct_id"]), ("polarity", row["mode"]),
                                ("source_id", source_ids["massbank-primary-" + row["attribution"]["license_id"]]),
                                ("valid", True)):
                arrays[name][index] = value
            credits.write(json.dumps({"reference_id": index, **row["attribution"]},
                                     ensure_ascii=False, allow_nan=False) + "\n")
            metadata.append({"reference_id": index, "accession": row["attribution"]["accession"],
                             "candidate_id": row["structure"].candidate_id, "adduct": row["adduct"],
                             "polarity": row["mode"], "precursor_mz": row["precursor"],
                             "instrument_type": row["instrument_type"], "instrument": row["instrument"],
                             "collision_energy_original": row["energy"]["original"],
                             "collision_energy_unit": row["energy"]["unit"],
                             "collision_energy_scalar_ev": row["energy"]["scalar_ev"],
                             "license_id": row["attribution"]["license_id"],
                             "record_sha256": row["attribution"]["record_sha256"]})
    for array in arrays.values():
        array.flush()
    order = np.argsort(arrays["neutral_mass"], kind="stable").astype("<i8")
    np.save(output / "mass_order.npy", order, allow_pickle=False)
    np.save(output / "mass_sorted.npy", np.asarray(arrays["neutral_mass"][order], "<f8"), allow_pickle=False)
    for filename, value in (("catalogue.json", catalogue), ("source_table.json", sources),
                            ("adduct_table.json", [asdict(a) for a in core.ADDUCTS]),
                            ("config.json", asdict(config)), ("source_receipt.json", receipt)):
        core._json_write(output / filename, value)
    schema = pa.schema([
        ("reference_id", pa.int64()), ("accession", pa.string()), ("candidate_id", pa.string()),
        ("adduct", pa.string()), ("polarity", pa.int32()), ("precursor_mz", pa.float64()),
        ("instrument_type", pa.string()), ("instrument", pa.string()),
        ("collision_energy_original", pa.string()), ("collision_energy_unit", pa.string()),
        ("collision_energy_scalar_ev", pa.float64()), ("license_id", pa.string()),
        ("record_sha256", pa.string())])
    pq.write_table(pa.Table.from_pylist(metadata, schema=schema),
                   output / "reference_metadata.parquet", compression="zstd")
    notice = ("# MassBank companion-library attribution\n\n"
              "Source: MassBank/MassBank-data release 2026.11, immutable commit " + SOURCE_REF + ".\n\n"
              "Original archive SHA256: " + ARCHIVE_SHA256 + ".\n\n"
              "Only individually explicit CC-BY-4.0 or CC0-1.0 primary LC-ESI MS2 records "
              "listed in attribution.jsonl are included. Preserve that ledger and this notice "
              "with redistributed derived assets. Every selected reference retains its authors, "
              "accession, original licence, source URL, publication/copyright fields and changes.\n\n"
              "No blanket MassBank licence is asserted. The source archive remains the original "
              "record evidence. Reference spectra have selected peaks, canonical identities and "
              "sqrt-intensity L2 normalization. No mass correction or collision-energy imputation "
              "was applied. Licence URLs: https://creativecommons.org/licenses/by/4.0/ and "
              "https://creativecommons.org/publicdomain/zero/1.0/.\n")
    (output / "MASSBANK_ATTRIBUTION_NOTICE.md").write_text(notice, encoding="utf-8")
    stat_after = archive.stat()
    if (stat_before.st_size, stat_before.st_mtime_ns) != (stat_after.st_size, stat_after.st_mtime_ns):
        raise ValueError("MassBank archive changed during construction; output is NOT READY")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": core.sha256_file(p)}
             for p in sorted(output.iterdir()) if p.is_file()}
    artifact_bytes = sum(x["bytes"] for x in files.values())
    if artifact_bytes > config.max_artifact_bytes or shutil.disk_usage(output).free < config.min_free_bytes:
        raise OSError("completed MassBank library breaches artifact/headroom budget")
    code_paths = {"build_massbank_library.py": Path(__file__),
                  "library_core.py": Path(core.__file__),
                  "prepare_isomers.py": Path(core.__file__).with_name("prepare_isomers.py")}
    manifest = {
        "schema": SCHEMA, "schema_version": 1, "status": "READY",
        "source": {"filename": archive.name, "sha256": ARCHIVE_SHA256, "sha256_verified": True,
                   "bytes": stat_before.st_size, "source_url": SOURCE_URL, "source_ref": SOURCE_REF},
        "source_code_sha256": {k: core.sha256_file(v) for k, v in code_paths.items()},
        "format_reference": FORMAT_REFERENCE, "rows": n, "valid_rows": n,
        "canonical_structures": len(catalogue), "record_filter_counts": dict(counts),
        "license_counts": dict(Counter(r["attribution"]["license_id"] for r in prepared)),
        "files": files, "artifact_bytes": artifact_bytes, "elapsed_seconds": time.monotonic() - started,
        "policies": {"licence": "explicit per-record CC-BY-4.0/CC0 only; bare CC BY and 3.0 excluded",
                     "provenance": "primary experimental metadata plus NIST/METLIN/simulation deny checks; no blanket NIST-free certification",
                     "measurement": "explicit LC-ESI MS2, supported observed adduct/polarity, explicit CE unit and valid peaks",
                     "ce": "preserve original units; no NCE/voltage/ramp to scalar-eV imputation; retrieval does not use CE",
                     "identity": "same prepare_isomers.Canonicalizer and representative rule as official library",
                     "scoring": "same unmodified library_core.SpectralLibrary.search",
                     "correction": "none; Enveda-only correction never applied",
                     "cv": "exclude every heldout canonical identity across official AND external references before spectral payload reads"},
        "validation_limit": "asset provenance/schema integrity only; gain requires heldout measurement",
    }
    manifest["manifest_payload_sha256"] = core._manifest_digest(manifest)
    core._json_write(output / "manifest.json", manifest)
    print(json.dumps({"phase": "MASSBANK_READY", "valid_rows": n,
                      "canonical_structures": len(catalogue), "artifact_bytes": artifact_bytes,
                      "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)
    return manifest


class MassBankSpectralLibrary(core.SpectralLibrary):
    """Same exact search implementation; separately validated external provenance."""
    def __init__(self, output_dir, *, verify=True, require_exclusions=False):
        import pyarrow.parquet as pq
        self.root = Path(output_dir).resolve(strict=True)
        self.manifest = json.loads((self.root / "manifest.json").read_text("utf-8"))
        m = self.manifest
        if (m.get("schema") != SCHEMA or m.get("status") != "READY"
                or m.get("manifest_payload_sha256") != core._manifest_digest(m)
                or m["source"].get("sha256") != ARCHIVE_SHA256
                or m["source"].get("source_ref") != SOURCE_REF or m["source"].get("sha256_verified") is not True):
            raise ValueError("MassBank manifest/source integrity mismatch")
        expected = BASE_FILES | EXTRA_FILES
        if set(m["files"]) != expected or {p.name for p in self.root.iterdir() if p.is_file()} != expected | {"manifest.json"}:
            raise ValueError("unexpected/unmanifested MassBank assets")
        for filename, info in m["files"].items():
            path = self.root / filename
            if path.is_symlink() or not path.is_file() or path.stat().st_size != info["bytes"]:
                raise ValueError("MassBank asset size/symlink mismatch")
            if verify and core.sha256_file(path) != info["sha256"]:
                raise ValueError("MassBank asset SHA mismatch: " + filename)
        code_paths = {"build_massbank_library.py": Path(__file__), "library_core.py": Path(core.__file__),
                      "prepare_isomers.py": Path(core.__file__).with_name("prepare_isomers.py")}
        if set(m["source_code_sha256"]) != set(code_paths):
            raise ValueError("MassBank generating-code binding is incomplete")
        runtime_source = {name: core.sha256_file(path) for name, path in code_paths.items()}
        original_registry = core.sha256_file(self.root / "manifest.json") == ORIGINAL_MASSBANK_MANIFEST
        if runtime_source != m["source_code_sha256"]:
            # The published v1 bytes can use the reviewed parser that appends one new adduct ID.
            if (not original_registry or runtime_source["library_core.py"] != APPEND_ONLY_ADDUCT_CORE
                    or runtime_source["prepare_isomers.py"] != m["source_code_sha256"]["prepare_isomers.py"]):
                raise ValueError("MassBank generating/runtime source changed")
        self.config = core.BuildConfig(**json.loads((self.root / "config.json").read_text("utf-8")))
        self.config.validate()
        if self.config.correct_enveda_positive_ms2 or self.config.correct_enveda_positive_precursor:
            raise ValueError("MassBank must not use Enveda correction")
        definitions = json.loads((self.root / "adduct_table.json").read_text("utf-8"))
        runtime_definitions = json.loads(json.dumps([asdict(a) for a in core.ADDUCTS]))
        admitted_definitions = runtime_definitions[:core.LEGACY_ADDUCT_COUNT] if original_registry else runtime_definitions
        if definitions != admitted_definitions:
            raise ValueError("MassBank runtime adduct definitions changed")
        self.catalogue = json.loads((self.root / "catalogue.json").read_text("utf-8"))
        self.sources = json.loads((self.root / "source_table.json").read_text("utf-8"))
        self.key_to_id = {r["candidate_id"]: i for i, r in enumerate(self.catalogue)}
        if len(self.key_to_id) != len(self.catalogue):
            raise ValueError("duplicate MassBank canonical identity")
        self.arrays = {name[:-4]: np.load(self.root / name, mmap_mode="r", allow_pickle=False)
                       for name in BASE_FILES if name.endswith(".npy")}
        n, p = m["rows"], self.config.max_peaks
        if n < 1 or m["valid_rows"] != n:
            raise ValueError("invalid MassBank reference count")
        for name, dtype in ARRAY_SCHEMA.items():
            array = self.arrays[name]
            shape = (n, p) if name in ("mzs", "weights") else (n,)
            if array.shape != shape or array.dtype != np.dtype(dtype) or array.flags.writeable:
                raise ValueError("invalid MassBank readonly array schema")
        order, masses = self.arrays["mass_order"], self.arrays["mass_sorted"]
        if (order.shape != (n,) or masses.shape != (n,) or order.dtype != np.dtype("<i8")
                or masses.dtype != np.dtype("<f8") or not self.arrays["valid"].all()
                or order.min() < 0 or order.max() >= n or len(np.unique(order)) != n
                or not np.isfinite(masses).all() or (masses <= 0).any() or (np.diff(masses) < 0).any()
                or not np.array_equal(masses, self.arrays["neutral_mass"][order])):
            raise ValueError("invalid MassBank sorted mass index")
        indexed_adducts = self.arrays["adduct_id"][order]
        if indexed_adducts.min() < 0 or indexed_adducts.max() >= len(definitions):
            raise ValueError("MassBank indexed adduct is outside its built definitions")
        with (self.root / "attribution.jsonl").open(encoding="utf-8") as handle:
            self.credits = [json.loads(line) for line in handle]
        if (len(self.credits) != n or len({r["accession"] for r in self.credits}) != n
                or any(r.get("reference_id") != i or r.get("license_id") not in LICENSE_URLS
                       or r.get("license_id") != LICENSES.get(r.get("original_license"))
                       or r.get("source_ref") != SOURCE_REF
                       for i, r in enumerate(self.credits))):
            raise ValueError("MassBank per-reference attribution is incomplete")
        if pq.ParquetFile(self.root / "reference_metadata.parquet").metadata.num_rows != n:
            raise ValueError("MassBank metadata/attribution reference count mismatch")
        self.require_exclusions = require_exclusions

    def search(self, *args, **kwargs):
        rows = super().search(*args, **kwargs)
        for row in rows:
            row["source_library"] = "massbank"
            row["accession"] = self.credits[row["best_reference_id"]]["accession"]
            row["record_license"] = self.credits[row["best_reference_id"]]["license_id"]
        return rows


class CombinedSpectralLibraries:
    """Max per metric identity over independently checked official/external sources."""
    def __init__(self, official, massbank):
        self.libraries = {"official": official, "massbank": massbank}
        self.require_exclusions = any(lib.require_exclusions for lib in self.libraries.values())

    def search(self, mzs, intensities, precursor_mz, adduct, polarity, exclude_keys=None, limit=50):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive combined search limit required")
        if self.require_exclusions and exclude_keys is None:
            raise ValueError("CV requires explicit global exclusions for all reference libraries")
        if isinstance(exclude_keys, str):
            raise TypeError("exclude_keys must not be a string")
        excluded = None if exclude_keys is None else set(exclude_keys)
        best, refs = {}, {}
        for name, library in self.libraries.items():
            hits = library.search(mzs, intensities, precursor_mz, adduct, polarity,
                                  exclude_keys=excluded, limit=limit)
            for source_row in hits:
                row = dict(source_row)
                key = row["key"]
                row["source_library"] = name
                row["best_reference_id"] = name + ":" + str(row["best_reference_id"])
                scoped = [name + ":" + str(r) for r in row["reference_ids"]]
                row["reference_ids"] = scoped
                refs.setdefault(key, []).extend({"library": name, "reference_id": value}
                                                for value in scoped)
                old = best.get(key)
                if old is None or (-row["library_max"], name) < (-old["library_max"], old["source_library"]):
                    best[key] = row
        output = []
        for key, row in best.items():
            # The winning source's real ordered hits come first. No invented
            # per-reference score is assigned to secondary references.
            ordered = row["reference_ids"] + [r["reference_id"] for r in refs[key]]
            row["reference_ids"] = list(dict.fromkeys(ordered))[:3]
            row["reference_sources"] = [r for r in refs[key] if r["reference_id"] in row["reference_ids"]]
            output.append(row)
        return sorted(output, key=lambda r: (-r["library_max"], r["key"]))[:limit]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-sha256", required=True)
    parser.add_argument("--max-peaks", type=int, default=64)
    parser.add_argument("--mass-ppm", type=float, default=20.)
    parser.add_argument("--fragment-tolerance", type=float, default=.02)
    parser.add_argument("--max-artifact-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--min-free-bytes", type=int, default=40 * 1024**3)
    args = parser.parse_args(argv)
    config = core.BuildConfig(workers=1, max_peaks=args.max_peaks, mass_ppm=args.mass_ppm,
                              fragment_tolerance=args.fragment_tolerance,
                              max_artifact_bytes=args.max_artifact_bytes, min_free_bytes=args.min_free_bytes)
    build_massbank_library(args.archive, args.receipt, args.output_dir,
                           verify_sha256=args.verify_sha256, config=config)


if __name__ == "__main__":
    main()
