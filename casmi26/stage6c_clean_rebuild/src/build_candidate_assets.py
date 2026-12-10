"""Build structural candidate assets from SHA/permission-reviewed inputs only.

Raw-source mode rebuilds every identity/property with our pinned chemistry code.
Legacy mode additionally requires an explicit creation-code/source binding.
Never imports the old candidate builder, NP_Score, unknown tables or weights.
Generated data remains private; source-qualified tiers are retrieval metadata,
not supervision or a source-count feature for ranking training.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import sqlite3
import time

SOURCE_BITS = {"train": 1, "coconut": 2, "lotus": 4, "npatlas": 8,
               "chebi": 32, "massspecgym": 64, "pubchem": 128}
NP_SOURCES = {"coconut", "lotus", "npatlas"}
ALLOWED_LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "MIT", "competition-private"}
MAX_NEW_BYTES = 5_000_000_000
_worker_context = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_out(path, document):
    Path(path).write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def event(name, **values):
    print(json.dumps({"event": name, **values}, sort_keys=True, allow_nan=False), flush=True)


def checked_entity(path, expected):
    path = Path(path).resolve(strict=True)
    if not isinstance(expected, str) or len(expected) != 64 or sha256(path) != expected:
        raise ValueError(f"SHA-bound input mismatch: {path.name}")
    if not path.stat().st_size:
        raise ValueError("zero-byte acquired input cannot be admitted")
    return path


def admit_sources(receipt_path, receipt_sha256):
    """All permissions/current hashes are checked before parsing source rows."""
    path = checked_entity(receipt_path, receipt_sha256)
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if document.get("approved") is not True or not document.get("review_reference"):
        raise ValueError("source receipts need explicit reviewed approval/reference")
    admitted, seen = [], set()
    for record in document.get("sources", []):
        name = record.get("name")
        if name not in SOURCE_BITS or name in seen:
            raise ValueError("unknown, prohibited or duplicate source provider")
        seen.add(name)
        if record.get("license_id") not in ALLOWED_LICENSES:
            raise ValueError("restrictive or unspecified source license")
        if not (record.get("license_reviewed") is True and record.get("training_allowed") is True
                and record.get("redistribution_allowed") is True):
            raise ValueError("source use and private redistribution not explicitly reviewed")
        if not str(record.get("provenance_url", "")).startswith("https://") or not str(record.get("license_url", "")).startswith("https://"):
            raise ValueError("source and primary license URLs required")
        if record["license_id"] == "competition-private" and name != "train":
            raise ValueError("competition terms cannot license an external provider")
        if name == "pubchem" and not record.get("source_qualified_membership_sha256"):
            raise ValueError("PubChem structures need source-qualified membership proof")
        evidence = record.get("license_evidence", record.get("snapshot_metadata", {}).get("license_evidence", []))
        if not evidence:
            raise ValueError("current primary-license evidence file/hash required")
        for proof in evidence:
            checked_entity(proof["path"], proof["sha256"])
        for proof in record.get("conversion_receipts", []):
            checked_entity(proof["path"], proof["sha256"])
        source_path = checked_entity(record["path"], record["sha256"])
        if record.get("np_membership", name in NP_SOURCES) and name not in NP_SOURCES:
            raise ValueError("NP membership cannot be inferred from all Enveda/MSG records")
        admitted.append({**record, "path": str(source_path), "source_flag": SOURCE_BITS[name],
                         "np_membership": name in NP_SOURCES})
    if not admitted:
        raise ValueError("no reviewed nonempty input sources")
    for code in document.get("build_sources", []):
        checked_entity(code["path"], code["sha256"])
        if code.get("license_id") != "MIT" or not str(code.get("source_url", "")).startswith("https://"):
            raise ValueError("builder source receipt must identify the reviewed public MIT code")
    return document, admitted


def _source_text(path):
    return gzip.open(path, "rt", encoding="utf-8-sig", newline="") if str(path).endswith(".gz") else Path(path).open(encoding="utf-8-sig", newline="")


def source_smiles(record):
    format_name, column = record.get("format"), record.get("smiles_column")
    if not isinstance(column, str) or not column:
        raise ValueError("explicit source SMILES column required")
    if format_name in {"csv", "tsv"}:
        import pyarrow as pa
        import pyarrow.csv as csv_arrow
        with pa.input_stream(record["path"], compression="detect") as stream:
            reader = csv_arrow.open_csv(stream,
                read_options=csv_arrow.ReadOptions(block_size=8*1024*1024),
                parse_options=csv_arrow.ParseOptions(delimiter="\t" if format_name=="tsv" else ","),
                convert_options=csv_arrow.ConvertOptions(include_columns=[column],
                    column_types={column:pa.string()}))
            for batch in reader:
                yield from batch.column(0).to_pylist()
    elif format_name == "parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(record["path"]).iter_batches(columns=[column], batch_size=8192):
            yield from batch.column(0).to_pylist()
    elif format_name == "sdf":
        from rdkit import Chem
        with (gzip.open(record["path"], "rb") if str(record["path"]).endswith(".gz") else Path(record["path"]).open("rb")) as stream:
            for molecule in Chem.ForwardSDMolSupplier(stream, sanitize=True, removeHs=False):
                yield None if molecule is None else Chem.MolToSmiles(molecule, isomericSmiles=True)
    else:
        raise ValueError("explicit csv,tsv,parquet or sdf source format required")


def legacy_rows(args, document, admitted):
    import numpy as np
    import pyarrow.parquet as pq
    if not args.source_manifest or not args.source_manifest_sha256:
        raise ValueError("legacy catalogue requires exact source manifest SHA")
    manifest_path = checked_entity(args.source_manifest, args.source_manifest_sha256)
    manifest = json.loads(manifest_path.read_text())
    binding = document.get("catalogue_creation_binding", {})
    if (binding.get("manifest_sha256") != args.source_manifest_sha256
            or binding.get("creation_code_and_inputs_reviewed") is not True
            or not binding.get("creation_receipt") or not document.get("build_sources")):
        raise ValueError("historical catalogue creation-code/source binding is incomplete")
    checked_entity(binding["creation_receipt"]["path"], binding["creation_receipt"]["sha256"])
    expected = manifest["files"][Path(args.source_catalogue).name]["sha256"]
    catalogue = checked_entity(args.source_catalogue, expected)
    if binding.get("structures_sha256") != expected:
        raise ValueError("catalogue approval does not bind actual structures snapshot")
    flags_path = args.source_flags or catalogue.parent / "source_flags.npy"
    keys_path = args.source_keys or catalogue.parent / "keys.npy"
    checked_entity(flags_path, manifest["files"][Path(flags_path).name]["sha256"])
    checked_entity(keys_path, manifest["files"][Path(keys_path).name]["sha256"])
    flags = np.load(flags_path, mmap_mode="r", allow_pickle=False)
    keys = np.load(keys_path, mmap_mode="r", allow_pickle=False)
    if flags.shape != (manifest["rows"],) or keys.shape != flags.shape or flags.dtype.kind != "u":
        raise ValueError("structural membership array shape/dtype mismatch")
    allowed = sum(record["source_flag"] for record in admitted)
    offset = 0
    for batch in pq.ParquetFile(catalogue).iter_batches(columns=["tautomer_inchikey14", "canonical_smiles"], batch_size=8192):
        rows = batch.to_pylist()
        for index, row in enumerate(rows, offset):
            key = keys[index].decode("ascii") if isinstance(keys[index], bytes) else str(keys[index])
            flag = int(flags[index])
            if key != row["tautomer_inchikey14"] or flag <= 0 or flag & ~allowed:
                raise ValueError("unaligned identity/source flags or unreviewed provider membership")
            yield row["canonical_smiles"], flag, key
        offset += len(rows)
    if offset != manifest["rows"]:
        raise ValueError("source catalogue row count mismatch")


def initialize_worker():
    global _worker_context
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from prepare_isomers import Canonicalizer
    _worker_context = (Chem, Descriptors, Lipinski, rdMolDescriptors,
                       rdMolStandardize.LargestFragmentChooser(preferOrganic=True),
                       rdMolStandardize.Uncharger(), Canonicalizer())


def process_structure_batch(rows):
    Chem, Descriptors, Lipinski, descriptors, parent, uncharger, canonicalize = _worker_context
    if len(canonicalize.cache) > 4096:
        canonicalize.cache.clear()
    output = []
    for smiles, flags, expected_key in rows:
        if not isinstance(smiles, str) or not smiles.strip():
            output.append((None, "missing_smiles")); continue
        try:
            with Chem.rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None or not molecule.GetNumAtoms():
                    output.append((None, "invalid_smiles"))
                    continue
                molecule = uncharger.uncharge(parent.choose(molecule))
                atoms = list(molecule.GetAtoms())
                if (Chem.GetFormalCharge(molecule) != 0 or len(Chem.GetMolFrags(molecule)) != 1
                        or any(atom.GetSymbol() not in {"C","H","N","O","P","S","F","Cl","Br","I"}
                               or atom.GetNumRadicalElectrons() for atom in atoms)
                        or not any(atom.GetSymbol() == "C" for atom in atoms)):
                    output.append((None, "charge_elements_components_or_radical"))
                    continue
                # Tautomerization preserves the mass of an isotope-free,
                # uncharged parent. Skip costly enumerations for those
                # structures that cannot satisfy the declared mass range.
                if (expected_key is None and not any(atom.GetIsotope() or atom.GetFormalCharge() for atom in atoms)
                        and not 139.999999 <= descriptors.CalcExactMolWt(molecule) <= 1200.000001):
                    output.append((None, "outside_140_1200_da"))
                    continue
                Chem.RemoveStereochemistry(molecule)
                serialized = Chem.MolToSmiles(molecule, isomericSmiles=False)
                structure = canonicalize(serialized)
                if expected_key is not None and structure.candidate_id != expected_key:
                    raise ValueError("legacy structural identity differs from exact metric identity")
                molecule = Chem.MolFromSmiles(structure.smiles)
            if molecule is None:
                if expected_key is not None:
                    raise ValueError("legacy canonical structure cannot be reparsed")
                output.append((None, "canonical_structure_cannot_be_reparsed"))
                continue
        except Chem.rdchem.MolSanitizeException as error:
            if expected_key is not None:
                raise
            output.append((None, "rdkit_sanitization:" + type(error).__name__))
            continue
        except ValueError as error:
            if expected_key is not None:
                raise
            message = str(error)
            if message.startswith("invalid official normalized_smiles: "):
                output.append((None, "standardized_smiles_cannot_be_reparsed"))
            elif message == "cannot compute canonical InChIKey14":
                output.append((None, "metric_identity_unavailable"))
            else:
                raise
            continue
        mass = float(descriptors.CalcExactMolWt(molecule))
        if not 140.0 <= mass <= 1200.0:
            output.append((None, "outside_140_1200_da"))
            continue
        row = {"candidate_id": structure.candidate_id, "smiles": structure.smiles,
               "formula": descriptors.CalcMolFormula(molecule), "exact_mass": mass,
               "source_flags": int(flags), "logp": float(Descriptors.MolLogP(molecule)),
               "tpsa": float(descriptors.CalcTPSA(molecule)),
               "hbd": int(Lipinski.NumHDonors(molecule)), "hba": int(Lipinski.NumHAcceptors(molecule)),
               "rotatable_bonds": int(Lipinski.NumRotatableBonds(molecule)),
               "rings": int(descriptors.CalcNumRings(molecule)),
               "aromatic_rings": int(descriptors.CalcNumAromaticRings(molecule)),
               "heavy_atoms": int(molecule.GetNumHeavyAtoms()),
               "fraction_csp3": float(descriptors.CalcFractionCSP3(molecule))}
        if any(isinstance(value, float) and not math.isfinite(value) for value in row.values()):
            raise ValueError("nonfinite freshly computed physical descriptor")
        output.append((row, None))
    return output


def structure_batches(rows, workers, batch_size):
    if workers == 1:
        initialize_worker()
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) == batch_size:
                yield process_structure_batch(batch); batch = []
        if batch:
            yield process_structure_batch(batch)
        return
    pending, batch = deque(), []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=initialize_worker) as executor:
        for row in rows:
            batch.append(row)
            if len(batch) == batch_size:
                pending.append(executor.submit(process_structure_batch, batch)); batch = []
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
        if batch:
            pending.append(executor.submit(process_structure_batch, batch))
        while pending:
            yield pending.popleft().result()


PHYSICAL_COLUMNS = ("candidate_id", "smiles", "formula", "exact_mass", "source_flags", "logp", "tpsa",
                    "hbd", "hba", "rotatable_bonds", "rings", "aromatic_rings", "heavy_atoms", "fraction_csp3")


def disk_guard(output, maximum):
    actual = sum(path.stat().st_size for path in Path(output).iterdir() if path.is_file())
    if actual > maximum:
        raise RuntimeError("new asset/intermediate bytes exceeded configured <=5GB cap")
    if shutil.disk_usage(output).free < 40 * 1024**3:
        raise RuntimeError("less than 40GiB free safety space remains")
    return actual


def ingestion_rows(args, document, admitted, connection, statistics):
    pending = []
    if args.raw_source:
        def raw_iterator():
            for record in admitted:
                count = 0
                for text in source_smiles(record):
                    count += 1
                    if args.development_limit and count > args.development_limit:
                        break
                    statistics[f"raw_rows:{record['name']}"] += 1
                    yield text, record["source_flag"], None
                if not count:
                    raise ValueError(f"reviewed source has zero structural rows: {record['name']}")
        iterator = raw_iterator()
    else:
        iterator = legacy_rows(args, document, admitted)
    for text, flag, expected in iterator:
        if not isinstance(text, str) or not text.strip():
            statistics["missing_raw_smiles"] += 1
            continue
        pending.append((text.strip(), flag, expected))
        if len(pending) >= 8192:
            connection.executemany("INSERT INTO raw VALUES(?,?,?) ON CONFLICT(smiles) DO UPDATE SET flags=raw.flags|excluded.flags", pending)
            connection.commit(); pending.clear()
    if pending:
        connection.executemany("INSERT INTO raw VALUES(?,?,?) ON CONFLICT(smiles) DO UPDATE SET flags=raw.flags|excluded.flags", pending)
        connection.commit()
    statistics["unique_raw_smiles"] = connection.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
    event("raw_structure_dedup_complete", unique_raw_smiles=statistics["unique_raw_smiles"])
    yield from connection.execute("SELECT smiles,flags,expected FROM raw ORDER BY smiles")


def insert_structures(connection, records):
    placeholders = ",".join("?" for _ in PHYSICAL_COLUMNS)
    updates = ["source_flags=structures.source_flags|excluded.source_flags"]
    updates += [f"{name}=CASE WHEN excluded.smiles<structures.smiles THEN excluded.{name} ELSE structures.{name} END"
                for name in PHYSICAL_COLUMNS if name not in {"candidate_id", "source_flags"}]
    sql = f"INSERT INTO structures VALUES({placeholders}) ON CONFLICT(candidate_id) DO UPDATE SET " + ",".join(updates)
    connection.executemany(sql, [tuple(record[name] for name in PHYSICAL_COLUMNS) for record in records])
    connection.commit()


def export_assets(connection, output, np_mask):
    import pyarrow as pa
    import pyarrow.parquet as pq
    tier_schema = pa.schema([("candidate_id",pa.string()),("smiles",pa.string()),("formula",pa.string()),
                             ("exact_mass",pa.float64()),("source_flags",pa.uint32()),
                             ("source_qualified_tier",pa.int8())])
    knowledge_schema = pa.schema([("candidate_id",pa.string()),("verified_np_membership",pa.bool_()),
        ("np_source_flags",pa.uint32()),("logp",pa.float32()),("tpsa",pa.float32()),
        ("hbd",pa.int16()),("hba",pa.int16()),("rotatable_bonds",pa.int16()),("rings",pa.int16()),
        ("aromatic_rings",pa.int16()),("heavy_atoms",pa.int16()),("fraction_csp3",pa.float32())])
    counts = Counter()
    with pq.ParquetWriter(output / "clean_pubchem_tier.parquet",tier_schema,compression="zstd") as tiers, \
         pq.ParquetWriter(output / "clean_np_knowledge_table.parquet",knowledge_schema,compression="zstd") as knowledge:
        cursor = connection.execute("SELECT " + ",".join(PHYSICAL_COLUMNS) + " FROM structures ORDER BY exact_mass,candidate_id")
        while batch := cursor.fetchmany(4096):
            tier_rows, knowledge_rows = [], []
            for values in batch:
                record = dict(zip(PHYSICAL_COLUMNS, values))
                flags = record["source_flags"]
                np_flags = flags & np_mask
                tier = 1 if np_flags else (2 if flags & SOURCE_BITS["chebi"] else (3 if flags & SOURCE_BITS["massspecgym"] else 4))
                tier_rows.append({name:record[name] for name in ("candidate_id","smiles","formula","exact_mass","source_flags")} | {"source_qualified_tier":tier})
                knowledge_rows.append({name:record[name] for name in ("candidate_id","logp","tpsa","hbd","hba","rotatable_bonds","rings","aromatic_rings","heavy_atoms","fraction_csp3")} | {"verified_np_membership":bool(np_flags),"np_source_flags":np_flags})
                counts["candidates"] += 1
                counts["verified_np_candidates"] += bool(np_flags)
                for provider, bit in SOURCE_BITS.items():
                    counts[f"candidate_membership:{provider}"] += bool(flags & bit)
            tiers.write_table(pa.Table.from_pylist(tier_rows,schema=tier_schema))
            knowledge.write_table(pa.Table.from_pylist(knowledge_rows,schema=knowledge_schema))
    return dict(counts)


def build(args):
    from prepare_isomers import require_rdkit
    require_rdkit()
    started = time.monotonic()
    document, admitted = admit_sources(args.approved_source_receipts, args.receipts_sha256)
    output = Path(args.output_dir).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("candidate outputs must be outside the source repository")
    if output.exists():
        raise FileExistsError("candidate output directory must be NEW")
    output.mkdir(parents=True,exist_ok=False)
    report = {"status":"building","competition_data_do_not_commit":True,
              "builder_sha256":sha256(Path(__file__)),
              "chemistry_helper_sha256":sha256(Path(__file__).with_name("prepare_isomers.py")),
              "source_receipts_sha256":args.receipts_sha256,"sources":admitted,
              "mode":"raw_source_rebuild" if args.raw_source else "explicitly_bound_legacy_structures",
              "rdkit_version":"2026.03.3","workers":args.workers,
              "contains_pretrained_model_outputs":False,"learned_np_prior_read":False,
              "tier_semantics":{"1":"explicit permissive NP source membership","2":"reviewed ChEBI membership",
                                "3":"reviewed MassSpecGym structure pool membership","4":"other approved structural source"},
              "tier_usage":"retrieval metadata only; never a source-count label shortcut for ranking training",
              "pubchem_name_scope":"compatibility asset name; no blanket PubChem CID coverage claimed",
              "normalization":"largest organic parent; Uncharger; no stereo/isotopes; exact metric identity from returned string",
              "virtual_assets":"not_requested","development_limit":args.development_limit}
    database_path = output / ".build_structures.sqlite"
    connection = sqlite3.connect(database_path)
    statistics = Counter()
    try:
        disk_guard(output,args.max_output_bytes)
        connection.execute("PRAGMA cache_size=-131072")
        connection.execute("CREATE TABLE raw(smiles TEXT PRIMARY KEY,flags INTEGER,expected TEXT) WITHOUT ROWID")
        types = {"candidate_id":"TEXT PRIMARY KEY","smiles":"TEXT","formula":"TEXT","source_flags":"INTEGER",
                 "hbd":"INTEGER","hba":"INTEGER","rotatable_bonds":"INTEGER","rings":"INTEGER",
                 "aromatic_rings":"INTEGER","heavy_atoms":"INTEGER"}
        connection.execute("CREATE TABLE structures(" + ",".join(f"{name} {types.get(name,'REAL')}" for name in PHYSICAL_COLUMNS) + ") WITHOUT ROWID")
        rows = ingestion_rows(args,document,admitted,connection,statistics)
        for index, results in enumerate(structure_batches(rows,args.workers,args.batch_size),1):
            valid = []
            for record, reason in results:
                statistics["unique_inputs_processed"] += 1
                if record is None:
                    statistics[f"filtered:{reason}"] += 1
                else:
                    valid.append(record)
            insert_structures(connection,valid)
            if index == 1 or index % 20 == 0:
                bytes_now = disk_guard(output,args.max_output_bytes)
                event("candidate_build_progress",processed=statistics["unique_inputs_processed"],
                      elapsed_seconds=round(time.monotonic()-started,2),new_bytes=bytes_now)
        row_count = connection.execute("SELECT COUNT(*) FROM structures").fetchone()[0]
        if not row_count:
            raise ValueError("no valid structural candidates within the declared chemistry policy")
        np_mask = sum(record["source_flag"] for record in admitted if record["np_membership"])
        report["counts"] = {**dict(statistics),**export_assets(connection,output,np_mask)}
        connection.close(); connection=None
        database_path.unlink()
        report["files"] = {path.name:{"sha256":sha256(path),"bytes":path.stat().st_size}
                           for path in sorted(output.iterdir()) if path.is_file()}
        report["new_asset_bytes"] = disk_guard(output,args.max_output_bytes)
        report["status"] = "development_sample_not_production" if args.development_limit else "complete"
        return report
    except Exception as error:
        report["status"]="failed"
        report["error_class"]=type(error).__name__
        report["error"]=str(error)
        report["counts"]=dict(statistics)
        raise
    finally:
        if connection is not None:
            connection.close()
        report["elapsed_seconds"]=round(time.monotonic()-started,3)
        json_out(output / "candidate_assets_manifest.json",report)
        event("candidate_build_terminal",status=report["status"],elapsed_seconds=report["elapsed_seconds"])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw-source",action="store_true")
    mode.add_argument("--source-catalogue",type=Path)
    parser.add_argument("--source-manifest",type=Path)
    parser.add_argument("--source-manifest-sha256")
    parser.add_argument("--source-flags",type=Path)
    parser.add_argument("--source-keys",type=Path)
    parser.add_argument("--approved-source-receipts",type=Path,required=True)
    parser.add_argument("--receipts-sha256",required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--max-output-bytes",type=int,default=MAX_NEW_BYTES)
    parser.add_argument("--development-limit",type=int)
    args=parser.parse_args(argv)
    if not 1<=args.workers<=16 or args.batch_size<1 or not 0<args.max_output_bytes<=MAX_NEW_BYTES:
        parser.error("workers1..16, positive batch size, and new-byte cap <=5GB required")
    if args.development_limit is not None and args.development_limit<1:
        parser.error("development limit must be positive")
    build(args)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
