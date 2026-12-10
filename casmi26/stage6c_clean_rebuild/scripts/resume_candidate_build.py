"""Resume a copied, hash-verified raw-only candidate SQLite snapshot.

The failed v3 directory is never written. Only the exact known malformed-SMILES
failure and pinned previous producer are admitted. All sources/permissions are
revalidated before reading own derived structures. Existing committed rows and
counters survive; remaining raw rows retain the identical sorted input order.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import math
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import build_candidate_assets as builder

PRIOR_BUILDER_SHA256="b5452da46ccbc1d08af822b3aad6f66cdb10fc0a42c4f57aa49013222c315718"
FAILURE_PREFIX="invalid official normalized_smiles: "
DATABASE_NAME=".build_structures.sqlite"
MANIFEST_NAME="candidate_assets_manifest.json"
INTEGER_COLUMNS={"source_flags","hbd","hba","rotatable_bonds","rings","aromatic_rings","heavy_atoms"}


def no_journals(path):
    for suffix in ("-journal","-wal","-shm"):
        if Path(str(path)+suffix).exists():raise ValueError("prior database has a journal/WAL companion; no immutable snapshot allowed")


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1",uri=True)


def validate_prior_manifest(prior,args,admitted):
    counts=prior.get("counts",{})
    if (prior.get("status")!="failed" or prior.get("error_class")!="ValueError"
            or not str(prior.get("error","")).startswith(FAILURE_PREFIX)
            or prior.get("builder_sha256")!=PRIOR_BUILDER_SHA256
            or prior.get("mode")!="raw_source_rebuild" or prior.get("development_limit") is not None
            or prior.get("rdkit_version")!="2026.03.3"
            or prior.get("contains_pretrained_model_outputs") is not False
            or prior.get("learned_np_prior_read") is not False):
        raise ValueError("prior snapshot is not the exact admitted raw-only known failure")
    if prior.get("source_receipts_sha256")!=args.receipts_sha256 or prior.get("sources")!=admitted:
        raise ValueError("prior source receipt/admitted sources changed")
    helper=Path(builder.__file__).with_name("prepare_isomers.py")
    if prior.get("chemistry_helper_sha256")!=builder.sha256(helper):raise ValueError("chemistry helper changed since committed prefix")
    if (not isinstance(counts,dict) or any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in counts.values())
            or counts.get("unique_inputs_processed")!=args.expected_processed
            or not 0<args.expected_processed<counts.get("unique_raw_smiles",0)):
        raise ValueError("prior committed input counters are invalid or differ from expected offset")
    allowed_raw={"raw_rows:"+r["name"] for r in admitted}
    if any(counts.get(key,0)<1 for key in allowed_raw) or any(key.startswith("raw_rows:") and key not in allowed_raw for key in counts):
        raise ValueError("prior raw source counters do not match approved providers")
    return Counter(counts)


def validate_database(connection,counts,admitted):
    objects=connection.execute("SELECT type,name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'").fetchall()
    if {row[1] for row in objects}!={"raw","structures"} or any(row[0]!="table" or "WITHOUT ROWID" not in row[2].upper() for row in objects):
        raise ValueError("prior database contains unexpected tables/indexes/views/triggers")
    raw_info=connection.execute("PRAGMA table_info(raw)").fetchall()
    structure_info=connection.execute("PRAGMA table_info(structures)").fetchall()
    if [(x[1],x[2].upper(),x[5]) for x in raw_info]!=[("smiles","TEXT",1),("flags","INTEGER",0),("expected","TEXT",0)]:
        raise ValueError("unexpected raw SQLite schema")
    expected=[(name,"TEXT" if name in {"candidate_id","smiles","formula"} else "INTEGER" if name in INTEGER_COLUMNS else "REAL",int(name=="candidate_id")) for name in builder.PHYSICAL_COLUMNS]
    if [(x[1],x[2].upper(),x[5]) for x in structure_info]!=expected:raise ValueError("unexpected own physical-structure SQLite schema")
    if connection.execute("PRAGMA integrity_check").fetchall()!=[("ok",)]:raise ValueError("prior SQLite integrity check failed")
    raw_count=connection.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
    if raw_count!=counts["unique_raw_smiles"]:raise ValueError("prior raw row count differs from immutable ingestion counters")
    mask=sum(row["source_flag"] for row in admitted)
    invalid=connection.execute("SELECT COUNT(*) FROM raw WHERE typeof(smiles)!='text' OR length(trim(smiles))=0 OR typeof(flags)!='integer' OR flags<=0 OR (flags & ?)!=0 OR expected IS NOT NULL",(~mask,)).fetchone()[0]
    if invalid:raise ValueError("raw snapshot has unapproved provider flags, missing labels or legacy expectations")
    structure_count=0
    cursor=connection.execute("SELECT "+",".join(builder.PHYSICAL_COLUMNS)+" FROM structures")
    while batch:=cursor.fetchmany(8192):
        for values in batch:
            record=dict(zip(builder.PHYSICAL_COLUMNS,values));structure_count+=1
            if (not isinstance(record["candidate_id"],str) or not re.fullmatch(r"[A-Z]{14}",record["candidate_id"])
                    or any(not isinstance(record[name],str) or not record[name] for name in ("smiles","formula"))
                    or not isinstance(record["source_flags"],int) or record["source_flags"]<=0 or record["source_flags"]&~mask):
                raise ValueError("existing structure identity/source scope invalid")
            for name in INTEGER_COLUMNS:
                if not isinstance(record[name],int) or record[name]<0:raise ValueError("existing physical count invalid")
            for name in set(builder.PHYSICAL_COLUMNS)-INTEGER_COLUMNS-{"candidate_id","smiles","formula"}:
                if not isinstance(record[name],(float,int)) or not math.isfinite(record[name]):raise ValueError("existing physical descriptor invalid")
            if not 140<=record["exact_mass"]<=1200 or not 0<=record["fraction_csp3"]<=1:raise ValueError("existing structural chemistry bounds invalid")
    filtered=sum(value for key,value in counts.items() if key.startswith("filtered:"))
    if structure_count>counts["unique_inputs_processed"]-filtered:raise ValueError("existing structures exceed committed valid inputs")
    return {"raw_rows":raw_count,"existing_structures":structure_count}


def protect_raw(action,first,second,database,source):
    denied={sqlite3.SQLITE_ATTACH,sqlite3.SQLITE_DETACH,sqlite3.SQLITE_CREATE_TABLE,sqlite3.SQLITE_DROP_TABLE,
            sqlite3.SQLITE_ALTER_TABLE,sqlite3.SQLITE_CREATE_TRIGGER,sqlite3.SQLITE_DROP_TRIGGER,sqlite3.SQLITE_CREATE_VIEW,sqlite3.SQLITE_DROP_VIEW}
    if action in denied or (action in {sqlite3.SQLITE_INSERT,sqlite3.SQLITE_UPDATE,sqlite3.SQLITE_DELETE} and first!="structures"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def resume(args):
    from prepare_isomers import require_rdkit
    require_rdkit();started=time.monotonic()
    core=Path(builder.__file__).resolve();builder.checked_entity(core,args.expected_builder_sha256)
    prior_dir=Path(args.prior_dir).resolve(strict=True);database=prior_dir/DATABASE_NAME;manifest=prior_dir/MANIFEST_NAME
    if prior_dir.is_relative_to(core.parents[1]):raise ValueError("prior data cannot reside in source repository")
    if {p.name for p in prior_dir.iterdir()}!={DATABASE_NAME,MANIFEST_NAME}:raise ValueError("prior directory must contain only the failed manifest and committed SQLite")
    if database.is_symlink() or manifest.is_symlink():raise ValueError("prior snapshot must consist of regular files")
    no_journals(database)
    builder.checked_entity(manifest,args.prior_manifest_sha256);builder.checked_entity(database,args.prior_sqlite_sha256)
    document,admitted=builder.admit_sources(args.approved_source_receipts,args.receipts_sha256)
    prior=__import__('json').loads(manifest.read_text(encoding="utf-8"))
    statistics=validate_prior_manifest(prior,args,admitted)
    original=readonly(database)
    try:scope=validate_database(original,statistics,admitted)
    finally:original.close()
    output=Path(args.output_dir).resolve()
    if output.exists():raise FileExistsError("resume output directory must be NEW")
    if output.is_relative_to(core.parents[1]) or output.is_relative_to(prior_dir) or prior_dir.is_relative_to(output):
        raise ValueError("new candidate data must be outside source and prior directories")
    output.mkdir(parents=True,exist_ok=False);builder.disk_guard(output,args.max_output_bytes)
    stage_database=output/DATABASE_NAME
    shutil.copyfile(database,stage_database)
    builder.checked_entity(stage_database,args.prior_sqlite_sha256)
    no_journals(database);builder.checked_entity(database,args.prior_sqlite_sha256)
    report=copy.deepcopy(prior)
    for name in ("error","error_class","files","new_asset_bytes","elapsed_seconds"):report.pop(name,None)
    report.update(status="building",builder_sha256=args.expected_builder_sha256,resume_producer_sha256=builder.sha256(__file__),
        workers=args.workers,source_receipts_sha256=args.receipts_sha256,sources=admitted,
        resume_lineage={"prior_manifest_sha256":args.prior_manifest_sha256,"prior_sqlite_sha256":args.prior_sqlite_sha256,
            "prior_builder_sha256":PRIOR_BUILDER_SHA256,"committed_prefix_inputs":args.expected_processed,
            "prior_raw_rows":scope["raw_rows"],"prior_structures":scope["existing_structures"],
            "input_order":"SELECT smiles,flags,expected FROM raw ORDER BY smiles LIMIT -1 OFFSET ?",
            "prior_directory_written":False,"raw_ingestion_repeated":False,"raw_table_write_protected":True})
    connection=sqlite3.connect(stage_database)
    try:
        connection.execute("PRAGMA cache_size=-131072");connection.set_authorizer(protect_raw)
        rows=connection.execute("SELECT smiles,flags,expected FROM raw ORDER BY smiles LIMIT -1 OFFSET ?",(args.expected_processed,))
        for index,results in enumerate(builder.structure_batches(rows,args.workers,args.batch_size),1):
            valid=[];delta=Counter()
            for record,reason in results:
                delta["unique_inputs_processed"]+=1
                if record is None:delta["filtered:"+str(reason)]+=1
                else:valid.append(record)
            builder.insert_structures(connection,valid)
            statistics.update(delta)
            if index==1 or index%20==0:
                size=builder.disk_guard(output,args.max_output_bytes)
                builder.event("candidate_resume_progress",processed=statistics["unique_inputs_processed"],resumed_inputs=statistics["unique_inputs_processed"]-args.expected_processed,
                    elapsed_seconds=round(time.monotonic()-started,2),new_bytes=size)
        if statistics["unique_inputs_processed"]!=scope["raw_rows"] or connection.execute("SELECT COUNT(*) FROM raw").fetchone()[0]!=scope["raw_rows"]:
            raise ValueError("resumed raw input coverage/count changed")
        if connection.execute("SELECT COUNT(*) FROM structures").fetchone()[0]<scope["existing_structures"]:raise ValueError("resume lost an existing committed structural identity")
        np_mask=sum(row["source_flag"] for row in admitted if row["np_membership"])
        counts=builder.export_assets(connection,output,np_mask)
        expected_files={"clean_pubchem_tier.parquet","clean_np_knowledge_table.parquet"}
        if not expected_files<={p.name for p in output.iterdir()} or any((output/name).stat().st_size==0 for name in expected_files):raise ValueError("export did not complete both assets")
        import pyarrow.parquet as pq
        if any(pq.ParquetFile(output/name).metadata.num_rows!=counts["candidates"] for name in expected_files):raise ValueError("exported candidate/physical tables have inconsistent coverage")
        builder.checked_entity(core,args.expected_builder_sha256);no_journals(database);builder.checked_entity(database,args.prior_sqlite_sha256)
        report["counts"]={**dict(statistics),**counts}
        connection.close();connection=None
        # The only deletion is our own known staging copy, after both verified exports.
        if stage_database.parent!=output or stage_database.name!=DATABASE_NAME:raise AssertionError("unexpected staging database deletion target")
        stage_database.unlink()
        report["files"]={name:{"sha256":builder.sha256(output/name),"bytes":(output/name).stat().st_size} for name in sorted(expected_files)}
        report["new_asset_bytes"]=builder.disk_guard(output,args.max_output_bytes)
        report["status"]="complete"
        return report
    except Exception as error:
        report.update(status="failed",error_class=type(error).__name__,error=str(error),counts=dict(statistics))
        raise
    finally:
        if connection is not None:connection.close()
        report["elapsed_seconds"]=round(time.monotonic()-started,3)
        builder.json_out(output/MANIFEST_NAME,report)
        builder.event("candidate_resume_terminal",status=report["status"],elapsed_seconds=report["elapsed_seconds"])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prior-dir","approved-source-receipts","output-dir"):parser.add_argument("--"+name,type=Path,required=True)
    for name in ("prior-manifest-sha256","prior-sqlite-sha256","expected-builder-sha256","receipts-sha256"):parser.add_argument("--"+name,required=True)
    parser.add_argument("--expected-processed",type=int,default=377600);parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--batch-size",type=int,default=256);parser.add_argument("--max-output-bytes",type=int,default=builder.MAX_NEW_BYTES)
    args=parser.parse_args(argv)
    if not 1<=args.workers<=16 or args.expected_processed<1 or args.batch_size<1 or not 0<args.max_output_bytes<=builder.MAX_NEW_BYTES:parser.error("invalid bounded resume configuration")
    resume(args);return 0


if __name__=="__main__":raise SystemExit(main())
