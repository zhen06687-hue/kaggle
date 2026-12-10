"""Confirm selected upstream-training NP membership from an admitted raw COCONUT CSV.

Raw InChIKey14 is only a cheap screening index. Every admitted member is checked
again using the pinned competition identity. This is a conservative membership
lower bound: raw-key mismatches can miss tautomer aliases; they are not negatives.
No NPScore, model outputs, or non-structural CSV value columns are read.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import time

from build_candidate_assets import checked_entity, event, json_out, sha256

KEY_PATTERN=re.compile(r"^[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?$")
KEY_COLUMNS=("standard_inchi_key","standard_inchikey","inchikey","inchi_key")


def read_keys(path,expected,allow_split=False):
    path=checked_entity(path,expected)
    text=path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        values=json.loads(text)
    elif allow_split and text.lstrip().startswith("{"):
        doc=json.loads(text)
        if not isinstance(doc.get("tuning"),list) or not isinstance(doc.get("assessment"),list):
            raise ValueError("holdout JSON requires explicit tuning and assessment lists")
        values=doc["tuning"]+doc["assessment"]
    else:
        values=text.splitlines()
    if not isinstance(values,list) or any(not isinstance(key,str) or not re.fullmatch(r"[A-Z]{14}",key) for key in values):
        raise ValueError("identity list must contain canonical uppercase InChIKey14 only")
    if len(values)!=len(set(values)):
        raise ValueError("identity list contains duplicates")
    return set(values)


def admit_coconut(receipt_path,receipt_sha):
    document=json.loads(checked_entity(receipt_path,receipt_sha).read_text(encoding="utf-8-sig"))
    if document.get("approved") is not True or not document.get("review_reference"):
        raise ValueError("explicit source approval and review reference required")
    sources=[row for row in document.get("sources",[]) if row.get("name")=="coconut"]
    if len(sources)!=1:
        raise ValueError("exactly one reviewed COCONUT source required")
    source=sources[0]
    if (source.get("format")!="csv" or source.get("license_id")!="CC0-1.0"
            or source.get("np_membership") is not True
            or any(source.get(key) is not True for key in ("license_reviewed","training_allowed","redistribution_allowed"))):
        raise ValueError("COCONUT structural CC0 membership receipt incomplete")
    if any(not str(source.get(key,"")).startswith("https://") for key in ("provenance_url","license_url")):
        raise ValueError("source and license URLs required")
    evidence=source.get("license_evidence",source.get("snapshot_metadata",{}).get("license_evidence",[]))
    if not evidence:
        raise ValueError("primary license evidence required")
    for proof in evidence+source.get("conversion_receipts",[]):
        checked_entity(proof["path"],proof["sha256"])
    path=checked_entity(source["path"],source["sha256"])
    return source,path


def resolve_columns(path,smiles_column,key_column=None):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        header=next(csv.reader(stream))
    if len(set(header))!=len(header):
        raise ValueError("duplicate raw CSV column names")
    if smiles_column not in header:
        raise ValueError("reviewed SMILES column absent from raw CSV")
    if key_column is None:
        matches=[name for name in header if name.lower() in KEY_COLUMNS]
        if len(matches)!=1:
            raise ValueError("ambiguous/missing raw InChIKey column; provide --raw-key-column")
        key_column=matches[0]
    if key_column not in header or key_column==smiles_column:
        raise ValueError("raw key and SMILES columns must be distinct existing columns")
    return key_column,smiles_column


def confirmed_members(rows,training_keys,holdout_keys,canonicalizer):
    if training_keys & holdout_keys:
        raise ValueError("upstream training identities overlap protected holdout")
    counts=Counter(); confirmed=set(); raw_matches=set(); mismatches=[]
    for raw_key,smiles in rows:
        counts["raw_rows_scanned"]+=1
        raw_key=raw_key.strip() if isinstance(raw_key,str) else ""
        if not KEY_PATTERN.fullmatch(raw_key):
            counts["malformed_or_missing_raw_keys"]+=1
            continue
        prefix=raw_key[:14]
        if prefix not in training_keys:
            continue
        counts["raw_key_matching_rows"]+=1;raw_matches.add(prefix)
        try:
            identity=canonicalizer(smiles).candidate_id
        except ValueError:
            counts["matching_smiles_invalid"]+=1
            continue
        if identity!=prefix:
            counts["raw_key_metric_identity_mismatch_rows"]+=1
            if len(mismatches)<20:
                mismatches.append({"raw_key14":prefix,"computed_metric_id":identity})
            continue
        if identity in holdout_keys:
            raise ValueError("protected holdout passed training membership filter")
        confirmed.add(identity);counts["confirmed_matching_rows"]+=1
    counts.update(raw_key_matched_training_identities=len(raw_matches),
                  verified_training_np_identities=len(confirmed),
                  training_identities_without_confirmed_membership=len(training_keys-confirmed))
    return confirmed,dict(counts),mismatches


def csv_rows(path,key_column,smiles_column):
    import pyarrow as pa
    import pyarrow.csv as pacsv
    columns=[key_column,smiles_column]
    with pa.input_stream(str(path)) as stream:
        reader=pacsv.open_csv(stream,read_options=pacsv.ReadOptions(block_size=8*1024*1024),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(include_columns=columns,column_types={key:pa.string() for key in columns}))
        for batch in reader:
            yield from zip(batch.column(0).to_pylist(),batch.column(1).to_pylist())


def build(args):
    from prepare_isomers import Canonicalizer,require_rdkit
    require_rdkit();started=time.monotonic()
    source,path=admit_coconut(args.approved_source_receipts,args.receipts_sha256)
    training=read_keys(args.training_key_file,args.training_key_sha256)
    holdout=read_keys(args.holdout_key_file,args.holdout_sha256,allow_split=True)
    if not training:
        raise ValueError("selected upstream training identity list is empty")
    if training & holdout:
        raise ValueError("upstream training identities overlap protected holdout")
    key_column,smiles_column=resolve_columns(path,source["smiles_column"],args.raw_key_column)
    output=Path(args.output_dir).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("private identity output must be outside source repository")
    if output.exists():
        raise FileExistsError("output directory must be NEW")
    output.mkdir(parents=True)
    canonicalizer=Canonicalizer()
    verified,counts,mismatches=confirmed_members(csv_rows(path,key_column,smiles_column),training,holdout,canonicalizer)
    keys_path=output/"verified_training_np_ids.json";json_out(keys_path,sorted(verified))
    manifest={"schema_version":1,"status":"complete","competition_data_do_not_commit":True,
        "builder_sha256":sha256(Path(__file__)),"chemistry_helper_sha256":sha256(Path(__file__).with_name("prepare_isomers.py")),
        "rdkit_version":"2026.03.3","receipts_sha256":args.receipts_sha256,
        "source":{"name":"coconut","sha256":source["sha256"],"provenance_url":source["provenance_url"],"license_id":source["license_id"]},
        "raw_columns_read":[key_column,smiles_column],"training_keys_sha256":args.training_key_sha256,
        "holdout_keys_sha256":args.holdout_sha256,"selected_upstream_training_identities":len(training),
        "protected_holdout_identities":len(holdout),"counts":counts,"raw_key_metric_mismatch_examples":mismatches,
        "files":{keys_path.name:{"sha256":sha256(keys_path),"count":len(verified)}},
        "membership_scope":"Conservative confirmed COCONUT membership only; raw-key screen can miss metric-tautomer aliases. Unmatched IDs are unknown, not NP negatives.",
        "raw_key_alone_never_accepted":True,"learned_np_score_read":False,
        "holdout_excluded":True,"elapsed_seconds":round(time.monotonic()-started,3)}
    json_out(output/"training_np_membership_manifest.json",manifest)
    event("verified_training_np_complete",**counts,keys_sha256=sha256(keys_path))
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-source-receipts",type=Path,required=True)
    parser.add_argument("--receipts-sha256",required=True)
    parser.add_argument("--training-key-file",type=Path,required=True)
    parser.add_argument("--training-key-sha256",required=True)
    parser.add_argument("--holdout-key-file",type=Path,required=True)
    parser.add_argument("--holdout-sha256",required=True)
    parser.add_argument("--raw-key-column")
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args(argv);build(args);return 0


if __name__=="__main__":
    raise SystemExit(main())
