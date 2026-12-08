"""Post-evaluation alignment tests on explicit tiny synthetic fixtures only."""
from copy import deepcopy
import csv
import hashlib
import hmac
import json
from pathlib import Path

import pytest

from src.evaluation.stage5_reference_cohort_audit import (AUTHOR_COMMIT, COHORTS, METHODS, OOF_FIELDS,
    VIEWS, audit_reference_cohorts, export_private_ownfold_index, load_ownfold_queries, load_reference_bundle, load_verified_oof,
    metrics, sha)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def key(i):
    return chr(65 + i) * 14


def reference_fixture(root):
    root.mkdir(parents=True)
    msg, labels = root / "MSG.tsv", root / "labels.tsv"
    msg.write_text("explicit synthetic reference fixture\n")
    labels.write_text("explicit synthetic author-label fixture\n")
    sets, flags = {}, {}
    for index, cohort in enumerate(COHORTS):
        # Some empty, some full and some half cohorts exercise all denominator cases.
        keys = {key(i) for i in range(5) if (i + index) % 2 == 0} if index % 3 else set()
        path = root / (cohort + ".ik14.txt")
        path.write_text("".join(value + "\n" for value in sorted(keys)))
        for value in keys:
            flags.setdefault(value, []).append(cohort)
        sets[cohort] = {"file": path.name, "sha256": sha(path), "unique_official_ik14": len(keys),
            "scope": "public_reference_not_exact_checkpoint_training_identity_manifest", "description": "synthetic fixture only"}
    matrix = root / "matrix.tsv"
    matrix.write_text("official_ik14\treference_cohorts\n" + "".join(value + "\t" + ",".join(sorted(names)) + "\n" for value, names in sorted(flags.items())))
    audit = root / "audit.json"
    write_json(audit, {"status": "PUBLIC_MSG_REFERENCE_MEMBERSHIP_DERIVED",
        "exact_historical_checkpoint_training_identity_manifest_available": False,
        "heldout_competition_data_read": False, "author_code_commit": AUTHOR_COMMIT,
        "identity": {"metric_version": 14, "rdkit": "2026.03.3"},
        "primary_source": {"url": "https://example.invalid/synthetic-fixture", "actual_sha256": sha(msg), "bytes": msg.stat().st_size},
        "author_source_files_sha256": {"data/spec_datasets/msg/labels.tsv": sha(labels)},
        "sets": sets, "membership_matrix": {"file": matrix.name, "actual_sha256": sha(matrix), "unique_official_ik14": len(flags)}})
    return audit, msg, labels


def cv_fixture(root):
    root.mkdir(parents=True)
    hmac_key = root / "private/oof_hmac_key"; hmac_key.parent.mkdir(); hmac_key.write_bytes(bytes(range(32)))
    contexts, all_rows = [], []
    for fold in range(5):
        records = []
        for is_np, molecule in ((True, fold), (False, fold + 5)):
            query = f"actual-fixture-query-{molecule}"
            # One missing truth, one empty NP pool. They cannot be dropped.
            missing, empty = is_np and fold == 0, is_np and fold == 1
            candidate_keys = [] if empty else [key(molecule) if not missing else key(20), key(21)]
            candidates = [{"key": value, "features": {"forward_any_available": int(i == 0), "pubchem_pmid_available": 0}}
                for i, value in enumerate(candidate_keys)]
            for view in ("EXPANDED", *VIEWS) if is_np else ("EXPANDED",):
                record = {"query_id": query, "molecule_key": key(molecule), "fold": fold, "outer_fold": fold,
                    "np_eligible": is_np, "view": view, "labels": [int(value == key(molecule)) for value in candidate_keys],
                    "features": {"feature_names": ["forward_any_available", "pubchem_pmid_available"], "candidates": candidates}}
                records.append(record)
                for method in METHODS:
                    rank = None if missing or empty else (2 if method == "lgbm_without_forward" else 1)
                    all_rows.append({"query_id_hash": hmac.new(hmac_key.read_bytes(), query.encode(), hashlib.sha256).hexdigest(),
                        "fold": fold, "view": view, "method": method, "rank": rank, "rr": 0. if rank is None else 1./rank,
                        "np_eligible": is_np, "candidate_count": len(candidates), "truth_in_shortlist": not missing and not empty,
                        "guard_applied": False, "forward_candidates": int(not empty), "pmid_candidates": 0})
        path = root / f"outer_{fold}.json"; write_json(path, records)
        contexts.append({"fold": fold, "records": path.name, "sha256": sha(path)})
    cv_input = root / "cv_input.json"
    write_json(cv_input, {"format": "casmi26-stage5-outer-context-input-v1", "contexts": contexts,
        "expected_molecules": 10, "expected_np": 5})
    oof = root / "anonymous_oof.csv"
    with oof.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OOF_FIELDS); writer.writeheader(); writer.writerows(all_rows)
    methods = {}
    for method in METHODS:
        selected = [row for row in all_rows if row["method"] == method]
        methods[method] = {"expanded": metrics(row for row in selected if row["view"] == "EXPANDED"),
            "np": {"views": {view: metrics(row for row in selected if row["view"] == view) for view in VIEWS}}}
    report = root / "stage5_cv_report.json"
    write_json(report, {"status": "STAGE5_OUTER_FOLD_RANKERS_EVALUATED", "full_five_fold_scored": True,
        "development": True, "validation_molecules": 10, "natural_product_molecules": 5,
        "anonymous_oof_sha256": sha(oof), "methods": methods})
    return cv_input, report, oof, hmac_key


def refresh_oof_report(oof, report):
    value = json.loads(report.read_text()); value["anonymous_oof_sha256"] = sha(oof); write_json(report, value)


def mutate_csv(oof, mutate):
    with oof.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    mutate(rows)
    with oof.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OOF_FIELDS); writer.writeheader(); writer.writerows(rows)


def test_full_post_evaluation_audit_retains_missing_truth_empty_pools_and_all_methods(tmp_path):
    membership, msg, labels = reference_fixture(tmp_path / "references")
    cv_input, cv_report, oof, hmac_key = cv_fixture(tmp_path / "cv")
    context_paths = [cv_input.parent / entry["records"] for entry in json.loads(cv_input.read_text())["contexts"]]
    protected = {path: sha(path) for path in (membership, msg, labels, cv_input, cv_report, oof, hmac_key, *context_paths)}
    report = audit_reference_cohorts(cv_input=cv_input, cv_report=cv_report, anonymous_oof=oof,
        hmac_key=hmac_key, membership_audit=membership, msg_tsv=msg, author_labels=labels,
        output=tmp_path / "audit", include_expanded=True, development=True, reference_audit_sha256=sha(membership))
    assert len(report["cohorts"]) == 11
    assert report["verified_anonymous_oof"]["verified_rows"] == 25 * len(METHODS)
    for cohort in COHORTS:
        parts = report["cohorts"][cohort]["NP"]
        assert sum(value["molecules"] for value in parts.values()) == 5
        assert sum(value["methods"]["cosine_only"]["views"][VIEWS[0]]["missing_truth_molecules"] for value in parts.values()) == 2
        for value in parts.values():
            assert set(value["methods"]) == set(METHODS)
    empty = report["cohorts"][COHORTS[0]]["NP"]["seen_reference"]
    assert empty["molecules"] == 0 and empty["methods"]["cosine_only"]["views"][VIEWS[0]]["mrr_at_25"] is None
    assert not report["model_fit_or_inference_executed"] and not report["cohort_flags_added_to_features_or_fit"]
    assert all(sha(path) == before for path, before in protected.items())
    public = (tmp_path / "audit/stage5_reference_cohort_report.json").read_text()
    assert "actual-fixture-query" not in public and key(0) not in public


@pytest.mark.parametrize("mutation,match", [
    (lambda rows: rows.append(dict(rows[0])), "Duplicate anonymous"),
    (lambda rows: rows.pop(), "every method"),
    (lambda rows: rows[0].update(query_id_hash="0" * 64), "genuine HMAC"),
    (lambda rows: rows[0].update(fold="4"), "molecular fold"),
    (lambda rows: rows[0].update(rank="1", rr="1.0"), "Missing truth"),
    (lambda rows: rows[0].update(rr="0.5"), "reciprocal rank"),
    (lambda rows: rows[0].update(np_eligible="False"), "private feature record"),
])
def test_corrupt_or_incomplete_oof_cannot_produce_a_cohort_report(tmp_path, mutation, match):
    cv_input, report, oof, hmac_key = cv_fixture(tmp_path / "cv")
    private, _ = load_ownfold_queries(cv_input, development=True)
    mutate_csv(oof, mutation); refresh_oof_report(oof, report)
    with pytest.raises(ValueError, match=match):
        load_verified_oof(oof, report, hmac_key, private, development=True)


def test_wrong_hmac_key_and_unpinned_output_sha_rejected(tmp_path):
    cv_input, report, oof, hmac_key = cv_fixture(tmp_path / "cv")
    private, _ = load_ownfold_queries(cv_input, development=True)
    hmac_key.write_bytes(b"x" * 32)
    with pytest.raises(ValueError, match="genuine HMAC"):
        load_verified_oof(oof, report, hmac_key, private, development=True)
    oof.write_text(oof.read_text() + "\n")
    with pytest.raises(ValueError, match="completed CV report SHA"):
        load_verified_oof(oof, report, hmac_key, private, development=True)


def test_private_truth_labels_and_cohort_features_are_verified(tmp_path):
    cv_input, _, _, _ = cv_fixture(tmp_path / "cv")
    spec = json.loads(cv_input.read_text()); path = cv_input.parent / spec["contexts"][0]["records"]
    values = json.loads(path.read_text()); values[0]["labels"][0] = 1
    write_json(path, values); spec["contexts"][0]["sha256"] = sha(path); write_json(cv_input, spec)
    with pytest.raises(ValueError, match="literal truth identity"):
        load_ownfold_queries(cv_input, development=True)
    values[0]["labels"][0] = 0
    values[0]["features"]["feature_names"].append("whole_msg15")
    write_json(path, values); spec["contexts"][0]["sha256"] = sha(path); write_json(cv_input, spec)
    with pytest.raises(ValueError, match="cohort flags"):
        load_ownfold_queries(cv_input, development=True)


def test_source_archive_and_derived_set_byte_binding_is_mandatory(tmp_path):
    audit, msg, labels = reference_fixture(tmp_path / "references")
    original = sha(audit)
    msg.write_text("other primary source")
    with pytest.raises(ValueError, match="MSG reference archive"):
        load_reference_bundle(audit, msg_tsv=msg, author_labels=labels, expected_audit_sha256=original)
    msg.write_text("explicit synthetic reference fixture\n")
    first = audit.parent / json.loads(audit.read_text())["sets"][COHORTS[0]]["file"]
    first.write_text(key(0) + "\n")
    with pytest.raises(ValueError, match="set changed"):
        load_reference_bundle(audit, msg_tsv=msg, author_labels=labels, expected_audit_sha256=original)


def test_formal_mode_does_not_accept_development_population(tmp_path):
    cv_input, _, _, _ = cv_fixture(tmp_path / "cv")
    with pytest.raises(ValueError, match="full 1250/250"):
        load_ownfold_queries(cv_input)


def test_actual_matrix_style_repeated_alias_cohort_tokens_are_not_new_molecular_ids(tmp_path):
    audit, msg, labels = reference_fixture(tmp_path / "references")
    value = json.loads(audit.read_text()); matrix = audit.parent / value["membership_matrix"]["file"]
    text = matrix.read_text(); rows = text.splitlines()
    key_value, cohorts = rows[1].split("\t")
    names = cohorts.split(","); names.append(names[0]); rows[1] = key_value + "\t" + ",".join(sorted(names))
    matrix.write_text("\n".join(rows) + "\n")
    value["membership_matrix"]["actual_sha256"] = sha(matrix); write_json(audit, value)
    _, proof = load_reference_bundle(audit, msg_tsv=msg, author_labels=labels, expected_audit_sha256=sha(audit))
    assert proof["duplicate_cohort_tokens_from_same_literal_ik14_source_aliases"] == 1


def test_private_ownfold_export_matches_direct_full_context_audit_without_feature_matrix_transfer(tmp_path):
    membership, msg, labels = reference_fixture(tmp_path / "references")
    cv_input, cv_report, oof, hmac_key = cv_fixture(tmp_path / "cv")
    index = tmp_path / "private_ownfold.json"
    receipt = export_private_ownfold_index(cv_input=cv_input, cv_report=cv_report, anonymous_oof=oof,
        output=index, development=True)
    assert receipt["query_views"] == 25 and receipt["contains_private_truth_identities_do_not_publish"]
    direct, _ = load_ownfold_queries(cv_input, development=True)
    minimal, _ = load_ownfold_queries(cv_input, development=True, ownfold_index=index, ownfold_index_sha256=sha(index))
    assert minimal == direct
    # Prove the controller path needs no original large context files.
    for entry in json.loads(cv_input.read_text())["contexts"]:
        (cv_input.parent / entry["records"]).unlink()
    report = audit_reference_cohorts(cv_input=cv_input, cv_report=cv_report, anonymous_oof=oof,
        hmac_key=hmac_key, membership_audit=membership, msg_tsv=msg, author_labels=labels,
        output=tmp_path / "audit", development=True, reference_audit_sha256=sha(membership),
        ownfold_index=index, ownfold_index_sha256=sha(index))
    assert report["verified_anonymous_oof"]["verified_rows"] == 350
    with pytest.raises(ValueError, match="exact actual SHA"):
        load_ownfold_queries(cv_input, development=True, ownfold_index=index, ownfold_index_sha256="0" * 64)
