"""Post-evaluation reference-membership stratification; never a feature input.

Public MSG snapshots and author-bundled labels are reference identity sets,
not exact historical checkpoint training manifests. This module joins literal
already-verified official IK14 values to independently pinned reference sets.
It neither canonicalizes a new identity nor fits/re-scores any model.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import math
from pathlib import Path
import re


FORMAT = "casmi26-stage5-post-evaluation-reference-cohorts-v1"
PINNED_REFERENCE_AUDIT_SHA256 = "3c5d32c0d23fa1d0a69ca060cfe8e42ba639ca310d0ede30c7e071ac99047345"
AUTHOR_COMMIT = "e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6"
VIEWS = ("NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3")
WEIGHTS = dict(zip(VIEWS, (.17, .50, .33)))
METHODS = ("stage2_only", "cosine_only", "fingerprint_only", "forward_only", "pubchem_prior_only",
    "fixed_prior", "fixed_prior_lib_guard", "lgbm_without_guard", "lgbm_lib_guard",
    "catboost_without_guard", "catboost_lib_guard", "lgbm_catboost_mean_lib_guard",
    "lgbm_without_forward", "lgbm_without_pubchem")
OOF_FIELDS = ("query_id_hash", "fold", "view", "method", "rank", "rr", "np_eligible",
    "candidate_count", "truth_in_shortlist", "guard_applied", "forward_candidates", "pmid_candidates")
COHORTS = ("whole_msg15", "msg15_source_train", "msg15_source_val", "msg15_source_test",
    "msg15_source_train_or_val", "msg15_known_ce_source_train", "msg15_simulation_known_ce_whole",
    "msg15_simulation_known_ce_source_train", "msg15_simulation_known_ce_source_train_or_val",
    "msg15_train_declared_iceberg_conditions", "author_bundled_msg_labels_whole")
IK14 = re.compile(r"[A-Z]{14}")
HEX = re.compile(r"[a-f0-9]{64}")
FORBIDDEN_FEATURE_TOKENS = ("reference_cohort", "seen_reference", "unseen_reference",
    "pretraining_membership", "checkpoint_exposure", *COHORTS)
CAVEATS = (
    "Seen/unseen means literal identity membership/non-membership in the named public reference snapshot; it does not establish exact historical checkpoint optimization, validation selection, or spectrum exposure.",
    "The 11 overlapping reference cohorts are separate descriptive partitions, not mutually exclusive classes. Do not average their scores as an independent sample.",
    "Small cohorts (fewer than 50 molecules) cannot support a stable generalization or causal exposure claim. Whole-MSG and author-label unseen-reference denominators are reported explicitly.",
    "Expanded seen/unseen groups may have very different NP/non-NP acquisition mixtures; their composition is reported and is not a causal simulator-exposure comparison.",
    "All comparisons retain the full cohort denominator. Missing truth, empty pools, unavailable channel predictions and rank>25 are scored as zero; rows are never deleted to improve MRR.",
    "Forward/no-forward comparisons share the generated shortlist; the no-forward tree is a feature-removal refit, not regeneration of a candidate pool without simulator-related selection.",
    "This audit occurs after the frozen evaluation. Membership flags are not appended to feature records, ranker matrices, training inputs or production inputs, and no fit or inference is run here.",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_evidence(path):
    path = Path(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}


def read_json(path):
    return json.loads(Path(path).read_text())


def _safe_member(root, relative):
    value = Path(relative)
    require(not value.is_absolute() and ".." not in value.parts and value.parts,
        "Reference/member path must be a safe relative archive path")
    path = Path(root) / value
    require(path.is_file(), "Pinned reference/member file is missing")
    return path


def _keys_file(path):
    keys = Path(path).read_text().splitlines()
    require(all(IK14.fullmatch(key) for key in keys), "Reference sets require literal verified uppercase IK14 values")
    require(keys == sorted(set(keys)), "Reference IK14 files must be unique and sorted; no fuzzy/alias normalization")
    return frozenset(keys)


def load_reference_bundle(audit_path, *, msg_tsv, author_labels,
        expected_audit_sha256=PINNED_REFERENCE_AUDIT_SHA256):
    """Verify primary archive bytes, all 11 derived sets and their exact matrix."""
    audit_path = Path(audit_path)
    require(sha(audit_path) == expected_audit_sha256, "Public reference audit SHA differs from the pinned derivation")
    audit = read_json(audit_path)
    require(audit.get("status") == "PUBLIC_MSG_REFERENCE_MEMBERSHIP_DERIVED"
        and audit.get("exact_historical_checkpoint_training_identity_manifest_available") is False
        and audit.get("heldout_competition_data_read") is False,
        "Only independently derived public-reference membership audit is supported")
    require(audit.get("author_code_commit") == AUTHOR_COMMIT, "Author source commit differs from the audited reference")
    identity = audit.get("identity", {})
    require(identity.get("metric_version") == 14 and identity.get("rdkit") == "2026.03.3",
        "Reference identities differ from the official literal identity derivation")
    primary = audit["primary_source"]
    require(sha(msg_tsv) == primary["actual_sha256"] and Path(msg_tsv).stat().st_size == primary["bytes"],
        "Actual MSG reference archive differs from its derivation SHA/size")
    labels_sha = audit["author_source_files_sha256"]["data/spec_datasets/msg/labels.tsv"]
    require(sha(author_labels) == labels_sha, "Actual author-bundled labels differ from the pinned source bytes")
    require(set(audit["sets"]) == set(COHORTS), "The exact 11 audited reference cohorts are required")
    sets, receipts = {}, {}
    for name in COHORTS:
        declaration = audit["sets"][name]
        require(declaration.get("scope") == "public_reference_not_exact_checkpoint_training_identity_manifest",
            "A reference cohort cannot be relabelled as exact historical training exposure")
        path = _safe_member(audit_path.parent, declaration["file"])
        require(sha(path) == declaration["sha256"], "Reference IK14 set changed from its bound SHA")
        keys = _keys_file(path)
        require(len(keys) == declaration["unique_official_ik14"], "Reference set identity count differs from its receipt")
        sets[name], receipts[name] = keys, {**declaration, "actual_file": file_evidence(path)}
    matrix_info = audit["membership_matrix"]
    matrix_path = _safe_member(audit_path.parent, matrix_info["file"])
    require(sha(matrix_path) == matrix_info["actual_sha256"], "Public reference membership matrix SHA changed")
    matrix, duplicate_alias_tokens = {}, 0
    with matrix_path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        require(reader.fieldnames == ["official_ik14", "reference_cohorts"], "Unexpected public reference matrix fields")
        for row in reader:
            key = row["official_ik14"]
            names = row["reference_cohorts"].split(",")
            require(IK14.fullmatch(key) and key not in matrix, "Duplicate or invalid literal matrix identity")
            # The original derivation appends one token per distinct serialized
            # SMILES. Multiple source aliases can have the *same literal IK14*,
            # so a matrix row may repeat a cohort token. Deduplicate only these
            # already-identical row tokens; do not change or guess an identity.
            require(names == sorted(names) and set(names) <= set(COHORTS) and names,
                "Invalid reference cohort flags in public matrix")
            duplicate_alias_tokens += len(names) - len(set(names))
            matrix[key] = set(names)
    require(len(matrix) == matrix_info["unique_official_ik14"], "Reference matrix count differs from its receipt")
    for name, keys in sets.items():
        require(keys == {key for key, names in matrix.items() if name in names},
            "Reference set and independently SHA-bound matrix disagree")
    proof = {"audit": file_evidence(audit_path), "primary_archive": file_evidence(msg_tsv),
        "primary_source_url": primary["url"], "author_labels_archive": file_evidence(author_labels),
        "author_code_commit": AUTHOR_COMMIT, "identity_derivation": identity,
        "membership_matrix": file_evidence(matrix_path), "cohorts": receipts,
        "duplicate_cohort_tokens_from_same_literal_ik14_source_aliases": duplicate_alias_tokens,
        "exact_historical_checkpoint_training_identity_manifest_available": False}
    return sets, proof


def _literal_query(row, outer_fold):
    require(type(row.get("fold")) is int and type(row.get("outer_fold")) is int and row["fold"] == outer_fold == row.get("outer_fold"),
        "Only the actual own-fold validation records may enter cohort scoring")
    query, key, view = row.get("query_id"), row.get("molecule_key"), row.get("view")
    require(isinstance(query, str) and query and isinstance(key, str) and IK14.fullmatch(key),
        "Private records require their literal verified query and official truth identities")
    require(view in ("EXPANDED", *VIEWS) and type(row.get("np_eligible")) is bool,
        "Own-fold records need exact view and NP annotations")
    require(view == "EXPANDED" or row["np_eligible"], "A counterfactual NP view has a non-NP query")
    feature_record = row["features"]
    names = feature_record.get("feature_names", [])
    require(isinstance(names, list) and names and len(names) == len(set(names)) and all(isinstance(name, str) and not any(token in name.lower() for token in FORBIDDEN_FEATURE_TOKENS)
        for name in names), "Reference-overlap cohort flags must never appear in learned feature names")
    candidates = feature_record["candidates"]
    require(all(set(candidate["features"]) == set(names) for candidate in candidates),
        "Private candidate feature fields differ from their declared frozen feature names")
    keys = [candidate["key"] for candidate in candidates]
    require(all(isinstance(value, str) and IK14.fullmatch(value) for value in keys) and len(keys) == len(set(keys)),
        "Candidate identities must be unique literal official IK14 values")
    labels = row.get("labels")
    require(isinstance(labels, list) and len(labels) == len(keys)
        and all(type(label) is int and label in (0, 1) for label in labels),
        "Private labels must be candidate-aligned binary integers")
    require(labels == [int(candidate == key) for candidate in keys],
        "Private relevance labels differ from the literal truth identity; no truth injection or alias guessing")
    counts = {}
    for channel in ("forward_any_available", "pubchem_pmid_available"):
        values = [candidate["features"][channel] for candidate in candidates]
        require(all(type(value) in (int, float, bool) and value in (0, 1) for value in values),
            "Observed-channel availability is not binary in private records")
        counts[channel] = int(sum(values))
    return {"query_id": query, "key": key, "fold": outer_fold, "view": view,
        "np_eligible": row["np_eligible"], "candidate_count": len(keys), "truth_in_shortlist": bool(sum(labels)),
        "forward_candidates": counts["forward_any_available"], "pmid_candidates": counts["pubchem_pmid_available"]}


def _reduced_records(values, *, expected, expected_np, development):
    records, queries, molecules = {}, {}, {}
    fields = {"query_id", "key", "fold", "view", "np_eligible", "candidate_count", "truth_in_shortlist",
        "forward_candidates", "pmid_candidates"}
    for value in values:
        require(isinstance(value, dict) and set(value) == fields, "Unexpected private own-fold index fields; no cohort/feature inputs belong here")
        query, key, fold, view = (value[name] for name in ("query_id", "key", "fold", "view"))
        require(isinstance(query, str) and query and isinstance(key, str) and IK14.fullmatch(key)
            and type(fold) is int and fold in range(5) and view in ("EXPANDED", *VIEWS),
            "Invalid literal private own-fold index identity/fold/view")
        require(type(value["np_eligible"]) is bool and type(value["truth_in_shortlist"]) is bool,
            "Private own-fold index flags must remain booleans")
        require(view == "EXPANDED" or value["np_eligible"], "A non-NP query cannot have an NP counterfactual view")
        count = value["candidate_count"]
        require(type(count) is int and count >= 0 and (count > 0 or not value["truth_in_shortlist"]),
            "Invalid private candidate/truth count")
        require(all(type(value[name]) is int and 0 <= value[name] <= count for name in ("forward_candidates", "pmid_candidates")),
            "Private observed-channel counts exceed the actual candidate pool")
        require((query, view) not in records, "Duplicate private own-fold index query/view")
        records[(query, view)] = value
        invariant = (key, fold, value["np_eligible"])
        require(query not in queries or queries[query] == invariant, "Private query identity/fold changes between views")
        queries[query] = invariant
        require(key not in molecules or molecules[key] == query, "Private query IDs duplicate a molecular identity")
        molecules[key] = query
    np_ids = {query for query, (_, _, flag) in queries.items() if flag}
    require(len(queries) == expected and len(np_ids) == expected_np, "Private index differs from the full actual validation denominators")
    require({q for q, view in records if view == "EXPANDED"} == set(queries), "Every actual molecule needs Expanded")
    for view in VIEWS:
        require({q for q, v in records if v == view} == np_ids, "Private NP views do not preserve the same full query set")
    if not development:
        for fold in range(5):
            require(sum(value[1] == fold for value in queries.values()) == 250
                and sum(queries[q][1] == fold for q in np_ids) == 50, "Original five-fold molecular counts changed")
    return records


def load_ownfold_queries(cv_input, *, development=False, expected_sha256=None,
        ownfold_index=None, ownfold_index_sha256=None):
    cv_input = Path(cv_input)
    if expected_sha256:
        require(sha(cv_input) == expected_sha256, "Actual CV input differs from its pinned SHA")
    spec = read_json(cv_input)
    require(spec.get("format") == "casmi26-stage5-outer-context-input-v1", "Unsupported actual Stage5 CV input format")
    contexts = spec.get("contexts", [])
    require(len(contexts) == 5 and {c.get("fold") for c in contexts} == set(range(5)),
        "Exactly five original outer contexts are required")
    expected, expected_np = spec.get("expected_molecules"), spec.get("expected_np")
    require(type(expected) is int and type(expected_np) is int and 0 < expected_np <= expected,
        "Explicit positive actual full validation denominators are required")
    require(development or (expected == 1250 and expected_np == 250), "Formal cohort audit requires the full 1250/250 population")
    if ownfold_index is not None:
        require(isinstance(ownfold_index_sha256, str) and HEX.fullmatch(ownfold_index_sha256)
            and sha(ownfold_index) == ownfold_index_sha256, "Private own-fold export needs its exact actual SHA binding")
        export = read_json(ownfold_index)
        require(export.get("format") == "casmi26-stage5-private-ownfold-cohort-index-v1"
            and export.get("purpose") == "post_evaluation_only_never_training_or_production_input"
            and export.get("cohort_flags_exported") is False
            and export.get("derivation_module_sha256") == sha(__file__),
            "Private own-fold export has an unknown derivation or training-input scope")
        proof = export["actual_cv_inputs"]
        require(proof["manifest"]["sha256"] == sha(cv_input), "Private own-fold export belongs to another actual CV input")
        expected_contexts = {(entry["fold"], Path(entry["records"]).name, entry["sha256"]) for entry in contexts}
        require({(entry["fold"], entry["file"], entry["sha256"]) for entry in proof["contexts"]} == expected_contexts,
            "Private own-fold export does not bind the original context SHAs")
        records = _reduced_records(export["private_records"], expected=expected, expected_np=expected_np, development=development)
        require(proof["molecules"] == expected and proof["np_molecules"] == expected_np and proof["query_views"] == len(records),
            "Private export receipt counts disagree with the actual rows")
        return records, {**proof, "private_ownfold_index": file_evidence(ownfold_index),
            "exported_from_cv_report_sha256": export["completed_cv_report"]["sha256"],
            "exported_from_anonymous_oof_sha256": export["anonymous_oof"]["sha256"]}
    records, queries, molecular_queries, receipts = {}, {}, {}, []
    for context in sorted(contexts, key=lambda c: c["fold"]):
        fold = context["fold"]
        require(type(fold) is int, "Fold identity must remain an integer")
        path = _safe_member(cv_input.parent, context["records"])
        require(sha(path) == context["sha256"], "Actual private context bytes differ from CV input manifest")
        values = read_json(path)
        require(isinstance(values, list), "Private context must contain its actual record list")
        for row in values:
            require(type(row.get("outer_fold")) is int and row.get("outer_fold") == fold and type(row.get("fold")) is int,
                "Context contains a record from a different outer producer")
            if row["fold"] != fold:
                continue
            result = _literal_query(row, fold)
            identity = (result["query_id"], result["view"])
            require(identity not in records, "Duplicate own-fold query/view; never collapse duplicate OOF rows")
            records[identity] = result
            invariant = (result["key"], fold, result["np_eligible"])
            require(result["query_id"] not in queries or queries[result["query_id"]] == invariant,
                "A query changes molecular identity/fold/NP annotation between views")
            queries[result["query_id"]] = invariant
            require(result["key"] not in molecular_queries or molecular_queries[result["key"]] == result["query_id"],
                "Two validation queries duplicate the same molecular identity")
            molecular_queries[result["key"]] = result["query_id"]
        receipts.append({"fold": fold, **file_evidence(path)})
    np_ids = {query for query, (_, _, is_np) in queries.items() if is_np}
    require(len(queries) == expected and len(np_ids) == expected_np,
        "Private own-fold population differs from its full denominator")
    require({q for q, view in records if view == "EXPANDED"} == set(queries), "Every molecule needs its original Expanded record")
    for view in VIEWS:
        require({q for q, v in records if v == view} == np_ids, "All three NP views must retain the same complete NP query set")
    if not development:
        for fold in range(5):
            require(sum(value[1] == fold for value in queries.values()) == 250
                and sum(queries[q][1] == fold for q in np_ids) == 50,
                "The original five molecular folds and NP counts changed")
    return records, {"manifest": file_evidence(cv_input), "contexts": receipts,
        "molecules": expected, "np_molecules": expected_np, "query_views": len(records)}


def export_private_ownfold_index(*, cv_input, cv_report, anonymous_oof, output, development=False,
        cv_input_sha256=None):
    """Small private post-evaluation handoff, derived from actual large contexts.

    This reads/validates the original context bytes on the compute host once.
    The controller can subsequently verify the exported bytes, original input
    and OOF/HMAC alignment without copying multi-GB neural feature matrices.
    The export contains private truth identities and must never be published.
    """
    completed = read_json(cv_report)
    require(completed.get("status") == "STAGE5_OUTER_FOLD_RANKERS_EVALUATED"
        and completed.get("full_five_fold_scored") is True and (development or completed.get("development") is False),
        "Private cohort inputs may be exported only after the actual frozen evaluation completed")
    require(sha(anonymous_oof) == completed.get("anonymous_oof_sha256"), "Actual OOF differs from the completed CV report")
    records, proof = load_ownfold_queries(cv_input, development=development, expected_sha256=cv_input_sha256)
    require(completed.get("validation_molecules") == proof["molecules"] and completed.get("natural_product_molecules") == proof["np_molecules"],
        "Completed report and private input population differ")
    result = {"format": "casmi26-stage5-private-ownfold-cohort-index-v1",
        "purpose": "post_evaluation_only_never_training_or_production_input", "development": development,
        "actual_cv_inputs": proof, "completed_cv_report": file_evidence(cv_report),
        "anonymous_oof": file_evidence(anonymous_oof), "cohort_flags_exported": False,
        "derivation_module_sha256": sha(__file__), "contains_private_query_and_truth_identities": True,
        "private_records": [records[value] for value in sorted(records)]}
    output = Path(output)
    protected = {Path(p).resolve() for p in (cv_input, cv_report, anonymous_oof)}
    require(output.resolve() not in protected, "Private export cannot overwrite an evaluation input/output")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    body = (json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if output.exists():
        require(output.read_bytes() == body, "Preserve a different existing private own-fold export")
    else:
        with output.open("xb") as stream:
            stream.write(body)
        output.chmod(0o600)
    return {"status": "STAGE5_PRIVATE_OWNFOLD_COHORT_INPUTS_EXPORTED", "output": file_evidence(output),
        "molecules": proof["molecules"], "np_molecules": proof["np_molecules"], "query_views": len(records),
        "contains_private_truth_identities_do_not_publish": True, "cohort_flags_exported": False}


def _integer(value, name):
    require(isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value), "Invalid CSV integer: " + name)
    return int(value)


def _boolean(value, name):
    require(value in ("True", "False"), "Unexpected frozen OOF boolean encoding: " + name)
    return value == "True"


def load_verified_oof(path, cv_report_path, hmac_key_path, records, *, development=False,
        expected_report_sha256=None):
    report = read_json(cv_report_path)
    if expected_report_sha256:
        require(sha(cv_report_path) == expected_report_sha256, "Actual CV report differs from its pinned SHA")
    require(report.get("status") == "STAGE5_OUTER_FOLD_RANKERS_EVALUATED"
        and report.get("full_five_fold_scored") is True and (development or report.get("development") is False),
        "A completed actual CV report is required before post-evaluation cohort audit")
    require(sha(path) == report.get("anonymous_oof_sha256"), "Anonymous OOF CSV differs from the actual completed CV report SHA")
    require(set(report.get("methods", {})) == set(METHODS), "Completed CV method names differ from the audited frozen evaluator")
    require(report.get("validation_molecules") == sum(view == "EXPANDED" for _, view in records)
        and report.get("natural_product_molecules") == sum(view == VIEWS[0] for _, view in records),
        "Completed CV report population differs from the actual own-fold records")
    key = Path(hmac_key_path).read_bytes()
    require(len(key) == 32, "The actual frozen anonymizer uses a private 32-byte HMAC key")
    hashes = {}
    for query, _ in records:
        value = hmac.new(key, query.encode(), hashlib.sha256).hexdigest()
        require(value not in hashes or hashes[value] == query, "Anonymized query identity collision")
        hashes[value] = query
    rows = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(OOF_FIELDS), "Anonymous OOF fields differ from the audited frozen writer")
        for raw in reader:
            hashed = raw["query_id_hash"]
            require(isinstance(hashed, str) and HEX.fullmatch(hashed) and hashed in hashes,
                "Anonymous query hash is not a genuine HMAC of a private own-fold query")
            query, view, method = hashes[hashed], raw["view"], raw["method"]
            require((query, view) in records and method in METHODS, "Unknown OOF query/view/method")
            private = records[(query, view)]
            identity = (query, view, method)
            require(identity not in rows, "Duplicate anonymous OOF query/view/method")
            fold = _integer(raw["fold"], "fold")
            require(fold == private["fold"], "Anonymous OOF fold differs from the actual molecular fold")
            rank = None if raw["rank"] == "" else _integer(raw["rank"], "rank")
            require(rank is None or 1 <= rank <= 25, "OOF first-hit rank must be 1..25 or an explicit miss")
            rr = float(raw["rr"])
            require(math.isfinite(rr) and 0 <= rr <= 1 and math.isclose(rr, 0. if rank is None else 1./rank, rel_tol=1e-12, abs_tol=1e-14),
                "OOF reciprocal rank does not match the first-hit rank")
            aligned = {"candidate_count": _integer(raw["candidate_count"], "candidate_count"),
                "np_eligible": _boolean(raw["np_eligible"], "np_eligible"),
                "truth_in_shortlist": _boolean(raw["truth_in_shortlist"], "truth_in_shortlist"),
                "forward_candidates": _integer(raw["forward_candidates"], "forward_candidates"),
                "pmid_candidates": _integer(raw["pmid_candidates"], "pmid_candidates")}
            require(all(value == private[name] for name, value in aligned.items()),
                "OOF candidate, truth, NP or channel coverage differs from the private feature record")
            require(rank is None or aligned["truth_in_shortlist"] and rank <= aligned["candidate_count"],
                "Missing truth/empty pool cannot have a positive OOF score")
            guard = _boolean(raw["guard_applied"], "guard_applied")
            require(not guard or "lib_guard" in method or method in ("lgbm_without_forward", "lgbm_without_pubchem"),
                "An unguarded method cannot report a guard application")
            rows[identity] = {"query_id": query, "view": view, "method": method, "fold": fold,
                "rank": rank, "rr": rr, "guard_applied": guard, **aligned}
    expected = {(query, view, method) for query, view in records for method in METHODS}
    require(set(rows) == expected, "OOF output must contain every method for every actual query/view, including misses")
    for method in METHODS:
        for view in ("EXPANDED", *VIEWS):
            selected = [row for row in rows.values() if row["method"] == method and row["view"] == view]
            measured = metrics(selected)
            declared = (report["methods"][method]["expanded"] if view == "EXPANDED"
                else report["methods"][method]["np"]["views"][view])
            require(declared["molecules"] == measured["molecules"], "CV report and actual OOF denominators disagree")
            for name in ("mrr_at_25", "recall_at_1", "recall_at_25"):
                require(math.isclose(declared[name], measured[name], rel_tol=1e-12, abs_tol=1e-14),
                    "CV report and verified OOF metric disagree: " + name)
    return rows, {"csv": file_evidence(path), "cv_report": file_evidence(cv_report_path),
        "verified_query_views": len(records), "verified_rows": len(rows), "methods": list(METHODS),
        "anonymization": "HMAC-SHA256(private 32-byte key, UTF8(query_id)).hexdigest()",
        "private_key_material_or_digest_published": False, "all_missing_truth_rows_retained": True}


def metrics(rows):
    rows = list(rows); n = len(rows)
    return {"molecules": n, "mrr_at_25": sum(row["rr"] for row in rows) / n if n else None,
        "recall_at_1": sum(row["rank"] == 1 for row in rows) / n if n else None,
        "recall_at_25": sum(row["rank"] is not None for row in rows) / n if n else None,
        "missing_truth_molecules": sum(not row["truth_in_shortlist"] for row in rows),
        "empty_candidate_molecules": sum(row["candidate_count"] == 0 for row in rows),
        "forward_available_molecules": sum(row["forward_candidates"] > 0 for row in rows),
        "small_sample": 0 < n < 50, "empty_cohort": n == 0}


def _paired(rows, queries, view, first, second):
    differences = [rows[(query, view, first)]["rr"] - rows[(query, view, second)]["rr"] for query in sorted(queries)]
    return {"molecules": len(differences), "mean_paired_rr_delta": sum(differences)/len(differences) if differences else None,
        "improved": sum(value > 1e-14 for value in differences), "declined": sum(value < -1e-14 for value in differences),
        "tied": sum(abs(value) <= 1e-14 for value in differences)}


def summarize_cohorts(records, rows, reference_sets, *, include_expanded=False):
    original = {query: row for (query, view), row in records.items() if view == "EXPANDED"}
    np_queries = {query for query, row in original.items() if row["np_eligible"]}
    result, flat, overlaps = {}, [], {}
    populations = {"NP": (np_queries, VIEWS)}
    if include_expanded:
        populations["EXPANDED"] = (set(original), ("EXPANDED",))
    for cohort in COHORTS:
        keys = reference_sets[cohort]
        overlaps[cohort] = {"np": sum(original[q]["key"] in keys for q in np_queries),
            "overall": sum(row["key"] in keys for row in original.values())}
        cohort_result = {}
        for population, (queries, views) in populations.items():
            partitions = {}
            for partition, seen in (("seen_reference", True), ("unseen_reference", False)):
                selected = {query for query in queries if (original[query]["key"] in keys) == seen}
                methods = {}
                for method in METHODS:
                    values = {view: metrics(rows[(q, view, method)] for q in sorted(selected)) for view in views}
                    methods[method] = {"views": values}
                    if population == "NP":
                        methods[method]["user_weighted_np_mrr_at_25"] = (
                            sum(WEIGHTS[view] * values[view]["mrr_at_25"] for view in VIEWS) if selected else None)
                    for view, measured in values.items():
                        flat.append({"reference_cohort": cohort, "partition": partition, "population": population,
                            "view": view, "method": method, **measured})
                pairs = {view: {"full_lgbm_minus_without_forward": _paired(rows, selected, view, "lgbm_lib_guard", "lgbm_without_forward"),
                    "full_lgbm_minus_stage2": _paired(rows, selected, view, "lgbm_lib_guard", "stage2_only"),
                    "full_lgbm_minus_cosine": _paired(rows, selected, view, "lgbm_lib_guard", "cosine_only"),
                    "full_lgbm_minus_fingerprint": _paired(rows, selected, view, "lgbm_lib_guard", "fingerprint_only")}
                    for view in views}
                partitions[partition] = {"molecules": len(selected), "small_sample": 0 < len(selected) < 50,
                    "np_annotated_molecules": sum(original[q]["np_eligible"] for q in selected),
                    "non_np_annotated_molecules": sum(not original[q]["np_eligible"] for q in selected),
                    "empty_cohort": not selected, "fold_molecules": {str(fold): sum(original[q]["fold"] == fold for q in selected) for fold in range(5)},
                    "methods": methods, "paired_comparisons": pairs}
            require(sum(v["molecules"] for v in partitions.values()) == len(queries), "Reference partition lost query molecules")
            cohort_result[population] = partitions
        result[cohort] = cohort_result
    return result, flat, overlaps


def _expected_overlap(path, overlaps, n, np_n):
    if path is None:
        return None
    value = read_json(path)
    if "stdout" in value:
        require(value.get("ok") is True and value.get("returncode") == 0, "Earlier actual overlap probe did not succeed")
        value = json.loads(value["stdout"])
    require(value.get("status") == "ANONYMOUS_PUBLIC_MSG_REFERENCE_OVERLAP_AUDITED"
        and value.get("queries") == n and value.get("np") == np_n and value.get("overlaps") == overlaps,
        "Actual CV query intersections differ from the earlier real overlap audit")
    return file_evidence(path)


def audit_reference_cohorts(*, cv_input, cv_report, anonymous_oof, hmac_key, membership_audit,
        msg_tsv, author_labels, output, include_expanded=False, development=False,
        reference_audit_sha256=PINNED_REFERENCE_AUDIT_SHA256, cv_input_sha256=None,
        cv_report_sha256=None, expected_overlap=None, ownfold_index=None, ownfold_index_sha256=None):
    require(development or reference_audit_sha256 == PINNED_REFERENCE_AUDIT_SHA256,
        "A new formal reference derivation needs independent review; only the pinned actual 11-cohort archive is supported")
    sets, reference_proof = load_reference_bundle(membership_audit, msg_tsv=msg_tsv,
        author_labels=author_labels, expected_audit_sha256=reference_audit_sha256)
    records, query_proof = load_ownfold_queries(cv_input, development=development, expected_sha256=cv_input_sha256,
        ownfold_index=ownfold_index, ownfold_index_sha256=ownfold_index_sha256)
    if ownfold_index is not None:
        require(query_proof["exported_from_cv_report_sha256"] == sha(cv_report)
            and query_proof["exported_from_anonymous_oof_sha256"] == sha(anonymous_oof),
            "Private own-fold export belongs to another completed CV/OOF output")
    rows, oof_proof = load_verified_oof(anonymous_oof, cv_report, hmac_key, records,
        development=development, expected_report_sha256=cv_report_sha256)
    cohorts, flat, overlaps = summarize_cohorts(records, rows, sets, include_expanded=include_expanded)
    old_overlap = _expected_overlap(expected_overlap, overlaps, query_proof["molecules"], query_proof["np_molecules"])
    report = {"format": FORMAT, "status": "STAGE5_POST_EVALUATION_REFERENCE_COHORTS_AUDITED",
        "development": development, "audit_only_after_frozen_evaluation": True,
        "reference_membership_is_exact_historical_checkpoint_exposure": False,
        "cohort_flags_added_to_features_or_fit": False, "model_fit_or_inference_executed": False,
        "query_or_structure_identifiers_published": False, "literal_identity_join": "verified official IK14 string equality; no recanonicalization/fuzzy/alias join",
        "source_references": reference_proof, "actual_cv_inputs": query_proof, "verified_anonymous_oof": oof_proof,
        "earlier_actual_overlap_audit": old_overlap, "overlap_counts": overlaps,
        "population": {"NP": query_proof["np_molecules"], "EXPANDED": query_proof["molecules"] if include_expanded else None},
        "small_sample_np_unseen_counts": {name: query_proof["np_molecules"] - overlaps[name]["np"]
            for name in ("whole_msg15", "author_bundled_msg_labels_whole")},
        "audit_implementation_sha256": sha(__file__),
        "np_weights": WEIGHTS, "weights_origin": "user_hypothesis_not_verified_hidden_distribution",
        "small_sample_threshold": 50, "cohorts": cohorts, "caveats": list(CAVEATS)}
    output = Path(output)
    protected = [Path(p).resolve() for p in (cv_input, cv_report, anonymous_oof, hmac_key, membership_audit, msg_tsv, author_labels)]
    require(output.resolve() not in protected and not output.is_file(), "Audit output must be a separate new report directory")
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "stage5_reference_cohort_report.json"
    body = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if report_path.exists():
        require(report_path.read_bytes() == body, "Preserve a different existing cohort audit; use a new output directory")
    else:
        with report_path.open("xb") as stream:
            stream.write(body)
    csv_path = output / "stage5_reference_cohort_metrics.csv"
    columns = list(flat[0])
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(flat)
    _markdown(report, output / "stage5_reference_cohort_report.md")
    return report


def _markdown(report, path):
    lines = ["# Stage5 post-evaluation public-reference cohorts", "",
        "These are descriptive public-reference identity partitions, **not exact historical checkpoint training/exposure labels**.",
        "No model fitting or inference is performed. No membership flag is written into CV, training or production features.", "",
        "| Public reference | NP seen | NP unseen | Small unseen sample (<50) |",
        "|---|---:|---:|---|"]
    n = report["population"]["NP"]
    for name in COHORTS:
        seen = report["overlap_counts"][name]["np"]; unseen = n - seen
        lines.append(f"| {name} | {seen} | {unseen} | {0 < unseen < 50} |")
    lines += ["", "| Reference | Partition | NP n | NP3 Stage2 | NP3 cosine | NP3 fingerprint | NP3 forward | NP3 LGBM+guard | NP3 no-forward | Full vs no-forward paired delta |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "NA (empty)" if value is None else f"{value:.8f}"
    for name in COHORTS:
        for partition, data in report["cohorts"][name]["NP"].items():
            values = [data["methods"][method]["views"]["NP_CLASS_3"]["mrr_at_25"] for method in
                ("stage2_only", "cosine_only", "fingerprint_only", "forward_only", "lgbm_lib_guard", "lgbm_without_forward")]
            delta = data["paired_comparisons"]["NP_CLASS_3"]["full_lgbm_minus_without_forward"]["mean_paired_rr_delta"]
            lines.append(f"| {name} | {partition} | {data['molecules']} | " + " | ".join(fmt(v) for v in (*values, delta)) + " |")
    lines += ["", "Complete three-view/all-method MRR, denominators and matched comparisons are in the JSON and CSV alongside this report.",
        "NP weights 0.17/0.50/0.33 are the user's hypothesis, not verified hidden-set proportions.", ""]
    lines.extend("- " + note for note in report["caveats"])
    Path(path).write_text("\n".join(lines) + "\n")
