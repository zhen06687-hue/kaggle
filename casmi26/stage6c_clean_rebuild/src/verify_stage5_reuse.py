"""Finite, fail-closed verification of the audited own Stage5 retriever lineage.

Reads JSON/source text and hashes files as opaque bytes. Never deserializes a
checkpoint, imports training modules, or reads numerical array/table values.
GREEN covers this bounded provenance gate, not predictive quality or a prize.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import stat
import sys

EXPECTED_ROOT = "/root/autodl-tmp/casmi26"
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EMBEDDING_MANIFEST = "stage5/fold_embeddings/fold_embeddings_manifest.json"
STAGE5_PATHS = "stage5/preflight/embedding_r6_models_actual.json"
STAGE4_PATHS = "stage4/configs/fold-models.json"
SOURCE_BINDINGS = {
    "src/pipeline/stage5_training.py": "a55ddfb649283acda0503007f7318e436a007fb07d210ac83885cf34aa41fcbf",
    "src/pipeline/stage4_training.py": "757e5ea0c44ad190915bb8d8083fc0ba11f5b3391c76a8a6dcf5486dd03ddc4a",
    "src/pipeline/stage3.py": "f7d2f0b54eef0d385e79690932ae3c45a6386454f7bc6e66d7319e30b93ea313",
    "src/data/stage3_graph_cache.py": "654b96d8213260d575e67520315409f8ce26ef7a1c91c2bf8019344edd97176e",
    "src/models/stage4_losses.py": "b93989d08cbd09326b90425359e34f2d996134b1954f5f37cf0fb9b264d0466c",
    "src/models/jestr_mist_retriever.py": "a0514bb21e10613c7f4852c50af70bdf80dedc96fde2dedcc08380316f06b960",
}
STAGE4_REPORT_SHAS = (
    "c0c832ed4511f3b458821a5dd62d20bdcf875b44d9a74fb5d049877418bd252e",
    "e366368391d3786a988e78e1a236aa3c9b6b63b837510a1ae64191d125efa187",
    "fd1d73d88cfb423e0687e2cf27c12fb7ce118caa4597665b8606b64d2f9d67fa",
    "610d0bb541d1283fedce877c412a0bfdc84431264beed0b6ceabf83a380f7b7b",
    "4cbbcdba255eaa983668bcf6b062cb756367b58048cb49d99c08e1180577e902",
)
TRUSTED_PINS = {
    "manifests": {
        EMBEDDING_MANIFEST: "dd744565d1bb81913b656037bfd38e02b55411a6f79863e412ae9a0a67756b1e",
        STAGE5_PATHS: "bafeff0ca6a7dfb59588ecb3b2f48b2cc74f59fa58d87b25d6c16fc7a49f2dc7",
        STAGE4_PATHS: "f9dcc87cb888d20b7ed5762262bcc41418cad47e3fb227f5397f7d035512c2b5",
    },
    "sources": SOURCE_BINDINGS,
    "stage4_reports": dict(enumerate(STAGE4_REPORT_SHAS)),
    "data": {
        "raw/train.parquet": "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98",
        "processed/clean_train_meta.parquet": "d8f6fc105a7159f4bd956e9852d2ad4d6d8cd495dfa13543e5d785d37fd46c40",
        "stage3/observed_cache/manifest.json": "13fc4c01631be116cf51d6d3be6dcb548929a2e75ee9a078a388bb4999f520a2",
    },
}
STAGE3_MODEL_PROVENANCE = "release/stage3_bundle/model_provenance.json"
TRUSTED_PINS["stage3_model_provenance"] = "5f4d67c908e4199f85a6648f93a78f03870307d97bf6c32e6abf9efb81a45f09"
TRUSTED_PINS["stage3_reports"] = dict(enumerate((
    "be1b1b51a20f1445d7e2c84ccca516159bc83f60af6e3468881ca36ddb662779",
    "3458bb32641909a1a54c9d5076e6065078c54a3087865a1d75a592dde7769482",
    "22b7f7834edf4a59e4f15ad73de0bfaab168295ac9a22516f84f256fa1d61176",
    "f74ac4fffc8d41c9e7bfae6c9a165d5f584af6e61b539e6afd2173767b9b2ba6",
    "eb8e55dbf905c7ec97547011bb6822281b1680a2fb6650fa81efa6b43105ba51",
)))
PROVENANCE_DATA = {
    "raw_train_sha256": "raw/train.parquet",
    "metadata_sha256": "processed/clean_train_meta.parquet",
    "observed_cache_manifest_sha256": "stage3/observed_cache/manifest.json",
}
PARENT_SOURCE_PATHS = set(SOURCE_BINDINGS) - {
    "src/pipeline/stage5_training.py", "src/data/stage3_graph_cache.py"
}


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def fold_map(rows):
    require(isinstance(rows, list), "fold records must be a list")
    require(all(isinstance(r, dict) and type(r.get("fold")) is int for r in rows),
            "fold identifiers must be integers")
    require(len(rows) == 5 and sorted(r["fold"] for r in rows) == list(range(5)),
            "exactly one record for each fold 0..4 is required")
    return {r["fold"]: r for r in rows}


class FileVerifier:
    def __init__(self, root):
        self.root = Path(root).absolute()
        require(self.root.is_dir() and not self.root.is_symlink(), "invalid asset root")
        self.root = self.root.resolve()
        self.hashes = {}
        self.bytes_hashed = 0

    def path(self, declared):
        require(isinstance(declared, (str, Path)) and str(declared), "missing path")
        declared_text = str(declared).replace(chr(92), "/")
        raw = Path(declared)
        # Historical absolute paths are explicitly remapped to --root for
        # relocated test/archive inspection, never to an arbitrary outside path.
        if declared_text.startswith(EXPECTED_ROOT + "/"):
            raw = Path(declared_text[len(EXPECTED_ROOT) + 1:])
        require(".." not in raw.parts, "parent traversal is forbidden")
        target = raw if raw.is_absolute() else self.root / raw
        try:
            relative = target.relative_to(self.root)
        except ValueError as exc:
            raise VerificationError("path escapes asset root") from exc
        current = self.root
        for part in relative.parts:
            current /= part
            require(not current.is_symlink(), "symlinks are forbidden: " + str(current))
        require(target.is_file() and stat.S_ISREG(target.stat().st_mode),
                "missing/nonregular file: " + str(target))
        require(target.resolve().is_relative_to(self.root), "resolved path escapes root")
        return target

    def digest(self, declared, expected):
        require(isinstance(expected, str) and SHA_PATTERN.fullmatch(expected),
                "missing/invalid expected SHA-256")
        path = self.path(declared)
        before = path.stat()
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
                    before.st_ctime_ns)
        cached = self.hashes.get(path)
        if cached and cached["entity"] == identity:
            actual = cached["sha256"]
        else:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(block)
            after = path.stat()
            require(identity == (after.st_dev, after.st_ino, after.st_size,
                                  after.st_mtime_ns, after.st_ctime_ns),
                    "file changed while hashing: " + str(path))
            actual = h.hexdigest()
            self.bytes_hashed += before.st_size
            self.hashes[path] = {"entity": identity, "sha256": actual}
        require(actual == expected, "SHA mismatch: " + str(path))
        return path

    def json(self, declared, expected):
        path = self.digest(declared, expected)
        require(path.stat().st_size <= 64 * 1024 * 1024, "JSON exceeds metadata limit")
        def pairs(items):
            result = {}
            for key, value in items:
                require(key not in result, "duplicate JSON key: " + key)
                result[key] = value
            return result
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                           parse_constant=lambda x: (_ for _ in ()).throw(
                               VerificationError("nonfinite JSON constant: " + x)))
        require(isinstance(value, dict), "metadata must be an object")
        return value


def verify_constructor(source):
    tree = ast.parse(source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "train_stage4_retriever_fold"]
    require(len(functions) == 1, "audited Stage4 training entry missing")
    names = {n.func.id for n in ast.walk(functions[0])
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    require({"HierarchicalSpectrumEncoder", "MolecularGraphEncoder",
             "_load_fold_initialization"} <= names,
            "source does not expose the audited constructor/optional initializer")
    return {"function": functions[0].name, "line": functions[0].lineno,
            "constructor_calls_verified": True}



def verify_stage3_constructor(source):
    """Accept ordinary constructors and only same-run, audited resume loads."""
    tree = ast.parse(source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "train_fold"]
    require(len(functions) == 1, "audited Stage3 train_fold entry missing")
    function = functions[0]
    args = {a.arg for a in (*function.args.args, *function.args.kwonlyargs)}
    require(not args.intersection({"init_checkpoint", "pretrained", "pretrained_path"}),
            "Stage3 entry exposes an unreviewed pretrained initializer")
    calls = [n for n in ast.walk(function) if isinstance(n, ast.Call)]
    names = {n.func.id for n in calls if isinstance(n.func, ast.Name)}
    require({"HierarchicalSpectrumEncoder", "MolecularGraphEncoder",
             "validate_training_resume"} <= names, "Stage3 constructor/resume guards missing")
    parents = {child: parent for parent in ast.walk(function)
               for child in ast.iter_child_nodes(parent)}
    for call in calls:
        name = call.func.attr if isinstance(call.func, ast.Attribute) else (
            call.func.id if isinstance(call.func, ast.Name) else "")
        if name not in {"load", "load_state_dict", "exec", "eval"}:
            continue
        require(name not in {"exec", "eval"}, "dynamic execution in root training entry")
        cursor, guarded = call, False
        while cursor in parents:
            cursor = parents[cursor]
            if isinstance(cursor, ast.If):
                # The load must be in the positive body, not its fallback.
                test = cursor.test
                positive = (isinstance(test, ast.Compare) and len(test.ops) == 1
                            and isinstance(test.ops[0], ast.IsNot)
                            and isinstance(test.left, ast.Name) and test.left.id == "resume_path"
                            and len(test.comparators) == 1
                            and isinstance(test.comparators[0], ast.Constant)
                            and test.comparators[0].value is None)
                if positive and any(call in ast.walk(node) for node in cursor.body):
                    guarded = True
        require(guarded, "unguarded weight load in Stage3 root training entry")
    return {"function": function.name, "line": function.lineno,
            "constructor_calls_verified": True, "weight_loads_only_in_audited_resume": True}


def prepare_ancestors(files, declared_config, pins):
    # The optional config supplies locators only. Its hashes never override
    # reviewed model/report/source/data trust anchors.
    path = files.path(declared_config)
    require(path.stat().st_size <= 1024 * 1024, "ancestor locator config too large")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config = files.json(declared_config, digest)
    rows = fold_map(config["folds"])
    provenance_path = config.get("model_provenance", STAGE3_MODEL_PROVENANCE)
    models = files.json(provenance_path, pins["stage3_model_provenance"])
    model_rows = fold_map(models["folds"])
    return rows, model_rows


def verify_stage3_ancestor(files, row, model, stage4, fold, source_root, pins):
    report = files.json(row["training_report"], pins["stage3_reports"][fold])
    expected = model["retriever"]
    require(report["checkpoint_sha256"] == expected["checkpoint_sha256"]
            == stage4["initialization"]["checkpoint_sha256"],
            "Stage3 initializer checkpoint does not match anchored lineage")
    files.digest(row["checkpoint"], expected["checkpoint_sha256"])
    require(report.get("initialization") is None, "Stage3 has an unresolved earlier initializer")
    require(report.get("kind") == "retriever_training"
            and report.get("completed_phases") == ["pretrain", "domain_finetune"],
            "Stage3 root training phases incomplete")
    cfg = report["config"]
    require(cfg.get("smoke_seconds") is None and cfg.get("smoke_steps") is None
            and cfg.get("pretrain_steps") == 10000 and cfg.get("finetune_steps") == 2000
            and report.get("optimizer_steps") == 12000,
            "Stage3 root is smoke/partial/different training recipe")
    proof = report["training_provenance"]
    for key in (*PROVENANCE_DATA, "train_indices_sha256", "training_audit_sha256",
                "excluded_training_folds"):
        require(proof.get(key) == expected.get(key)
                == stage4["training_provenance"].get(key),
                "Stage3 ancestor data/fold binding differs: " + key)
        require(stage4["initialization"]["source_training_provenance"].get(key)
                == proof.get(key), "Stage4 recorded initializer provenance differs: " + key)
    audit = files.json(row["training_audit"], proof["training_audit_sha256"])
    for key in ("official_identity_overlap", "exact_spectrum_overlap", "legacy_identity_overlap"):
        require(type(audit.get(key)) is int and audit[key] == 0,
                "Stage3 root overlap is nonzero/missing")
    require(audit.get("excluded_training_folds") == [fold]
            and audit.get("metadata_sha256") == proof["metadata_sha256"]
            and audit.get("train_indices_sha256") == proof["train_indices_sha256"],
            "Stage3 root audit binding differs")
    files.digest(audit["training_indices_path"], proof["train_indices_sha256"])
    root = Path(row.get("source_root", source_root))
    if not root.is_absolute():
        root = files.root / root
    for relative in ("src/pipeline/stage3.py", "src/models/jestr_mist_retriever.py"):
        files.digest(root / relative, pins["sources"][relative])
    constructor = verify_stage3_constructor(
        files.path(root / "src/pipeline/stage3.py").read_text("utf-8"))
    return {"checkpoint_sha256": expected["checkpoint_sha256"],
            "training_report_sha256": pins["stage3_reports"][fold],
            "source_constructor": constructor,
            "old_report_has_no_per_run_source_hashes": "implementation_binding" not in report,
            "source_scope": "Reviewed hash-pinned own reproduction code; old report omits per-run source hashes"}


def verify_stage5_reuse(root, source_root, *, ancestor_config=None, _trusted_pins=None):
    """Return a finite result; the CLI always uses the reviewed production pins."""
    pins = TRUSTED_PINS if _trusted_pins is None else _trusted_pins
    output = {"format": "casmi26-stage6c-stage5-reuse-verification-v1",
              "status": "NOT_GREEN", "green": False, "folds": [], "errors": [],
              "scope": "Own fivefold Stage5 retriever byte/source/provenance gate only",
              "checkpoint_deserialization_performed": False,
              "numeric_values_read": False, "verified_files": [],
              "created_utc": datetime.now(timezone.utc).isoformat()}
    try:
        files = FileVerifier(root)
        source_root = Path(source_root).absolute()
        require(source_root.resolve().is_relative_to(files.root),
                "source root must be inside asset root")
        manifests = {name: files.json(name, digest)
                     for name, digest in pins["manifests"].items()}
        embedding = fold_map(manifests[EMBEDDING_MANIFEST]["folds"])
        stage5_paths = fold_map(manifests[STAGE5_PATHS]["folds"])
        stage4_paths = fold_map(manifests[STAGE4_PATHS]["folds"])
        for relative, digest in pins["data"].items():
            files.digest(relative, digest)
        for relative, digest in pins["sources"].items():
            files.digest(source_root / relative, digest)
        constructor = verify_constructor(
            files.path(source_root / "src/pipeline/stage4_training.py").read_text("utf-8"))
        output["root_initializer_source"] = constructor
        ancestors = prepare_ancestors(files, ancestor_config, pins) if ancestor_config else None
    except (VerificationError, OSError, ValueError, KeyError, TypeError) as exc:
        output["errors"].append({"code": "TRUST_ANCHOR_OR_INPUT_FAILURE", "detail": str(exc)})
        return output

    for fold in range(5):
        result = {"fold": fold, "status": "NOT_GREEN"}
        try:
            expected = embedding[fold]
            child_paths, parent_paths = stage5_paths[fold], stage4_paths[fold]
            child = files.json(child_paths["training_report"],
                               expected["training_report_sha256"])
            parent = files.json(parent_paths["training_report"],
                                pins["stage4_reports"][fold])
            for stage, report, paths in ((5, child, child_paths), (4, parent, parent_paths)):
                require(report.get("formal_training_completed") is True,
                        "incomplete training report")
                cfg = report["config"]
                require("smoke_steps" in cfg and "smoke_seconds" in cfg
                        and cfg["smoke_steps"] is None and cfg["smoke_seconds"] is None,
                        "smoke/ambiguous training configuration")
                provenance = report["training_provenance"]
                require(provenance.get("stage") == stage
                        and provenance.get("excluded_training_folds") == [fold],
                        "wrong stage or held-out fold")
                for key, relative in PROVENANCE_DATA.items():
                    require(provenance.get(key) == pins["data"][relative],
                            "training data/cache binding differs: " + key)
                files.digest(paths["checkpoint"], report["checkpoint_sha256"])
                audit = files.json(paths["training_audit"],
                                   provenance["training_audit_sha256"])
                for key in ("official_identity_overlap", "exact_spectrum_overlap",
                            "legacy_identity_overlap"):
                    require(type(audit.get(key)) is int and audit[key] == 0,
                            "nonzero/missing overlap: " + key)
                require(audit.get("excluded_training_folds") == [fold],
                        "audit excluded fold differs")
                require(audit.get("train_indices_sha256") == provenance["train_indices_sha256"]
                        and audit.get("metadata_sha256") == provenance["metadata_sha256"],
                        "audit data binding differs")
                files.digest(paths["train_indices"], provenance["train_indices_sha256"])
                files.digest(audit["training_indices_path"], provenance["train_indices_sha256"])
                required_sources = set(pins["sources"]) if stage == 5 else PARENT_SOURCE_PATHS
                require(set(report["implementation_binding"]) == required_sources,
                        "unexpected/missing training source binding")
                for relative, digest in report["implementation_binding"].items():
                    require(digest == pins["sources"][relative],
                            "unreviewed training implementation: " + relative)
                    files.digest(source_root / relative, digest)
            require(child["checkpoint_sha256"] == expected["checkpoint_sha256"],
                    "child checkpoint differs from embedding provenance")
            require(child["training_provenance"]["training_audit_sha256"]
                    == expected["training_audit_sha256"], "embedding audit binding differs")
            for key in (*PROVENANCE_DATA, "train_indices_sha256", "excluded_training_folds"):
                require(child["training_provenance"][key] == parent["training_provenance"][key],
                        "parent/child provenance mismatch: " + key)
            initialization = child["initialization"]
            require(initialization["parent_checkpoint_sha256"] == parent["checkpoint_sha256"]
                    == expected["stage5_formal_evidence"]["parent_checkpoint_sha256"],
                    "Stage4 parent checkpoint differs")
            require(initialization.get("stage4_implementation_binding")
                    == parent["implementation_binding"], "Stage4 source binding differs")
            result["child_checkpoint_sha256"] = child["checkpoint_sha256"]
            result["parent_checkpoint_sha256"] = parent["checkpoint_sha256"]
            result["current_byte_and_source_bindings_verified"] = True
            require("initialization" in parent, "parent initialization was not recorded")
            if parent["initialization"] is not None:
                previous = parent["initialization"]
                result["unresolved_initializer_sha256"] = previous.get("checkpoint_sha256")
                require(ancestors is not None, "NON_ROOT_PARENT_INITIALIZATION: Stage4 has a recorded "
                        "earlier checkpoint; supply the reviewed Stage3 ancestor locator config")
                result["stage3_root"] = verify_stage3_ancestor(
                    files, ancestors[0][fold], ancestors[1][fold], parent, fold, source_root, pins)
                result["from_scratch_ancestor_verified"] = True
            else:
                result["from_scratch_parent_verified"] = True
            result["status"] = "GREEN"
        except (VerificationError, OSError, ValueError, KeyError, TypeError) as exc:
            result["error"] = str(exc)
            output["errors"].append({"code": "FOLD_LINEAGE_FAILURE", "fold": fold,
                                     "detail": str(exc)})
        output["folds"].append(result)
    output["green"] = len(output["folds"]) == 5 and not output["errors"]
    output["status"] = "GREEN" if output["green"] else "NOT_GREEN"
    output["bytes_hashed"] = files.bytes_hashed
    output["verified_files"] = [{"path": str(path.relative_to(files.root)), "sha256": item["sha256"]}
                                for path, item in sorted(files.hashes.items())]
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ancestor-config", type=Path,
                        help="JSON locators for the reviewed fivefold own Stage3 initialization")
    args = parser.parse_args(argv)
    # Never let an output path replace any inspected asset or training source.
    target = args.output.absolute()
    require(not target.exists(), "output already exists; choose a fresh receipt path")
    require(target.parent.is_dir() and not target.parent.is_symlink(),
            "output parent must be an existing regular directory")
    result = verify_stage5_reuse(args.root, args.source_root, ancestor_config=args.ancestor_config)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with target.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(json.dumps({"status": result["status"], "folds": len(result["folds"]),
                      "errors": result["errors"], "output": str(target)}, ensure_ascii=False))
    return 0 if result["green"] else 2


if __name__ == "__main__":
    sys.exit(main())
