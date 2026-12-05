#!/usr/bin/env python3
"""Write exact Stage3 job argv and evaluation paths without executing any job.

Five single-fold and ten unordered pair-exclusion models supply all twenty
strict nested evaluation contexts. Pair models are reused in both directions;
their supervised row sets and held-out identity unions are identical.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.pipeline.stage3 import write_json


def build_plan(*, raw_train, metadata, cv_root, cache, identity_cache, models_root,
               candidate_db, stage2_index, stage2_fold_configs, formula_config,
               python_executable=sys.executable, source_root=PROJECT, pretrain_steps=10000,
               finetune_steps=2000, batch_size=16, graph_cache=None, formula_init_from_retriever=False):
    values = {key: str(Path(value).resolve()) for key, value in locals().copy().items()
              if key in {"raw_train", "metadata", "cv_root", "cache", "identity_cache", "models_root",
                         "candidate_db", "stage2_index", "stage2_fold_configs", "formula_config", "source_root"}}
    common = ["--raw-train", values["raw_train"], "--metadata", values["metadata"],
              "--cv-root", values["cv_root"], "--cache", values["cache"], "--identity-cache", values["identity_cache"]]
    source, models = Path(values["source_root"]), Path(values["models_root"])
    jobs, locations = [], {}
    universe_cache = models.parent / "formula_universe_cache"
    exclusions = [(fold,) for fold in range(5)] + [(a, b) for a in range(5) for b in range(a + 1, 5)]
    for held_out in exclusions:
        name = f"fold_{held_out[0]}" if len(held_out) == 1 else f"pair_{held_out[0]}_{held_out[1]}"
        root = models / name
        retriever, formula = root / "retriever", root / "formula"
        locations[held_out] = (retriever, formula)
        extra = ["--fold", str(held_out[0])]
        if len(held_out) > 1:
            extra += ["--exclude-fold", str(held_out[1])]
        argv = [str(python_executable), str(source / "scripts/train_stage3.py"), *common,
                "--output", str(retriever), *extra, "--batch-size", str(batch_size),
                "--pretrain-steps", str(pretrain_steps), "--finetune-steps", str(finetune_steps)]
        if graph_cache is not None:
            argv += ["--graph-cache", str(Path(graph_cache).resolve())]
        formula_init = ["--init-spectrum-checkpoint", str(retriever / "retriever_weights.pt")] if formula_init_from_retriever else []
        jobs.append({"name": name + "_retriever", "kind": "retriever", "excluded_training_folds": list(held_out),
                     "argv": argv, "resume_argv": [*argv, "--resume", str(retriever / "training_state.pt")],
                     "expected_checkpoint": str(retriever / "retriever_weights.pt"),
                     "training_report": str(retriever / "training_report.json")})
        jobs.append({"name": name + "_formula", "kind": "formula", "excluded_training_folds": list(held_out),
                     "argv": [str(python_executable), str(source / "scripts/train_stage3_formula.py"),
                              "--mode", "train", *common, "--output", str(formula), *extra,
                              "--config", values["formula_config"], "--universe-cache", str(universe_cache), *formula_init],
                     "expected_checkpoint": str(formula / "formula_weights.pt"),
                     "training_report": str(formula / "formula_training_report.json")})
    def entry(held_out):
        retriever, formula = locations[held_out]
        item = {"checkpoint": str(retriever / "retriever_weights.pt"),
                "training_audit": str(retriever / "fold_training_audit.json"),
                "formula_checkpoint": str(formula / "formula_weights.pt"),
                "formula_training_audit": str(formula / "formula_training_audit.json")}
        if len(held_out) > 1:
            item.update(train_indices=str(retriever / "training_manifest/train_indices.parquet"),
                        formula_train_indices=str(formula / "formula_train_indices.parquet"))
        return item
    evaluation = {key: values[key] for key in ("raw_train", "metadata", "cv_root", "candidate_db", "stage2_index", "stage2_fold_configs")}
    evaluation["observed_cache_manifest"] = str(Path(values["cache"]) / "manifest.json")
    evaluation["identity_cache"] = values["identity_cache"]
    if graph_cache is not None:
        evaluation["mechanical_graph_cache"] = str(Path(graph_cache).resolve())
        evaluation["graph_cache_size"] = 300000
    evaluation["folds"] = [{"fold": fold, **entry((fold,))} for fold in range(5)]
    evaluation["nested"] = [{"outer_fold": outer, "query_fold": inner,
                              **entry(tuple(sorted((outer, inner))))}
                             for outer in range(5) for inner in range(5) if outer != inner]
    plan = {"status": "PLANNED_NOT_EXECUTED", "unique_exclusion_sets": 15,
            "retriever_training_jobs": 15, "formula_training_jobs": 15,
            "directed_nested_evaluation_contexts": 20, "jobs": jobs,
            "notes": ["Run a separate real GPU smoke before formal jobs.",
                      "Validate Fold0 quality and measured cost before the remaining formal queue.",
                      "Stage2 index, fold configurations and candidate catalogue must exist before evaluation.",
                      "No job, model score, submission or shutdown is executed by this planner."]}
    return plan, evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-train", "metadata", "cv-root", "cache", "identity-cache", "models-root",
                 "candidate-db", "stage2-index", "stage2-fold-configs", "formula-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, help="Shared verified immutable graph-byte directory")
    parser.add_argument("--formula-init-from-retriever", action="store_true",
                        help="Explicitly warm-start CF spectrum tower from its matching completed exclusion-set NN model")
    parser.add_argument("--pretrain-steps", type=int, default=10000)
    parser.add_argument("--finetune-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    options = vars(args).copy()
    output = options.pop("output")
    plan, evaluation = build_plan(**options)
    write_json(output / "training_plan.json", plan)
    write_json(output / "evaluation_manifest.json", evaluation)
    print(json.dumps({"status": plan["status"], "unique_exclusion_sets": 15, "training_jobs": len(plan["jobs"])}))


if __name__ == "__main__":
    main()
