# Isolated 0.531 fork experiment

> 最新状态（2026-12-08）：AutoDL 12 题真实诊断已核验；Kaggle v1 超时停止。仅修改时限的 v2 已接受，平台 540 分钟、内部 525 分钟（8.75 小时），替代旧 60／180 分钟要求。最后只读核验北京时间 20:39:57 为 RUNNING；本地监控已停止，用户完成后手动提交。没有本轮完整 400 题、CV 或新 LB 成功证明。下文预检描述是当时快照，最新证据以 [Stage6B 报告](../../reports/stage6B_slot1_fusion_report.md) 为准。


This directory contains an independent experiment based on the user-selected
`zgs6666/casmi26-lb-0-531-neural-rank-1-swap`, Version 2. Its exact downloaded
source SHA-256 is
`ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a`.
The original Notebook and `casmi26/src/` are preserved.

The original 25 mounts comprise 23 Datasets, one Notebook output and the
competition. The fusion builder preserves those references and adds our
Stage5 private Dataset Version 2. Kaggle's returned original metadata does not
include every historical input version ID, so those mounts are not described
as fully version-pinned. Upstream assets retain their own licenses; see
[the input audit](notes/input_risk_audit.md).

The user subsequently authorized skipping the expensive NP250 rerun after the
eight-query GPU diagnostic, and proceeding with a fixed-prior online experiment.
The NP250 construction and evaluation helpers are retained as unexecuted work;
their unit tests are not a new CV result. X1Full declares training on all
official training identities, and other upstream checkpoint memberships remain
unverified. Results here must not be called an unbiased or strictly leak-free
estimate of hidden-test performance. A higher leaderboard score is a target,
not a promised result.

The candidate-only adapter computes each fold's scalar scores separately and
then combines them. It does not average vectors from different latent spaces,
open the full catalogue, or load the full embedding indices. Its formula model
is our existing FormulaNet; candidate-conditioned logits are not official
MIST-CF pretrained probabilities. See [the adapter design](notes/stage5_adapter_design.md).

The independent GPU diagnostic scores eight public queries with the exact
baseline Top25 candidates. It writes diagnostic reports and scores, without a
competition CSV or changes to the original rankings. CPU unit tests and a
successful Notebook save are not evidence of actual GPU execution or CV gain.

The requested fixed priors are 0.15 for the Stage5 channel in the ICE-blind
branch and 0.08 in the covered branch, preserving the original channels'
relative weights. Rank-1 protection and the 0.825 library guard remain in
place. Formula groups with no informative Stage5 evidence keep the exact
original weights. Trusted outliers use the original request's permitted
conservative pruning option, applied through a shared test view. This is
recorded as actual zero weight, not a claim that multiplying intensities by
0.1 implements attention or aggregation weights.

Original public Version 2 outputs prove twelve real predictions and 388
placeholder rows; C2 does not apply swaps in that public run. Production must
retain the original hidden full-inference branch. Public placeholder timings
and differences must not be relabelled as a measured 400-molecule hidden run.

Run the local helper tests from the repository root:

```sh
/workspace/stage3-venv/bin/python -m pytest casmi26/forks/slot1_0531_opt/tests -q
```

Actual execution results and submission details will be recorded in
`casmi26/reports/stage6B_slot1_fusion_report.md`. Raw validation labels, query
tables, model checkpoints, credentials and signed download URLs stay outside
the repository.
