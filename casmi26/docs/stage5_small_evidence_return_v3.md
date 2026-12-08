# Stage5 R8 小报告回传与独立验收（v3）

当前是工具准备交付，**没有执行 pack、回传或正式结果验收**。不能据这些工具测试宣称 Stage5 CV、400题或 Dataset 已完成。Root 唯一执行远端/API/Git/关机；两个 helper 都不操作网络、队列、GPU 锁或电源。

## 固定工具与动作

- `collect_stage5_small_return_v3.py`：`plan` / 显式 `pack --execute` / 显式 `verify --execute`。
- `stage5_return_metrics.py`：控制端匿名 OOF 算术与 11 类 reference cohort 独立核验；无模型加载、拟合或原 HMAC key。
- 两个公开 scripts 镜像与私有执行文件内容逐字节一致；tests 仅调整为 repo-relative 入口与可选 fixture 根。

## R8 恢复证据的严格区分

本工具是独立新版本。旧 collector `c1edd334…c120`、指标核验器 `90725d66…8b36` 和全部旧退出记录保持原字节；v3 强制使用原指标核验器的完整 SHA，不修改科学指标算法。

三个新 phase 为 `stage5-r8-eval-v3`、`stage5-r8-release-runtime-v3`、`stage5-r8-formal-close-v3`。pack 与控制端 verify 共用恢复校验：

- R7 的 345 个 source members 只允许 forward wrapper 从 `c3881ed8…6037` 改为 `79680a4d…14c1`，另增加恰好旧 wrapper 快照和 `bfbb5ff1…d8d0` probe 两件。R8 的 347 件 inventory 原文必须为 `99ec141b…3935`。pack 实际验证封存 R8 的每件源码；控制端验证返回的 inventory 原字节与精确差异。
- 私有小 allowlist 增加 `context-adoption.actual.json`、compatibility 与实际 CUDA probe 聚合报告原字节、probe 的真实 command-bound spec/成功退出、历史 plan/R7 inventory、原 prepared spec/receipt、旧成功 prepare receipt，以及旧 `stage5-r6-eval-v2-full-contexts` 的原 spec 与 **FAILED/1/child1** exit。旧失败单独分类，不属于成功闭包，也不要求其退出零；不返回其 raw stdout/trace。
- adoption 保持准备时 `PENDING_NEW_COLLECTOR_BINDING_CHECK` 原文及两个 False 标志。完成确认必须另有新 full-contexts 的实际成功退出与 phase receipt，声明原 F0–3 的完整 binding 由原 collector 检查、F4 实际重建、旧失败记录未改。原 F0–3 仍归属原历史 producer，不重标为 R8 执行。
- actual compatibility 的 `scope` 为四段明确有限范围说明及两个 False 标志的结构化对象；不能改成字符串来迎合旧候选契约。probe 只证明六个真实 ICEBERG 新旧配对与六个新 GLACIER 控制，以及一个公开 MSG4M 空 author-root 反例和明确注入的错误传播边界；不证明全域逐 bit 相同，也不证明已识别实际 CASMI 失败请求。私有原 probe 仅含这些聚合和一个已标注公开反例，不含实际 CASMI 请求。
- formal 的 actual source context 与 finalizer completion 必须绑定相同 R8 inventory、compatibility/probe 和旧 wrapper 快照。runtime/formal 都必须使用实际新 portable release helper，两个实际 build receipts 的 wrapper SHA 必须一致；旧 `b31beeea…6367b` helper 不被接受。

不新增数组、权重或原 observations 回传。大 context 只核实际 producer 的 SHA 承诺及小回执；控制端不会声称重读未返回的 GB 内容。公开 source commitments 包含简短恢复来源披露，不含私有 proof 原文、路径或公开/私有分子结构。

## v3：独立法律补件与部署失败历史

旧 v2 collector `b876a2af…dee6` 逐字节保留。EVAL 仍是已实际完成的 `stage5-r8-eval-v3`；新的 runtime/formal 分别为 `stage5-r8-release-runtime-v3` 与 `stage5-r8-formal-close-v3`。本工具不将实际完成的 EVAL 等同于 native400、formal、Dataset 或 Kaggle 已完成。

v3 双端固定实际准备的三个 plan SHA：eval `08af1d29…26f5f`、runtime `29c2790d…47f7f`、formal `7f2d124b…1d75a`。未来若计划字节需变更，必须使用新的明确 scope 与工具版本，不能修改旧记录。

- 旧 `stage5-r8-release-runtime-v2-build-dev` 的原 plan/spec、`FAILED/1/child1` exit 和失败 phase receipt 单独作为历史小证据。它们不能加入成功依赖闭包、改标成功或冒认 CV/model 计算结果。
- 两个新计划必须携带同一 `license_supplement_receipt` 与 `license_supplement_execution` 实际描述符。补充件仅为 Git commit `aaab373e0954f1ce80e5a987ef20f0e2db67dc8d` 中原有的 extensionless `casmi26/LICENSE`：1085字节，SHA `b5f001e7a565f35d6f531f17748a31aed35f144b91439d9c17bc48140b94251f`，Git blob `d501454ce33cb6bca92169218e62777435b0e7cf`。
- 私有归档返回实际 installation receipt、parent acceptance、parent intent、观察到的 child exit、两个 SHA-pinned 小 operator source、Git provenance 和这份 1085 字节 notice。control 对 notice 重新计算 SHA-256 与 Git blob SHA-1；原 R8 inventory 仍为99ec的347个成员，不宣称变成348，也不改变数值代码、模型、数据或评分协议。
- installation JSON 单独存在不能证明安装进程成功：最后 fsync 失败可能同时留下 success candidate 与 `failure_actual.json`。必须核独立父进程确实观察到的 installer `exit0`、相同命令/installer SHA、parent acceptance，以及 failure receipt 不存在。pack 在真实 compute 文件系统再次只读确认不存在；control 只对返回的实际 producer 证据做闭合，不声称远程独立检查。
- 新 formal manifest 中 `LICENSE` 这一 source/notice 行必须精确对应上述1085字节。只有其余完整 native400、两棵生产树、最终 gate、Dataset READY、匿名 OOF 与 reference cohorts 等既有条件全部实际通过，才能达到最终回传闭包。

新增私有文件 `derived/deployment_recovery_actual.json` 与公开安全摘要 `source_commitments.json.deployment_recovery_disclosure`。摘要只包含旧失败状态/数值、347不变、notice SHA/大小及实际安装 receipt SHA；不发布私有路径、进程原日志、原始请求或凭证。

## 远端 pack

只有在现有 DAG 的实际 SUCCESS/exit0/child0、phase artifact 及 SHA 绑定全通过之后才打包。失败、缺项、未完成均 `BLOCKED` / exit78；不会把计划、RUNNING 或退出零单独当科学成功。

```bash
PYTHON -I -B SCRIPT pack --execute \
  --root /root/autodl-tmp/casmi26 \
  --eval-plan /root/autodl-tmp/casmi26/stage5/runtime/evaluation-plans/stage5-r8-eval-v3.json \
  --runtime-plan /root/autodl-tmp/casmi26/stage5/runtime/release-plans/stage5-r8-release-runtime-v3.json \
  --formal-plan /root/autodl-tmp/casmi26/stage5/runtime/release-plans/stage5-r8-formal-close-v3.json \
  --output /root/autodl-tmp/casmi26/stage5/archive/small-return-r8-final-v1
```

如 Dataset 已真实 READY，则同时追加：

```text
--dataset-ready ACTUAL_SAFE_READY_PROJECTION --dataset-inventory ACTUAL_PUBLISHER_INVENTORY
```

这两件必须用实际文件，不预填 attempt 编号，不重新序列化。缺两件时允许先做科学回传，状态仅 `SCIENCE_EVIDENCE_PACKED_DATASET_PENDING`；只有一件时 BLOCKED。若需重做必须使用新的输出目录并保留先前证明。

每次 pack 生成三件：

1. `stage5-small-private-evidence.tar.gz`
2. `return_manifest.json`
3. `pack_receipt.json`

Root 用现有受保护的 transport 拉回这三件。每件成员 size/SHA、原文 manifest SHA、压缩 tar SHA 都独立绑定。单叶 <=32 MiB、总原文 <=256 MiB、gzip <=128 MiB；没有打大型日志包、数据快照或目录递归搜集。verify 写解包文件前按实际成员总字节另留 32 MiB 公开投影余量；不足即 BLOCKED，避免控制端半途写满。Root 当前计划等 Dataset READY 后只做一次最终 pack，pending 阶段仅只读小报告。

## 明确的回传内容

所有原始文件保留 bytes 与包内相对层级。私有 tar 禁止直接进仓库。

- 三个原始 plans、现有成功 job 依赖闭包中的 spec / final running / exit / stdout log，以及存在的小 supervisor log；依赖只允许原 `stage5/runtime/jobs`。包含五个正式 NN、embedding/numeric 等实际上游。
- 10 个实际 phase receipts：evaluation 5、release runtime 3、formal close 2。
- evaluation 的 `full-contexts/{cv_input.json,collection_report.json,collection_progress.json}`、实际 retrieval-smoke24 health、CV report/markdown、匿名 OOF、五个 Top30 文件、两棵生产树 manifest/metadata。
- 5 个 NN 的 `training_report.json` / `fold_training_audit.json`，与实际 embedding handoff SHA 对齐并检查三轮正式 CUDA 完成；小 catalogue / embedding / native-FP / numeric / external handoff manifests。
- runtime `dev-release-spec.json` / build receipt / notebook、dev manifest；`bundle-smoke24` 和 `native400` 的 report/probe receipt，native400 原生隔离证明。
- formal `formal-bundle/stage5_bundle_manifest.json`；按 layout 指定的 **model_provenance/runtime_config/forward_config 三件实际 JSON**，保持包内层级；`formal-release-spec.json` / build receipt / notebook；`stage5_compliance_actual.json`、`actual-context/{actual_source_context,completion_receipt}.json`、`actual-review/{asset_review_actual,preparation_receipt}.json`。
- 真实 Dataset safe READY 和 inventory（如已存在）。归档中重命名为 `dataset/ready_safe_projection.json` 与 `dataset/inventory.json`，**内容原字节不变**。

不回传：任何4百万数组、NN/CF权重、优化器/训练状态、GB `outer_f.json`、原始 outer receipts（其 observations keys 包含 query ID）、原 HMAC key、原 ownfold index、原 native submission CSV、raw train/test/parquet、SDK/API journal、auth/entry配置。原始 stdout 只在私有 tar 明确 job allowlist 内保留，永不进入公开 payload。

## 不依靠 status 的关键验证

- pack 在远端重新对实际 native CSV 算 SHA，核 report/probe/native guard 与实际 dev manifest，要求 full400 / fallback0 / 所有当前测试真实推理 / fresh CUDA / Python3.13 / 系统 CUDA Torch / 十断言 / native IP 隔离和 spawn 继承。
- CSV 原文不回传；控制端重新核的是上述实际 producer 证据、SHA 与成员 bytes，不会声称在无 CSV 下重新化学评分。
- pack 实际读取两棵小生产树的 model 文件计算 SHA，核 manifest/metadata/actual formal model row，以及生产 NN/CF/embedding/forward asset maps。只 hash 小树，不加载、不拟合、不把树或大 checkpoint 加入 tar。
- HMAC 对齐由远端 SHA-pinned 原 cohort audit 模块实际执行，使用已有完整 private index + 原 key。之后只生成 1250行私有桥 `{query_id_hash, truth_key, fold}`。原 query ID / SMILES / key 不返回，桥永不公开；控制端明确只验证远端实际 HMAC receipt 的 SHA 绑定，**不声称无 key 独立重算 HMAC**。
- 原始 outer receipt 只派生 timing/CUDA/pool summary，记录原 receipt SHA 和原 feature SHA，明确不会为了归档重读 GB feature 内容。

## 控制端 verify

```bash
python -I -B SCRIPT verify --execute \
  --archive LOCAL/stage5-small-private-evidence.tar.gz \
  --manifest LOCAL/return_manifest.json \
  --receipt LOCAL/pack_receipt.json \
  --output NEW_PRIVATE_VERIFIED_DIRECTORY \
  --metrics-source scripts/stage5_return_metrics.py \
  --reference-audit REFERENCE_ROOT/pretraining-membership/public_msg_reference_membership_audit.json \
  --msg-tsv REFERENCE_ROOT/MassSpecGym1.5.tsv \
  --author-labels REFERENCE_ROOT/source/ms-pred/data/spec_datasets/msg/labels.tsv \
  --project-root SEALED_R8_PROJECT
```

reference 四参数可以暂不传，只生成算术核验；此时即使 Dataset 已 READY，也只返回 `VERIFIED_SCIENCE_RETURN_REFERENCE_COHORTS_PENDING`，不会最终 `READY_FOR_ROOT`。Dataset 未 READY 返回 `VERIFIED_SCIENCE_RETURN_DATASET_PENDING`。最终两者真实完成才 `VERIFIED_STAGE5_RETURN_READY_FOR_ROOT`。

验证拒绝路径穿越、重复成员、symlink/hardlink/PAX、额外成员、拼接 gzip、超限解压、任一成员 size/SHA 改变；不使用 extractall。再次核小 DAG/exit/phase/formal布局与 native/生产树证据。

匿名 OOF 必须 28000行、12列、14种方法、1250个唯一 hash、NP250、每fold250/NP50，包含所有 miss=0；按真实 rank 重算 MRR/recalls、覆盖率、同池 ablation 与质量目标，保留 base in-sample、非strictnested、生产 OOF/集成 shift、用户权重假设等限制。Top30 检查真实字段、排序、贡献界限；原结果没保存完整79维逐fold重要性，不谎称重新计算全79 importance。

11 cohort 使用原本真实 SHA 绑定 MSG/author reference 文件，以私有桥 official literal IK14 等值 join；不会对数十万候选重跑官方化学规范化，也不把 reference membership 当历史 exact exposure。

## 输出与 Kaggle 准备

只有 `verified/public_payload/` 可以由 Root 审查后进仓库，包含 aggregate JSON、匿名 OOF、source commitments 与 payload SHA 清单。代码主动剔除 private bridge/path/source-records 并扫描桥中 literal keys，不公开原 query ID、GT、SMILES、key 或 raw log。

Kaggle `prepare` 应使用：

- `verified/private/stage5/release/stage5-r8-formal-close-v3/formal-bundle/stage5_bundle_manifest.json` 及其三个 layout JSON。
- `verified/dataset/inventory.json` / `verified/dataset/ready_safe_projection.json` 原始 bytes SHA。
- Root 已实际347文件核验的 `sealed-r8-control/casmi26` 作为 project_root，不用当前工作树。

验证器和 collector 都没有 shutdown。Root 在实际归档与最终闭包验收之后再按既定授权处理关机；网关404不作停费证明。Kaggle Save、CodeSubmit、分数与 Git 由 Root 另行实际执行。
