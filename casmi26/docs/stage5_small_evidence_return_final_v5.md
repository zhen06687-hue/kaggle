# Stage5 最终小回传（v5）

本工具只打包和核验已经实际完成的证据。它不训练、不推理、不启动队列、不访问 API、不提交比赛，也不关机。计划、准备回执、历史失败与真实成功分别校验；任何缺项均 BLOCKED。保留 v1/v2/v3 及未冻结 v4，指标核验器仍为原 `90725d66…8b36`。

## 固定实际范围

- EVAL `stage5-r8-eval-v3`，计划 `08af1d29…26f5f`。
- RUNTIME `stage5-r8-release-runtime-v3`，计划 `29c2790d…47f7f`。
- FORMAL `stage5-r8-formal-close-v5`，计划 `00adc273…2108f`。
- 原 R8 347 项 inventory `99ec141b…3935` 保持不变；独立恢复的 MIT LICENSE 为1085字节、`b5f001e7…4251f`，另有实际 child exit0/无 failure 的父进程验收。

上述计划的完整实际 SHA 固定在代码中。即使输入 JSON 声称成功，错误计划、缺失终止记录、未完成正式包或不一致的原字节均不能通过。

## 三段来源修复

1. 原851 context → 853 context：只注册原385个已测资产中缺失的三项元数据来源，并追加一个原 Stage1 producer 的窄分类修正。原 source registry、inventories/producers 前缀保留，17个原父 SHA 全保留，15项仍为 code，精确两个配置/依赖记录为 evidence。独立 receipt 为 `f970…d463`。
2. 853 → 6b8 context：追加五个原 CF producer 的 `priority39` 窄分类覆盖。每折原155个 guard SHA、原 data/model 父全部保留：137个 code guards 与精确18个辅助 guarded-reference evidence。辅助引用包含 Notebook；分类只描述其在原 producer 中的角色，不声称 Notebook 本身不可执行。原 producer 前缀完整保留；`505d…54a4` 准备 receipt 仍明确 **PENDING_FULL_GATE**。
3. 独立实际 FULL388 preflight：`81e3…7e8e` 与 command-bound 成功退出 `051e…645e`，三个真实子进程退出为 `[0,0,0]`，原 stock Gate `573d…df10` 实际逐字节检查388项。它不冒称正式 phase 已完成；当前 Formal5 的实际成功仍须另外存在。

旧 runtime2 的 FAILED1、旧 formal3/formal4 的 FAILED78 原 plan/spec/exit/失败 phase 分别保留，位于成功闭包之外。不得改标成功或当作 required-code0 上游。12个未列入385资产清单的 Numba 缓存、共534849字节，已原 inode/SHA 保全到包外；仅返回其小证明，不返回缓存字节，不删除唯一信息。

## 唯一远端 pack

Root 等正式包及 Dataset 实际 READY 后执行一次。所有下列文件都必须是真实原字节；不要预填 READY attempt 或重新序列化发布器 inventory。

```text
PY -I -B COLLECTOR_V5 pack --execute --root R
  --eval-plan S/runtime/evaluation-plans/stage5-r8-eval-v3.json
  --runtime-plan S/runtime/release-plans/stage5-r8-release-runtime-v3.json
  --formal-plan S/runtime/release-plans/stage5-r8-formal-close-v5.json
  --dataset-ready ACTUAL_SAFE_READY --dataset-inventory ACTUAL_INVENTORY
  --output NEW_EMPTY_SMALL_RETURN_DIRECTORY
```

输出仍为 `stage5-small-private-evidence.tar.gz`、`return_manifest.json`、`pack_receipt.json`。所有显式成员实际 size/SHA、tar SHA、内外 manifest 原字节均绑定。上限：单叶32 MiB、raw总量256 MiB、gzip128 MiB、600成员；控制端按**实际 raw 字节总和再留32 MiB**，不把上限相加当作实际空间要求。

回传保留：三计划及成功科学 job 闭包、小报告/明确 stdout allowlist、五个真实 NN 报告、各小 manifest、实际 CV/Top30/消融、匿名 OOF、native400与正式 gate/包证明、三个 formal layout JSON、READY/inventory原字节、上述恢复链的小 JSON。

不回传：任何数组、NN/CF checkpoint、optimizer、GB outer JSON、带原 query observations 的 outer receipt、原 HMAC key、原 ownfold index、native submission CSV、原训练/测试数据、API/SDK journal、身份配置、远端入口或 Numba 二进制缓存。

## 控制端 verify

```text
PY -I -B COLLECTOR_V5 verify --execute
  --archive LOCAL/stage5-small-private-evidence.tar.gz
  --manifest LOCAL/return_manifest.json --receipt LOCAL/pack_receipt.json
  --output NEW_PRIVATE_VERIFIED_DIRECTORY
  --metrics-source scripts/stage5_return_metrics.py
  --reference-audit ACTUAL_REFERENCE_AUDIT
  --msg-tsv ACTUAL_MSG15_TSV --author-labels ACTUAL_AUTHOR_LABELS
  --project-root SEALED_R8_CONTROL_PROJECT
```

远端由原 SHA-pinned cohort 模块用既有 key 实际验证 HMAC/1250 ownfold join，仅返回1250行私有 `{query_id_hash,truth_key,fold}` 桥。控制端不声称在无 key 时独立重算 HMAC；它独立核验28000行匿名 OOF 的真实 rank 算术、全量分母/缺失零分、Top30/paired ablation，以及11类 reference cohort 的 literal IK14 join。reference overlap 不等于 exact historical exposure；NP未见子群样本很小。用户 `.17/.50/.33` 是假设权重；非 strict-nested、不声称无偏。

native400 CSV 不回传。远端实际重核 CSV SHA 和原十断言/完整400/0fallback/真实 CUDA313/原生 IP 隔离与 spawn 证明；控制端只闭合实际 producer bytes，不谎称重新化学评分。实际1501.834秒是 AutoDL **20 workers** 的400题结果，不是 Kaggle T4/4核全量耗时证明。

完整闭包必须 Dataset READY 与 reference cohort 实际重核都完成，输出 `VERIFIED_STAGE5_RETURN_READY_FOR_ROOT`。否则只给明确 pending 状态。Kaggle Public3、隐藏全量重跑、CodeCompetitionSubmit、线上分数、Git 和停机都由 Root 后续实际操作，不由本工具推定成功。

## 公开输出

只有 `verified/public_payload/` 可供审查后进入仓库：四个安全文件（匿名 OOF、metrics aggregate、cohort aggregate、source commitments）及 payload manifest。全部私有原文、桥、路径与日志均不得公开。最终 renderer 使用 v5 format/正式5路径，并保留类型修复、历史失败、FULL388与缓存保全的安全摘要。

公开脚本与私有执行文件逐字节相同。新小 contract fixtures 不执行真实科学任务；可选 CF 测试只有显式提供原私有元数据时才运行，不把私有证据复制进仓库。
