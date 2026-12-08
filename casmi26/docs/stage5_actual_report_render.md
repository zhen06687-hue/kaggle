# Stage 5 实际报告渲染器

`scripts/render_stage5_actual_report_v1.py` 只承接**已验证的最终小回传**，生成新的报告与 ledger 草案，不执行训练、推理、API、关机或 Git。它拒绝 Dataset／参考队列尚未闭环的回传；当前运行状态与报告不会被它自动修改。

必须先由小回传验证器得到 `VERIFIED_STAGE5_RETURN_READY_FOR_ROOT`，并保留原始 `return_manifest.json`、其 SHA 绑定的正式包／native400 证明及 `public_payload`。渲染器逐 SHA／大小检查所需叶文件，核验 1,250 个分子／NP250／2,000 视图／28,000 行口径、14 种方法、实测 Top-30、完整 Python3.13 CUDA 400 题及十项断言、OS 断网与 spawn 继承证明。

```text
python scripts/render_stage5_actual_report_v1.py \
  --verified-root ACTUAL_VERIFIED_RETURN_DIRECTORY \
  --as-of ACTUAL_TIMEZONE_AWARE_OBSERVATION_TIMESTAMP \
  --kaggle-public-summary ACTUAL_CONTROLLER_PUBLIC_SUMMARY_JSON \
  --output-dir NEW_DRAFT_DIRECTORY
```

`--kaggle-public-summary` 可省略。只有实际 Stage 5 新提交为 COMPLETE、存在分数，且绑定同一正式包／Dataset／完整 Public3 验证，才生成 LB 行。旧 Stage 4 提交不能复用。三题真实推理＋397 格式保底及其线性外推，不证明隐藏 400 题已执行或 T4 45 分钟目标达标。

输出为 `stage5_clean_report.draft.md`、`leaderboard_rows.draft.json` 与 `render_receipt.json`，不覆盖旧文件。NP 三视图不是互斥 Class，ledger 的 Class 成员列保持为空。报告如实保留失败的质量目标、负消融差值、空组／小样本、非 nested／生产分布变化、有限 GPU 兼容样本、旧上下文复用及历史间接 NIST 背景等限制。最终审核、ledger 去重、实际关机／Git 结果仍由控制端记录。

此工具不重新训练树、不重新读全量模型／数组、不在控制端重算私有 HMAC，也不重放含测试 ID 的原生提交表。测试只用小型合成 schema fixture，不能充作实际科学或平台成功证明。
