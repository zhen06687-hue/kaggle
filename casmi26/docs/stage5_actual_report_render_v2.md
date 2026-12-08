# Stage5 部署补件后报告渲染（additive v2）

使用 `scripts/render_stage5_actual_report_v2.py` 承接 `casmi26-stage5-small-return-v3` 的**实际最终已验证回传**。原 v1 源码保持原字节，不将失败的旧 runtime 阶段改写为成功。

新渲染器保留 v1 的全部人口、MRR／NP 三视图、Top-30、消融、cohort 小样本、native Python3.13 CUDA 400 题／十项断言及 Kaggle 真实分数检查；精确接受 `stage5-r8-eval-v3`、`stage5-r8-release-runtime-v3`、`stage5-r8-formal-close-v3`。它额外要求：

- 最终回执 `deployment_license_recovery_reconciled=true`；
- 新 runtime／formal 各真实阶段位于成功闭包，旧 `stage5-r8-release-runtime-v2-build-dev` 的 FAILED／1／child1 留在成功闭包之外；
- 原 347 文件源码 inventory 与数值代码／模型不变，独立补入的 `LICENSE` 为 1,085 字节、SHA-256 `b5f001e7a565f35d6f531f17748a31aed35f144b91439d9c17bc48140b94251f`；
- 实际安装回执 SHA 必须对应本次返还清单中的真实小文件，并通过 SHA／大小核验。

报告增加原 runtime-v2 缺少无扩展名 LICENSE 通知文件的失败与新部署补件记录；这不构成模型或 CV 失败，也不要求重训或重评已完成的 CV。渲染器不负责安装通知、不执行计算或 API，不覆盖现有报告／STATUS／ledger。

```text
python scripts/render_stage5_actual_report_v2.py \
  --verified-root ACTUAL_VERIFIED_V3_RETURN_DIRECTORY \
  --as-of ACTUAL_TIMEZONE_AWARE_OBSERVATION_TIMESTAMP \
  --kaggle-public-summary ACTUAL_CONTROLLER_PUBLIC_SUMMARY_JSON \
  --output-dir NEW_DRAFT_DIRECTORY
```

Kaggle 参数可省略；未取得真实新提交 COMPLETE 分数时没有 LB 行。其余使用及限制见 [原渲染说明](stage5_actual_report_render.md)。公开测试为小型合成 fixture，不是实际 CV／平台成功证明。最终人工审核和实际关机／Git 结果仍需控制端补记。
