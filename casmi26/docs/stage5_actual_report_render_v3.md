# Stage5 正式资产来源登记恢复后报告（additive v3）

`scripts/render_stage5_actual_report_v3.py` 只接受 `casmi26-stage5-small-return-v4` 的实际最终已验证回传。原 v1、v2 源码保持原字节；新版本保留全部科学人口、质量目标、Top-30／消融、cohort、LICENSE 补件、native400 和 Kaggle 真分数检查。

精确阶段为 `stage5-r8-eval-v3`、`stage5-r8-release-runtime-v3`、`stage5-r8-formal-close-v4`。原 formal-v3 machine-gate 的 FAILED／78／child78 必须保留在成功闭包之外。最终验证回执须有 `formal_metadata_recovery_reconciled=true`；公开披露与私有原始清单中的 `derived/formal_metadata_recovery_actual.json` 要说明：只补 3 项来源登记，原已测开发包 385 项资产字节不变，不重训、不重评 CV、不重跑已经成功的原生 400 题。旧 runtime-v2 的 LICENSE 失败历史也继续保留。

AutoDL 实际 400 题计时须明确为 20-worker 配置（800 个准备任务、失败 0、只读 mmap）。它不是 Kaggle 4 核 CPU／T4 全量速度证明，也不表示持续占满 20 核。Public3 与隐藏完整推理、外推与实测仍分别报告。

```text
python scripts/render_stage5_actual_report_v3.py \
  --verified-root ACTUAL_VERIFIED_V4_RETURN_DIRECTORY \
  --as-of ACTUAL_TIMEZONE_AWARE_OBSERVATION_TIMESTAMP \
  --kaggle-public-summary ACTUAL_CONTROLLER_PUBLIC_SUMMARY_JSON \
  --output-dir NEW_DRAFT_DIRECTORY
```

Kaggle 参数可省略；没有真实新提交 COMPLETE 分数时不生成 LB 行。新控制器可独立披露 Notebook writer 是 bundle 外的控制端生成器，渲染器不将它误称为已测部署资产，也不虚构隐藏 400 题结果。

输出仍是全新报告与 ledger 草案，不覆盖当前报告／STATUS／ledger，不执行 API、计算、关机或 Git。最终审核与关机／Git 结果由控制端补记。测试是小型合成 schema fixture，不是实际科学或平台成功证明。通用使用与限制见 [v1](stage5_actual_report_render.md) 和 [v2](stage5_actual_report_render_v2.md)。
