# Stage5 最终来源闭环报告（additive Renderer4）

`scripts/render_stage5_actual_report_v4.py` 只承接最终 `casmi26-stage5-small-return-v5` 已验证回传；不改写已有 Renderer1–3，不执行训练、推理、API、关机或 Git，不覆盖实际报告／STATUS／ledger。

最终阶段固定为 eval-v3／runtime-v3／formal-v5，formal plan 原字节 SHA 为 `00adc2737b4b3e79d02df8e17d247f3fd379dd602cb21469a1956d353682108f`。旧 runtime-v2 FAILED／1、formal-v3 与 formal-v4 FAILED／78 均必须保留在成功闭包之外。CF 辅助引用登记、完整来源预检两项最终 reconciliation flags 必须真实为 true。

新增检查与披露：

- 五折 CF 各 155 项原 producer guard 全部保留 SHA；其中 137 项 code guard、18 项按原 producer 契约登记为 guarded-reference 辅助 evidence。辅助 evidence 包含 Notebook；这是本次登记角色，**不声称 Notebook 文件本身不可执行**。原数据／模型祖先保持，不重新训练或重跑 CV／原生 400 题。
- 最终 stock gate `573d4fa45d56dbe42ee10d239ce2cb211723b77bfa398af64c278d6a63c7df10` 实际检查全部 388 项资产字节，三个 child exit codes 精确为整数 0；回执与退出证明必须是最终回传清单中的真实 SHA 叶文件。类型登记或“准备完成”不能代替该实测证明。
- 12 个未列入资产表的 Numba 缓存共 534,849 字节按原 inode 与全部字节保全至包外，缓存数据未销毁；原列明 385 项资产及模型／科学结果不变。

所有旧人口／14 方法／质量目标／Top-30／消融／cohort／LICENSE／原生 Python3.13 CUDA 全 400 题检查仍保留。AutoDL 400 题计时明确属于 20-worker 配置，不是 Kaggle 4 核／T4 全 400 题速度证明。Kaggle Public3 是 3 个真实推理分子＋397 格式保底，隐藏代码重跑须全量推理；没有真实新提交 COMPLETE 分数就不生成 LB 行，旧 Stage4 0.215 不会冒充 Stage5 分数。

```text
python scripts/render_stage5_actual_report_v4.py \
  --verified-root ACTUAL_VERIFIED_V5_RETURN_DIRECTORY \
  --as-of ACTUAL_TIMEZONE_AWARE_OBSERVATION_TIMESTAMP \
  --kaggle-public-summary ACTUAL_CONTROLLER_PUBLIC_SUMMARY_JSON \
  --output-dir NEW_DRAFT_DIRECTORY
```

Kaggle 参数可在尚未完成时省略。输出仅为新草案，实际关机状态／Git 结果仍由控制端据证据补记。

测试只用小型合成 schema fixture；完整来源预检证明的固定 SHA 在测试进程内暂时替换为合成叶 SHA，同时独立检查生产源码固定的真实 SHA 常量。测试不修改生产源码，不使用真实私有证明，也不构成实际科学或平台成功证据。
