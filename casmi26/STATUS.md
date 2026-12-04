# 当前状态：Stage 3 基础数据就绪，GPU smoke 待重跑

Status: **STAGE3_GPU_SMOKE_INTERRUPTED_SETUP_ERROR**。更新：2026-12-04（Asia/Shanghai）。

RTX PRO 6000 Blackwell 96GB、22 核 CPU、110GiB 实例上完成：Stage 1 全量重建 **35/35 原 SHA 一致**；2,539,608 条观察谱图 mmap、277,566 条官方身份/质量/分子式机械缓存、六来源候选输入准备。实际 GPU FP32 batch 1/32 差异为嵌入 1.19e-7、指纹 logits 2.03e-6，均通过 1e-5 门槛；BF16 硬件检查通过。最新完整 CPU 回归 **470 passed、0 skipped**。

候选基准脚本误用了镜像缺失的 `/usr/bin/time`，返回127，控制器归档全部活动日志后执行远端关机保护。脚本已改用 Bash 内置 `time`，可审阅配方见 `scripts/jobs/`。并行的两分钟训练 smoke 被中断，尚无正式权重、新 CV 成绩或 Kaggle 提交；不能标记 STAGE3_COMPLETED。

当前只配置 SSH/Jupyter 执行凭证，无法从关机状态自行开机。关机命令后服务连接断开，平台电源状态仍缺少独立 API 证明，严格字段 `autodl_shutdown_verified` 为 false。恢复实例与有效直连入口后，只需接续未完成任务。完整证据见 [Stage 3 报告](reports/stage3_retrieval_report.md) 和 `reports/stage3-20261204-gpu/session.json`。

合规核心来源名单去重前不足约600万，千万级候选库尚未构建。生物相关性优先与独立专利扩展库的范围选择仍待确认；专利结构未混称为天然产物。见 [来源审计](docs/stage3_source_audit.md) 与 [PubChem 扩展审计](docs/stage3_pubchem_expansion.md)。

---

以下保留 Stage 2 与 Stage 1 执行历史。

# 当前状态：Stage 2 已正式提交，等待评分

Status: **STAGE2_SUBMITTED_SCORING_PENDING**。更新：2026-12-04（Asia/Shanghai）。Stage1完成后已按`2.md`进入Stage2；真实五折MRR@25为0.186582 / 0.189781 / 0.193222 / 0.203751，297项测试通过，400分子本地离线推理约19分钟。Kaggle私有CPU/断网Notebook第二版已成功完成（44.54分钟，全部10项断言通过），正式提交59318980等待隐藏评分，LB暂空。详细状态、消融及运行链接见[STAGE2_STATUS.md](STAGE2_STATUS.md)。

**Stage1身份统计补充：**全277,566条官方直接Canonicalize审计发现旧辅助映射有2条差异；官方唯一键为274,195，原始键变化为4,467/277,566＝1.609346966%。旧历史274,193及4,469描述Enumerate/PickCanonical辅助命名空间。全量五折/原组别名隔离及跨fold核验通过，1250分子池完全不变；本次CV最终排名均经真实官方AST核对一致。见[完整复核](reports/stage2-20261204-full/stage1_literal_official_identity_audit.json)及[修复说明](reports/stage2-20261204-full/identity_boundary_remediation.json)。

以下保留Stage1当时的执行记录和产物路径。

---

# Stage 1 历史执行记录

Status: **STAGE1_COMPLETED**。更新：2026-12-03（Asia/Shanghai）。

本次运行 `stage1-official-full-20261203` 在当前 CPU Cloud 完成，耗时 16.86 分钟；没有启动 AutoDL GPU、训练模型、进入 Stage 2 或提交排行榜。

| 实测项目 | 结果 |
| --- | ---: |
| 训练谱图 / 可见测试谱图 / 测试分子 | 2,539,608 / 1,213 / 400 |
| 原始唯一 SMILES / 原始 inchikey14 | 277,566 / 275,810 |
| 规范化二维结构 | 274,193 |
| 原始键变化（按唯一 SMILES） | 4,469 / 277,566 = 1.6100675% |
| 规范化失败 / 超时 | 0 / 0 |
| 清洗后可用谱图 | 2,418,827 |
| 验证分子 / 五折每折 | 1,250 / 250 |
| 验证查询谱图 | 7,414，100% 来自两库 Enveda timsTOF |
| 单元及集成测试 | 120 passed，含官方 v14 规范化一致性 |
| 独立产物检查 / SHA-256 文件 | 596 项通过 / 35 个全部一致 |

规范化固定 RDKit `2026.03.3`，移除立体信息后使用官方默认枚举器。274,533 个 SMILES 枚举完成，1,116 个达到 MaxTautomers，1,917 个达到 MaxTransforms；后两类按官方默认上限产生有效结果，但不表示穷尽枚举。626 个带净电荷的唯一 SMILES 有有效结构键，但不定义中性质量；对应 11,748 条谱图因此不进入需要中性质量的清洗/CV池，不是规范化失败。

验证池为全部 250 个天然产物样例与 1,000 个质量分层 Enveda-180 分子。五折的 Class 1/2/3 分别为 53/99/98、52/99/99、53/99/98、52/99/99、53/99/98。独立跨库参考不足时按协议调整实际比例，未伪造等比例类别。分子、谱图指纹、候选黑名单、查询无标签和来源限制全部验证通过。Class 2/3 只是受控的本地新颖性代理，不宣称真实 PubChem 收录情况。

ppm 算术核验覆盖全部元数据，其中 2,523,628 条可比较，15,980 条缺少有效中性质量/m/z/记录ppm，0 条不支持的加合物。重算的有符号 ppm 与源记录的残差并非普遍为零：绝对残差 <0.01 ppm 比例为 0.1383%。不同上游误差定义、电子质量约定和 m/z 舍入需要区分，详见[误差定义诊断](reports/stage1-official-full-20261203/ppm_definition_diagnostics.md)；没有据此改写原数据或放宽核验结果。

## 产物与接续边界

- [全量 EDA](reports/stage1_eda_report.md)、[规范化审计](reports/stage1-official-full-20261203/molecule_normalization_audit.json)、[ppm 核验](reports/stage1-official-full-20261203/adduct_ppm_crosscheck.json)。
- [五折协议摘要](experiments/cv_protocol_summary.json)、[独立验证](reports/stage1-official-full-20261203/independent_validation.json)、[完整运行记录](experiments/stage1-official-full-20261203.json)、[源码与运行环境](reports/stage1-official-full-20261203/execution_provenance.json)。
- [大文件清单及哈希](artifacts_manifest.json)。原始文件位于 `/workspace/kaggle/enveda-casmi-2026/data/`；映射与清洗索引位于 `/workspace/casmi26-artifacts/processed/`；五折的 30 个私有 Parquet 位于 `/workspace/casmi26-artifacts/cv_splits/`，均未入 Git。
- 可见测试是官方占位数据，不能据此报告泛化成绩。在该Stage1运行结束时，CV/LB模型分数为空且Stage2尚未启动；之后进度以页首当前状态为准。
- 当前未连接 AutoDL，GPU 自动关机守护仅做 mock 验证，未宣称实际平台停机或计费验证。CPU Cloud 不触发该守护。

后续读取查询谱时只用观察字段，继续屏蔽结构标签和标签派生质量，新增外部候选后仍需应用各折 Class 3 黑名单。调用接口见 [README.md](README.md) 与 [CV 协议](docs/cv_protocol.md)。
