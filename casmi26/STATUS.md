# Stage 1 真实官方数据已完成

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
- 可见测试是官方占位数据，不能据此报告泛化成绩。CV/LB 模型分数保持空值；Stage 2 未启动。
- 当前未连接 AutoDL，GPU 自动关机守护仅做 mock 验证，未宣称实际平台停机或计费验证。CPU Cloud 不触发该守护。

后续读取查询谱时只用观察字段，继续屏蔽结构标签和标签派生质量，新增外部候选后仍需应用各折 Class 3 黑名单。调用接口见 [README.md](README.md) 与 [CV 协议](docs/cv_protocol.md)。
