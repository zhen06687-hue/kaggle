# Enveda CASMI 2026：比赛要求与调研状态

更新：2026-12-03（Asia/Shanghai）。本轮已读取官方 Data 和 Overview 实时正文，规则另经官方页面索引核对。**Kaggle API 认证、三文件下载及全量 CPU Stage 1 已完成；没有训练或排行榜成绩。** 精确统计见 [实测审计](reports/2026-12-03/DATA_AUDIT.md)。

## 比赛做什么

根据小分子的 LC-MS/MS 串联质谱，推断二维化学结构，以 SMILES 表示。同一分子可能对应多个碰撞能量、多个加合物的谱图，需要把这些证据合并为一份候选排名，不能给每条谱图各交一行。

测试覆盖三类问题，比例和每个分子的类别均保密：已有公共参考谱图的结构；公共结构库中存在但没有参考谱图的结构；公共结构库之外、需要从头生成的结构。因此谱库检索、候选结构检索及结构生成可能需要组合，具体方案等待后续规划。

## 评测和提交

- 指标：分子级 **MRR@25**。第一个正确候选排第 r，得分为 1/r；25 个内未命中得 0；最后对分子取平均。例如第一名命中得 1，第二名命中得 0.5。
- 每个测试 `molecule_id` 恰好一行；CSV 列为 `molecule_id,smiles`。`smiles` 字段中用英文分号 `;` 连接最多 25 个候选，最可能的排在最前。
- 缺少必需列、空提交、必需字段为空、重复分子 ID 或单分子候选超过 25 都会被拒绝。
- 匹配先按 RDKit **2026.03.3** 做互变异构规范化，再比较 InChIKey14；不要直接用原始 SMILES 字符串相等判断命中。官方评测不要求区分立体化学及等价互变异构形式。
- 必须通过 **Kaggle Notebook** 提交并生成 `submission.csv`；CPU 或 GPU 运行均不超过 **9 小时**，最终推理**禁止联网**。AutoDL 可承担训练，但权重、依赖和候选库须能搬入离线 Notebook。
- 公开榜约使用 33% 的隐藏测试，最终榜使用另外约 67%。

来源：[官方概览](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/)、[评测](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation)、[代码要求](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/code-requirements)、[排行榜](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)。

## 时间和参赛限制

| 事项 | 官方 UTC 时间 | 北京时间 |
| --- | --- | --- |
| 开始 | 2026-09-14 | 以官方页面为准 |
| 报名、合队截止 | 2026-12-07 23:59 | 2026-12-08 07:59 |
| 最终提交截止 | 2026-12-14 23:59 | 2026-12-15 07:59 |

最多 5 人组队；每天最多 5 次提交，最终可选最多 2 次提交。奖金总计 50,000 美元。截止日期取官方绝对日期，不根据搜索摘要的“还剩几天”推算。

来源：[赛程](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/timeline)、[规则](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules)。

## 数据与验证要点

实测 **3 个文件、合计 3,038,178,844 字节**：训练集 2,539,608 条谱图、18 列、275,810 个原始 `inchikey14`；可见测试集 1,213 条谱图、12 列、400 个分子；提交示例 400 行。官方隐藏测试描述约 1,500 条谱图、400 个分子，均在 Bruker timsTOF 上采集。详细字段、来源库和本地审计见 [data.md](data.md)。

**公开 `test.parquet` 取自训练样例，Kaggle 重跑时会替换为隐藏测试。** 公开测试上的精确检索只能用于验证管线，不应作为泛化分数。真实验证需按分子分组，并检查跨谱库的同结构重复及评分规范化后重合。

本轮逐谱精确比对确认：可见测试的全部 1,213 条谱图在训练集中各出现一次，均来自 `enveda-180`。这符合官方占位文件说明，不能据此宣称模型具有泛化能力。

## 外部资源和保存约束

允许使用符合规则的公开免费数据及预训练模型，但“能下载”不等于许可证自动兼容获奖交付。比赛数据标注 CC BY-NC 4.0；规则限制向未接受规则的人分发比赛数据，并限制比赛期间队外私下分享。获奖交付还包括训练/推理代码与可复现说明，获奖代码许可为 MIT。

主办方的具体澄清应与正式规则一起审查：

- [欢迎帖](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359)要求依赖资源的商业使用、再分发权利可兼容交付。
- [MassSpecGym 澄清](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991)：MassSpecGym 及基于其训练并以宽松许可证发布的模型可以使用；重点排除 NIST、METLIN 等限制模型权重分发的商业资源。
- [Enveda-180 澄清](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148)：主办方确认其 Zenodo 发布数据可以使用。
- 规则对输入数据/预训练模型有例外条款；不能简单把全部非商业许可资源归为禁止。每项依赖仍需记录来源、版本、许可证和适用的主办方回复。

GitHub API 在本轮核验时返回本仓库为 **public**，与最初创建时的私有状态不同。本轮只写入可公开的调研与执行约定；不改变仓库访问权限，也不上传凭证、原始比赛数据或未核实可公开的衍生物。

公开比赛代码时，Rules 的 Public Code Sharing 条款还要求在本比赛 Kaggle 论坛或 Notebook 向所有参赛者同步提供，并适用不限制商业用途的 OSI 许可。本轮新增内容限文档、汇总统计、文件清单与审计依赖版本；独立审计脚本留在忽略目录中。现有 Stage 1 代码的 Kaggle 同步发布状态未核实。

## 当前阻塞与接续

1. 已使用云环境配置的 `KAGGLE_API_TOKEN` 实际完成官方文件列表与下载，未遇规则访问报错。本轮没有替用户接受条款，也没有将浏览器会话转移到 CLI。
2. 接收 Gemini 规划后，在已有审计基础上落地小规模验证，再决定是否需要 AutoDL RTX 6000。真实全量 Stage 1 已完成，见 [STATUS.md](../../casmi26/STATUS.md)；尚未进入 Stage 2。
3. 每轮代码、配置、摘要、指标和可公开结果归档到本目录；大文件/受限文件按 [execution.md](execution.md) 处理。
4. AutoDL 当前为未登录状态；安全登录请求未获完成授权，本轮不重试。没有租用 GPU、创建实例或发生本任务 GPU 用量；型号、SSH、价格、关机接口和平台定时关机均未验证。
