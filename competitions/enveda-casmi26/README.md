# Enveda CASMI 2026：比赛要求与调研状态

更新：2026-12-03（Asia/Shanghai）。已读取官方 Data 页实时正文；概览、评测、赛程与规则来自 Kaggle 官方页面的搜索索引，正式报名和提交前应复核页面更新。**尚未下载原始比赛文件，也没有训练或排行榜成绩。** 本文替代此前仅记录访问故障的说明。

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

官方实时页面显示 **3 个文件、合计约 3.04 GB**：`train.parquet`、`test.parquet`、`sample_submission.csv`。训练集约 250 万条谱图、27.5 万个结构；测试描述约 1,500 条谱图、400 个分子，均在 Bruker timsTOF 上采集。详细字段、来源库和待做的本地审计见 [data.md](data.md)。

**公开 `test.parquet` 取自训练样例，Kaggle 重跑时会替换为隐藏测试。** 公开测试上的精确检索只能用于验证管线，不应作为泛化分数。真实验证需按分子分组，并检查跨谱库的同结构重复及评分规范化后重合。

## 外部资源和保存约束

允许使用符合规则的公开免费数据及预训练模型，但“能下载”不等于许可证自动兼容获奖交付。比赛数据标注 CC BY-NC 4.0；规则限制向未接受规则的人分发比赛数据，并限制比赛期间队外私下分享。获奖交付还包括训练/推理代码与可复现说明，获奖代码许可为 MIT。

主办方的具体澄清应与正式规则一起审查：

- [欢迎帖](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359)要求依赖资源的商业使用、再分发权利可兼容交付。
- [MassSpecGym 澄清](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991)：MassSpecGym 及基于其训练并以宽松许可证发布的模型可以使用；重点排除 NIST、METLIN 等限制模型权重分发的商业资源。
- [Enveda-180 澄清](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148)：主办方确认其 Zenodo 发布数据可以使用。
- 规则对输入数据/预训练模型有例外条款；不能简单把全部非商业许可资源归为禁止。每项依赖仍需记录来源、版本、许可证和适用的主办方回复。

GitHub API 在本轮核验时返回本仓库为 **public**，与最初创建时的私有状态不同。本轮只写入可公开的调研与执行约定；不改变仓库访问权限，也不上传凭证、原始比赛数据或未核实可公开的衍生物。

## 当前阻塞与接续

1. 官方页面公开说明已读取；浏览器未登录 Kaggle，数据预览要求登录并接受比赛规则。未认证文件列表 API 返回 401。需要参赛账号完成登录/接受规则，并安全配置下载认证，才能核验实际文件、精确行数、字段类型、版本及校验和。
2. 接收 Gemini 规划后，先结合上述限制落地 CPU 数据审计和小规模验证，再决定是否需要 AutoDL RTX 6000。
3. 每轮代码、配置、摘要、指标和可公开结果归档到本目录；大文件/受限文件按 [execution.md](execution.md) 处理。
4. 本轮没有登录 AutoDL、租用 GPU、创建实例或发生本任务 GPU 用量；远程执行与自动关机尚未验证。
