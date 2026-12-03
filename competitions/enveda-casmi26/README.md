# Enveda CASMI26 比赛调研

更新时间：2026-12-03（Asia/Shanghai）。当前状态：**官方比赛页面和数据清单尚未读取，不能视为已完成规则或数据调研。**

## 官方来源

- 比赛入口：https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- 比赛概览：https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview
- 比赛规则：https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules
- 数据页面：https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data

以上为待核验的官方入口；记录这些地址不代表页面内容已成功取得。

## 已确认的环境事实

| 检查 | 结果 |
| --- | --- |
| GitHub 仓库 | `zhen06687-hue/kaggle`，GitHub API 返回 `public`，具备 push 权限 |
| Kaggle 官方页面访问 | HTTPS CONNECT 阶段被当前网络代理拒绝，返回 403，未收到 Kaggle 页面内容 |
| Kaggle CLI | 2.2.5，能够启动 |
| Kaggle API 认证 | 当前机器未检测到已配置的 API Token、旧版 Key 或认证文件；比赛文件列表命令要求认证 |
| 比赛文件 | 未下载；没有文件名、大小、字段或样本数量可报告 |
| GPU | 未租用；未产生本任务 GPU 运行用量 |

代理的 403 与比赛服务自身的权限错误应区分处理；目前不能据此认定比赛不存在或 Kaggle 拒绝了参赛账号。

## 访问恢复步骤

1. 在云环境设置中保存并应用网络配置草稿。草稿新增 `kaggle.com`、`www.kaggle.com`、`api.kaggle.com`；保留原有软件包域名预设。
2. 在环境设置中安全填写已声明的 `KAGGLE_API_TOKEN`。不要在聊天、Git、Notebook 输出或命令日志中放入令牌。
3. 如比赛要求加入和接受规则，由参赛账号在 Kaggle 完成后再下载。当前尚未核实本比赛的具体加入条件。
4. 重试官方页面读取和文件清单，遇到下载跳转域名后再按实际返回补充访问需求。

配置草稿的保存不等于当前机器已经应用设置，也不等于已经取得比赛访问权限。

当前实例的重试命令（依赖已经完成的云环境设置）：

```bash
source /workspace/.cloud-setup/kaggle/env.sh
cd /workspace/kaggle
kaggle competitions files enveda-CASMI26-molecule-id-mass-spectra --format json --page-size 200
```

CLI 默认只返回 20 项，最大页大小为 200。若存在下一页，必须使用返回的分页信息继续获取，不能把第一页当作完整文件清单。不要使用会打印访问令牌的认证子命令。

## 比赛要求核验清单

以下均为**待核验项**，没有预设本比赛的具体答案：

| 项目 | 需要记录的内容 |
| --- | --- |
| 任务定义 | 输入、预测目标、允许的结构表示、是否提供候选结构 |
| 评价指标 | 官方公式、排名/置信度要求、并列分数处理、空值或重复预测规则 |
| 提交格式 | 官方 sample submission 的文件名、列名、行数、ID 对应关系、文件大小限制 |
| 时间 | 报名、组队、最后提交、结果公布日期及官方时区 |
| 参赛与提交 | 账号资格、团队人数、每日提交上限、最终提交选择规则 |
| 外部资源 | 外部数据、预训练模型、网络访问、许可证及公开分享要求 |
| 执行限制 | 是否必须提交 Notebook、运行时长、CPU/GPU/内存与联网限制 |
| 数据使用 | 是否允许重新分发原始文件、标签、衍生特征、模型及比赛结束后的使用 |

## 数据内容核验清单

下列是质谱分子鉴定项目常见的检查方向，**不代表本比赛已经包含这些字段或文件**：

- 完整文件清单：路径、格式、压缩与解压大小、版本和校验和。
- 训练/验证/测试：样本数量、唯一 ID、标签是否可见、数据来源和切分方式。
- 光谱：峰的 m/z 与强度表示、每个分子的光谱数量、缺失与异常峰。
- 元数据：若存在，检查前体离子质量、电荷、加合物、极性、碰撞能量、仪器及采集条件。
- 结构标签：若存在，检查 SMILES/InChI/InChIKey/分子式等表示、立体化学、重复结构和标准化约定。
- 候选库：若存在，检查候选规模、检索条件、真值是否位于候选集合、与外部库的关系。
- 数据泄漏：按分子身份、光谱来源及重复样本检查训练与验证重叠；与官方目标一致后再选择验证切分。
- 提交样例：逐项核对 ID、目标列、排序/候选列表编码及预测结果的覆盖率。

取得文件后，补充真实的文件树、字段表、样本数量及脱敏示例，再决定基线和 GPU 方案。目前没有运行比赛训练、生成比赛提交或取得排行榜成绩。
