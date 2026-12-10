# 6C Clean 合规审计

> 状态：独立私有 Notebook v3 已通过公开复验，正式提交 59646952 已受理，等待评分。  
> 本文记录隔离重建的来源、许可、构建、评估和发布证据。  
> 本文不包含凭证、官方原始谱图行、私有分子身份或测试标签。

## 1. 范围与当前结论

工作目录为 casmi26/stage6c_clean_rebuild。原 0.531 Notebook 保持隔离，其历史成绩不作为新方案的成绩证明。初始仓库审计基于提交 50b61b1644eb068e8c954b8902c76c684e510d71；原挂载包含 23 个 Dataset、1 个 Kernel、1 个官方比赛输入。挂载数量或可下载状态不能证明权重、树和特征表可复现。

新方案分别核验来源、许可、生成代码、当前文件哈希与实际运行记录。历史 clean_0531_opt 名称、旧审计布尔值和打包成功记录不单独作为 GREEN 证据。

| 对象 | 已确认的实际证据 | 当前结论与边界 |
|---|---|---|
| 官方原始数据 | 当前完整 SHA 与 acquisition receipt 相符；训练表 2,539,608 行 | 来源与当前字节已核验，不公开原始内容 |
| 官方谱库 v3 | 校准作用域限于 Enveda-180 正离子，实际 READY；有效 2,528,052 条 | 冻结生产引用谱库，完整哈希见质量校准记录 |
| prepare v2 | 全部 2,539,608 行已核验；274,195 个规范身份；24,844 个同分异构体组；固定 250 个 held-out，125 tuning / 125 assessment | 准备完成，不等于模型训练或完整 CV 完成 |
| 自有 Stage5 五折 | 当前权重、报告、源码、索引及 Stage3→Stage4→Stage5 祖先链核验 GREEN | 可在所记录范围复用；旧 Stage3 报告缺少逐次运行源码哈希的限制保留 |
| Stage5 完整 NP250 | tuning/assessment 各 125；assessment cosine MRR@25=0.554720，FP soft=0.392817、FP logit-dot=0.450464 | 融合选中 FP 权重 0，仅保留 cosine；不是排行榜成绩 |
| 自有 NegPhys v2 | 无墙钟截断，两个 seed 各 2000 步完成；实际 475 组、5092 个上游训练身份；assessment 已评估一次 | 是 oracle-formula Class2 子任务证据，不能充当端到端收益 |
| 官方 MSG ICEBERG / GLACIER | 当前 hash gate 已 GREEN，两个合成候选通过 GPU 加载与离线 ABI 检查 | 实际 30 题全链路及排名收益待验证 |
| MassBank 伴随谱库 | 实际 READY，纳入 6,713 条、581 个规范结构，有逐条署名 | 完成构建；排名增益待主链验证 |
| 排序查询分区 | 650 fit、125 tuning、125 assessment，验证训练身份排除 | 两棵排序树已完成拟合，独立调参和评估见下文 |
| 六来源结构重建 | 5,496,086 条去重原始结构全部由 RDKit 处理，产出 4,231,441 个规范候选 | 候选 v4 构建完成，另生成 250,000 个虚拟候选 |
| 30 个公共测试分子 | 124 张谱、7 种加合物，断网推理实测完成 | 10 项格式断言全通过，T4 外推 3.539 小时 |
| Atlas | 匿名访问返回 401，样本读取 0 字节 | 未使用，不尝试受限访问 |
| 独立 Kaggle Notebook v2 | 私有、断网、双 T4；400 个分子与 10 项格式检查全部通过 | 正式提交编号 59639912 隐藏重跑报错，无公开分数 |

官方谱库 v2、prepare v2、Stage5 完整消融、NegPhys v2 训练/assessment、forward 当前 gate 报告现已回收本地并计算文件 SHA。排序分区、独立 MassBank 伴随库和正向模型离线 ABI 测试的实际回执已回收。六来源候选库已完成，由真实 manifest 和两份 Parquet 哈希绑定。发布前须将全部报告与最终输入 manifest 一并归档。

用户最新要求已取消健康训练/重建的人为墙钟截断。既有候选 shortlist、virtual product、产物体积、磁盘余量、内存与平台运行预算仍保留，不能将“取消时间上限”解释为取消这些限制。

## 2. 规则与许可依据

规则入口：[比赛规则](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules)。

主办方在 [#748882](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882) 区分“公开权重”和“提供原始训练代码及允许的数据”。已批准的官方 MassSpecGym GLACIER / ICEBERG checkpoint 可附作者原始训练代码、训练数据引用及本方案完整推理/微调代码使用，无需重新运行预训练。答复不构成对所有参与者共享 checkpoint 的统一批准；修改候选表应提供生成步骤。

[#744338](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338) 明确允许 MassSpecGym GLACIER。[#742193](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193) 说明，开源许可证不能消除上游 NIST 等数据限制。此次只选择作者明确标为 MSG 的 release。

已核验的公开页面快照：

| 本地证据 | SHA256 |
|---|---|
| work/evidence/live_topic_748882.json | 750efe9a34a68831b46c2b57a29998f3f685975e2632989ac9c820fdf06d6a96 |
| work/evidence/live_topic_744338.json | 50b3d5de9a9d154ab7ead819f21877a48aa33f8d2dd123dc008ae6d2195611cd |
| work/evidence/live_topic_742193.json | d8f22e5afe1bb7d021f1c0cb5d0c74257476bbdc94bdf6f0d37ab3c434282178 |

快照不是未来不变的规则。源码 MIT、数据集许可、checkpoint 比赛使用许可分别记录；本文不声称 MSG checkpoint 存在单独的 MIT 权重许可。最终发布保留原始许可与 CC-BY 署名；比赛私有输入不随公开仓库分发。

## 2A. 原版 0.531 的逐挂载处置

Kaggle 当前只读 metadata 声明 23 个 Dataset、1 个 Kernel 和 1 个比赛输入。Notebook 元数据 SHA 为 `07815cb124fd21b60d2bfd9003adedf471efc18a24ac1f3e14e4c60c66b428d0`，23 个 Dataset 的文件清单与元数据查询记录 SHA 为 `5eed5096be2f04c103872f71bbcc31d012ac4efe5c2e055a1c454eb6633c73af`。含学习载荷的旧文件检查限于元数据、目录、源码和接口；不导入权重、派生特征数值或预测。

| 原版挂载 | 可见内容 | 6C 处置 |
|---|---|---|
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | 统一谱表与预计算指纹 | 替换。以原始 MassBank 按记录许可重建，保留原作者署名。 |
| `sanpier/casmi-spectrum-model-v1` | 预训练谱模型和派生配置 | 排除。训练输入及原始权重血缘未完成验证。 |
| `sanpier/catalogue-experiment-saner` | 旧候选融合器和校准数值 | 排除。采用自建候选池和独立 tuning。 |
| `taeyangg4/casmi26-extlib-gnps-full` | 聚合 GNPS 数组和元数据 | 排除。无逐谱可核验的独立采集谱来源。官方训练数据按官方授权用。 |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | 参与者五折 FPNet | 排除。公开流程部分可核验，底层 bit pool 与输入链仍缺证。 |
| `taeyangg4/casmi26-fr3to25-clean` | FR 模型及配置 | 排除。旧发布训练链未通过本轮准入。 |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | 天然产物派生知识表 | 替换。从原始获准结构与 RDKit 重新生成。 |
| `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | 天然产物基准派生表 | 排除。用从官方训练锁定的 NP250 划分。 |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | PubChem 流行度派生字段 | 排除。主办方许可以可追溯原始字段为前提，本次未接入。 |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | 旧归因与复现包 | 排除。在来源逐项可核验前不引入派生数值。 |
| `jnliang/casmi26-scorer-v10-fwdfrag` | V10 共享权重与套件 | 排除。可见套件未闭合原始训练/划分链。 |
| `jnliang/casmi26-scorer-v11-isomercross` | V11 共享权重与套件 | 排除。可见套件未闭合原始训练/划分链。 |
| `bgunshui/casmi26-scorer-v2-model` | 旧 scorer 模型和输出 | 排除。训练输入及原始脚本未通过本轮准入。 |
| `jnliang/casmi26-scorer-v7-crossphys` | V7 crossphys 共享权重与套件 | 排除。可见套件未闭合原始训练/划分链。 |
| `jnliang/casmi26-scorer-v7-xinst` | V7 xinst 共享权重与套件 | 排除。可见套件未闭合原始训练/划分链。 |
| `ishankarnick/casmi-scorer-x1full` | 旧 x1full refit 权重 | 排除。实际训练输入链未能闭合。 |
| `ishankarnick/casmi26-vt0` | VT0 虚拟分子数组 | 替换。以独立 SMARTS 与已批准种子生成。 |
| `ishankarnick/casmi26-vtlp` | 虚拟路线概率数组 | 替换。以公开规则顺序和独立同分结构对重估。 |
| `ishankarnick/casmi26-vtpid` | 虚拟路线父代索引 | 替换。随自有虚拟库重新生成。 |
| `ahmedberatozer/casmi26-glacier` | GLACIER 转打包权重 | 替换。使用作者原始 MSG release 及本项目受控适配器。 |
| `ahmedberatozer/casmi26-iceberg` | ICEBERG 转打包权重 | 替换。使用作者原始 MSG release 及本项目受控适配器。 |
| `jnliang/casmi26-scorer-v9-fwdfrag` | V9 共享权重与套件 | 排除。可见套件未闭合原始训练/划分链。 |
| `metric/rdkit-2026-3-3-wheel` | 裁判固定 RDKit wheel | 保留。官方 metric 版本 2026.03.3，按 ABI 离线加载。 |
| `popwenman/casmi26-scorer-train-v80` | 旧 scorer 训练 Kernel | 排除旧 Kernel 挂载。以本项目原始训练与审计路线替代。 |
| `enveda-CASMI26-molecule-id-mass-spectra` | 官方 train、test 和格式样例 | 保留。使用比赛授权和当前文件 SHA。 |

实际新运行包在 30 题离线验收后按文件白名单封包。旧挂载名、旧目录 glob 与可执行代码引用扫描、Kaggle 实际版本挂载均需取得完成回执。

## 3. 官方数据与六来源结构

### 3.1 官方原始文件

本地当前字节报告 work/evidence/official_integrity.json SHA256：
e6100fe8b6852b5992b98a5642cad62c6d7085fd5461463066e836be52ff1686

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| raw/train.parquet | 3,033,286,496 | 9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98 |
| raw/test.parquet | 4,848,729 | 2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0 |
| raw/sample_submission.csv | 43,619 | 34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04 |

这证明当前字节与保存的下载回执一致，未把来源未提供的 checksum 伪称为提供方签名。官方谱库采用生成代码与新报告，不直接继承未知旧谱库缓存。

本地 library_v2_manifest.json SHA 为 c76443cd7d465f6e2f96c7446d418fcb2f1dd7e7dbb8e679ec1ee951bbc68ab8；prepared_v2_metadata.json SHA 为 665e012118f216c59f1ed3810a2c5f9f5fd9b642de0d206e3230e3aa3a30ef25。

### 3.2 六来源 receipt 与许可

本次六来源 receipt SHA256：
aaae2e1444a3818ca016ebc463105a4c422388129b764a689eed2488c2da647b

另外，本地已独立读取的 work/evidence/candidate_source_current_hashes_v2.json SHA256：
08a30f741566bccc71da2ad2406b7c8586e492b88876f3584543141918302580

后者有 16 项当前字节检查全部匹配，包括原始来源、许可附件及旧结构索引。该检查只计算字节哈希，未解析未知来源的数值特征或模型输出。部分历史下载在显式 preserved-downloads 路径保存，其解析后绝对路径及 SHA 已核验。

| 原始来源 / 文件 | 来源与许可 | SHA256 |
|---|---|---|
| 官方 raw/train.parquet | [比赛数据](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)，遵守比赛访问与使用条件 | 9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98 |
| COCONUT coconut_csv_lite-12-2026.zip | [原站下载页](https://coconut.naturalproducts.net/download)，CC0-1.0 | 03993edd42121685769cec3ef36008b1bf869dcf42393ab74f2a8b91f9059be7 |
| LOTUS lotus_v7.tsv.gz | [Zenodo 7534062](https://zenodo.org/records/7534062)，CC-BY-4.0；原文件名 validated_referenced_structure_organism_pairs.tsv.gz | 7d8f29ceb06900b8b469ca6eaa624b2fee179e62a8ac6c49ceb2ca19be0d254b |
| NPAtlas np_atlas_2024_03.tsv | [Zenodo 8144459](https://zenodo.org/records/8144459)，CC-BY-4.0；原记录列有该文件 | c3075b3c4f1ea9e6774540a37798809dbcdc55e6487ad787e0bc4b7311de4b3e |
| ChEBI chebi_lite.sdf.gz | [EBI 原始目录](https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/)，随附 LICENSE 为 CC-BY-4.0 | 990f4c29d1e6b1f34beec7294da79fc72e4e785539012481e40bc2acf0a395f2 |
| MSG 4M MassSpecGym_retrieval_molecules_4M.tsv | [固定版本数据卡](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/018a9542378725cf5620423f930608730c36dd8c/README.md)，该版本数据卡标注 MIT | 1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f |

许可附件 SHA：

- COCONUT 页面：c145d0d35ebd05196418952a7e3721de733fdbc8ff8493e35a0eddd65d4eabac
- LOTUS 元数据：8c2ad0516ae104b23caf6ab433ec57fb31a1c88f0b8cc8628c02829f1a88b0b7
- NPAtlas 元数据：d1188696734a377c432b6c0674cdfab2f422f295f4417c509c30a2fb171dbc12
- ChEBI LICENSE：fe7b4ce83b8381cc5b216bbb4af73c570688d1b819c73bbaed8ca401f4677cd6
- MSG 数据卡：29a86fa2300e1d6dc1676a02475ff4bb7d20682e0e3a7b0811447b83ea234c1b

准入支持从上述原始结构重新标准化、去重、计算质量/指纹/来源标记，不自动准入未知排名特征、embedding、旧 pool 指纹或他人预测。六来源候选库 v4 完成。处理了 5,496,086 个去重输入，导出 4,231,441 个规范候选，其中 447,897 个由准入天然产物来源支持。产物名称 clean_pubchem_tier 沿用接口命名。本次未依赖单独的 PubChem 全库。

候选 manifest SHA256 60f7764473318617670b547b4e08cea2d8b75205d4a7103ff680e34ea0e12140。源构建器 SHA256 c070f2fa80342461753942bc75090e8db30ff795c43e5dbe3184ec1af94ec4e2。续建核对了失败前已提交的 377,600 条输入和 321,489 个规范结构，复制并校验 SQLite 后从同一排序续跑。前序数据库保留。两个最终文件及 SHA256 如下。

| 文件 | 字节 | SHA256 |
|---|---:|---|
| clean_np_knowledge_table.parquet | 86,504,477 | 3e3d6f7669916be21d2fe1a4eaad0e29e84fd7c06f49ba8b94ca39341ccf495f |
| clean_pubchem_tier.parquet | 123,683,699 | 4501c8a92bae4e85b16b29db24b3836472ffc2e857c9689c136078a6b401bd85 |

### 3.3 虚拟天然产物库 v3

固定 11,957 个合规种子、44 个规则和 250,000 产物上限。两版原始构建均遇到种子重复规范化后指标身份变化。身份修复版在反应前复核规范 ID，明确排除 20 个改变身份的输入。排除种子不生成产物且不进入路线先验。虚拟产物库与路线先验由本项目生成，训练先验排除预留结构。

v3 处理了完整种子列表，实际导出 250,000 个虚拟产物，44 个规则路线先验、27,830 个拟合种子规则组合、1,338 个匹配的非预留天然产物对。产物身份即使来自其他允许的父代，也不会把预留结构算为拟合成功。实际记录 55 个预留拟合目标被忽略。构建耗时 5,280.953 秒。

16 个 CPU 进程与 8 倍有序预取保留相同的种子和产物顺序。此前两个调度版本对同一 1,000 种子得到 30,394 个产物，分别用时 1,246.57 与 457.96 秒。v3 保留更快调度并加了身份门。

虚拟库 manifest SHA256 ca2f623c5fb8acd465fff19199d4df13f9731964e7e4e66151f876ecb53f1e5f。生成源码 SHA256 27fe06e626e8c76fb4542cd208c12a35e885a7a6f84a94d7593b9c9471a61c42。实际融合权重 W_TF 由固定 tuning 集冻结，留待主链报告。

## 4. 自有 Stage5 模型与验证边界

当前五折报告 work/evidence/stage5_reuse_current_v2.json SHA256：
b6736679f8ea897b109ae73de575985d539ddb69182491045a885b670470a38c

核验器 src/verify_stage5_reuse.py SHA256：
ad89ebdb406062fdcf24e6251207f1cdd32b9ba746a102335ccb0a7b0c994368

核验覆盖当前 checkpoint、训练报告、fold audit、官方训练数据、处理元数据、训练/查询索引、观测缓存与源码，并追踪到自有 Stage4、Stage3。全部 Stage4 初始化 SHA 匹配 Stage3 provenance 的自有 retriever，继续核验实际报告和无外来初始化构造路径。核验器不使用 torch.load、pickle 或数值权重内容推断来源。

| fold | 当前自有 Stage5 checkpoint SHA256 |
|---:|---|
| 0 | d79087c5e4902e7075bf88732bb831e13c0e787d5d3fad42ffb1151b62ee0634 |
| 1 | a9969ae8e040f37b699fe11e683838d04874229aa8279da3aaeff8cbec6acaa3 |
| 2 | 1355bde209eb7154fc68fc6f6f99ec5755ade2f80491eb2f1448c2bef76531ce |
| 3 | f632bb40cf910a9fa37698f583bdd125a9fd20719e560317aafe18ea66ffe4f2 |
| 4 | 645de0c4cb4e738a06a6cc274f9203c5727565312224974ccc66b6027fe498c9 |

路径模式 stage5/models/fold_<k>/retriever/retriever_weights.pt；同目录保存 training_report.json 与 fold_training_audit.json。冻结源码根为 stage5/source/repo-r8/casmi26。

核心源码 SHA：

- src/models/jestr_mist_retriever.py：a0514bb21e10613c7f4852c50af70bdf80dedc96fde2dedcc08380316f06b960
- src/pipeline/stage5_training.py：a55ddfb649283acda0503007f7318e436a007fb07d210ac83885cf34aa41fcbf
- processed/clean_train_meta.parquet：d8f6fc105a7159f4bd956e9852d2ad4d6d8cd495dfa13543e5d785d37fd46c40

GREEN 的限制：旧 Stage3 报告没有逐次运行源码哈希。当前可证明实际自有祖先链及本次逐文件核验的复现源码/数据绑定，不能声称已恢复历史运行源码的每个字节。该限制保留在 reuse 报告。

src/ablate_stage5.py SHA：
fb4ad2585b0edbc101b22a6e3bac7d2e6ec7e7093830f53090f4b5d71343aa5e

原版本 12 项真实 PyTorch / RDKit 测试与远端 12-query tuning smoke（17.11 秒）已通过。随后完整 NP250 消融已完成；下节记录实际结果。

- CV 每个查询仅用其身份所在 held-out fold 模型，不跨折集成。加载前重算 checkpoint SHA；使用 weights_only=True，核对 payload 与已审训练报告。
- 原生 4263 位指纹现场计算：Morgan 4096 位、半径 2、无手性，加 MACCS 167 位；不接入外部候选指纹表，不增加 padding 位。
- 比较 cosine、fingerprint soft Tanimoto，以及单列的 logit-dot 诊断。融合权重仅在 tuning 125 选择，assessment 125 在冻结权重后一次汇总。
- 使用实际原始 CV 查询行和已核验训练观测缓存，保留训练清洗与全部 8 维 metadata；最多 3 个确定性 views，记录与 prepare reservoir 的重合。
- 所有通道共享固定官方结构候选集和至少 10 ppm 的观测 adduct 质量窗口；不强行注入真值，不用真值公式过滤候选。
- 这是 Class2 型已知结构检索及逐查询身份排除的普通 crossfit。其他折模型可能见过其他 assessment 身份，不能称为严格 nested 验证，不能据此声称 Class3 或排行榜收益。
- 生产保留 cosine，逐折计算并平均对齐后的标量候选分数，不能平均未对齐 latent 向量；CV 的单一排除折规则不变。指纹通道不因源码可运行而进入生产。

### 4.1 Stage5 实际消融结果与选择

完整报告 work/evidence/stage5_ablation_full.json SHA：
fed3a07ad7e2f976c04c5c11ed094bc5ae145c00f74ddc06bb496e1a5cce7a0b

报告状态 NP250_CHANNEL_ABLATION_COMPLETED，partial=false，完整耗时 87.455 秒。候选覆盖率 tuning / assessment 均为 1.0；assessment 未参与融合权重选择。

| 方法 | tuning 125 MRR@25 | assessment 125 MRR@25 |
|---|---:|---:|
| cosine | 0.536284 | 0.554720 |
| FP soft Tanimoto | 0.309687 | 0.392817 |
| FP logit-dot | 0.415742 | 0.450464 |
| tuning 选定融合 | 0.536284 | 0.554720 |
| 同候选随机排序期望 | 0.266318 | 0.293862 |

FP soft 在 assessment 相对 cosine 的逐查询 RR 差均值为 -0.161904，15 胜 / 65 负 / 45 平；logit-dot 为 -0.104257，23 胜 / 55 负 / 47 平。tuning 选中 FP 权重 0，assessment 融合无改善。因此保留 cosine，不启用 FP 排序或声称指纹头带来增益。这仍不是完整新主链相对旧 0.531 的对照实验，也不是 Kaggle 得分。

生产缓存优化另有当前源码 SHA：
534aca7a8f9519cab427117b7f1883fe887d5fad37fe6c13a387dca324933732

其可选 cache_models=True 最多缓存 5 个已核验折，键绑定 fold / checkpoint SHA / device，磁盘 stat 改变会强制重新核验完整 SHA。13 项测试通过，真实网络缓存与无缓存结果逐元素一致。历史 NP250 实验仍绑定上文 fb4ad... 原源码，不将新缓存源码冒充历史运行源码。

### 4.2 自有 NegPhys v2 已完成的训练与局限

本地证据：

| 报告 | SHA256 |
|---|---|
| work/evidence/negphys_v2_training_report.json | 5c562b7c512fa1ac3149267023ab513e6766c65829bfac0a19789edaa9f8099a |
| work/evidence/negphys_v2_assessment.json | be8062df290a3fbff36aa7bac9fc3bf9ae40a73f7c81f70d13c897c804f40250 |

训练 status=complete、timeout=false、max_seconds=null、hard_deadline_seconds=null；两个 seed（20261210、20261211）各 2000 步完成，耗时 265.926 秒。实际训练能力筛选后为 475 个同分异构体组、5092 个上游训练身份；各 seed 实际采样的 query 身份分别为 1335 / 1332，不能将 5092 写成每个 seed 全部访问过的查询数。既有 max_train_groups=512、train_candidates=16、max_eval_candidates=64 等规模配置保留。

负极性 loss 权重为 2，来源核实的 NP 训练身份权重为 2；267 个 NP 身份参与相应加权，不制造 NP 标签。只支持模型明确实现的 H+ / H− 路由，不把 Na、Cl、formate、多电荷或未知 adduct 代理成 H+ / H−。

选择仅依据 tuning；实际选中 seed 20261211 checkpoint，SHA：
e00f6047780823124926d56234d674252d5e0ecd05506a9ff2010152eb62b12f

训练驱动 SHA：b2f13143b1fc709e154eea0bd46da50e0e0c2a2fbc6385a3aa0d372c65938466  
模型源码 SHA：aabc232990a3befd1971b3b4eb360d55d980ae214368f02b4fc16f2f663a4822  
实际训练身份 manifest SHA：a9da4bbd7e79290ad5b0d4f6e96cafeec2cdb97c634a11c32714844eb034c75b  
观测 cache manifest SHA：444d58a2e4b6c186c6ef1d0c8cb2d304b326b98f6c38589b39d7c43a55bf7c46

assessment 仅评估一次：125 个分子，MRR@25=0.479074，同候选随机排序期望=0.438808，top1=0.320，候选覆盖率=0.904，10 个查询没有支持的谱。负极性子集 60 个查询 MRR=0.407941；正极性子集 119 个查询 MRR=0.437152。极性子集可重叠，不能相加作为总分子数。

这仅是 oracle-formula、同分异构候选的 Class2 排序实验。候选构建与 Stage5 质量窗口实验不同，不能直接比较 0.479074 与 0.554720 推断谁改善完整检索；不能将 oracle 公式用于真实无标签生产查询。完整主链的 NegPhys 通道收益仍待实际 CV。报告本身 score_gain_claimed=false。

记录的进程峰值 RSS 为 3,392,339,968 字节，CUDA 峰值分配为 144,221,696 字节；这对应本次训练配置，不是后续完整推理峰值的保证。

## 5. 官方 MSG ICEBERG 2.1 / GLACIER

作者固定提交：[coleygroup/ms-pred @ e2fc3a9](https://github.com/coleygroup/ms-pred/tree/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6)。

[固定 README](https://github.com/coleygroup/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/README.md) 明确链接 MSG ICEBERG 和 GLACIER，并与需要 NIST 许可的 release 区分。ICEBERG 选作者 msg_all 工作流，作者描述包括 MSG 已知 CE 子集训练、自身 CE 补全和完整 MSG 训练。本方案复用原作者 release，不将其输出蒸馏为新模型。

| 文本 / 源码指纹 | 核验值 |
|---|---|
| 作者提交 | e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6 |
| README Git blob SHA1 | 52b938accb400045c2f9c31da5553177d2672f80 |
| README SHA256 | 7c971d39e935f46125db2a6859d2f6130996794abeaab4375740bb44ce88529e |
| MIT LICENSE Git blob SHA1 | 9adbe3238e983aca158203d0079c6041d1ad2479 |
| MIT LICENSE SHA256 | 611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c |
| 118 个 .py/.pyx 源文件聚合 SHA256 | 9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7 |

118 个作者文件的 Git blob SHA1 独立取自固定提交树，再核对当前磁盘字节及完整文件集合。真实训练入口包括 src/ms_pred/iceberg/train_gen.py、train_inten.py、src/ms_pred/glacier/train_joint.py、train_contr_joint.py；MSG 训练配置、数据准备和运行流程均在固定作者仓库公开。

| release / 权重角色 | SHA256 |
|---|---|
| [ICEBERG MSG_all 作者 ZIP](https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&dl=1) | aef7d540072f77e8a2ff698874e25868581ec2322dd5dceaac4d7acec3295ea1 |
| ICEBERG gen/best.ckpt | 2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109 |
| ICEBERG inten_contr/best.ckpt | b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b |
| [GLACIER MSG 作者 ZIP](https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&dl=1) | 85de2ebcaa1d7b65d08b2c0d7945874275ed6129c24bfe70876bc42305eebc77 |
| GLACIER best.ckpt | 59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a |

上述为公开作者 release 链接。README 的 dl、st 跟踪参数差异不改变已核验的公开 release 路径。

最新实际 GREEN 报告：
/root/autodl-tmp/casmi26/stage6c_clean_rebuild/reports/forward_assets_current.json

SHA256：
cc28a14c890a6144dab07822fc8c06176de6b71641be29ed144982bed9023e33

核验器只读源码、JSON、ZIP 目录与字节哈希；同时验证完整 ZIP、ZIP 内 checkpoint 成员及当前独立 checkpoint，之后才允许加载。作者源码根为 stage5/forward/r1/vendor/ms-pred，自有推理移植根为 stage5/forward/r1/project。

| 自有推理代码 | SHA256 |
|---|---|
| r1 forward_sim_wrapper.py | c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037 |
| stage5_iceberg_tensor.py | 7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353 |
| stage5_glacier_tensor.py | f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716 |
| R8 spectral_library.py | 38831e6f63ff827e1a1042c733bb4555e801a6404a597c38fdc6ecc94a384760 |
| verify_forward_assets.py | ddf6fb2f6cb9dff855c891b16f2ea7fa988811c3af6b4d09beb5baa37108baa7 |
| forward_clean.py | 0340f0d8d502107ebe9bccd7c478bbd63de39e092dc1fd80125b5db5df282689 |

16 项针对性测试通过，包含真实固定源码 entropy / cosine 计算体。私有命名空间仅重定位模块导入；相似度函数省略 njit 装饰器，保留计算体。测试与资产 GREEN 不等于已取得新 adapter 的模型 parity、Kaggle T4 耗时或全量成功证据。

H1N1 严格只接受显式正离子且 adduct 完全为 [M+H]+；即使原 ICEBERG 支持 [M+Na]+ 也不调用。每分子选一个实际支持 view，候选按上游排序最多 40，其他候选 availability=0。CE 必须为实测标量 eV，不对不同 stepped CE 取均值。未知仪器或 CE 缺失不填补。明确标为 timsTOF 的观测映射到 QTOF 家族，并记录原文本及映射；家族依据见 [Bruker 原站](https://www.bruker.com/en/products-and-solutions/mass-spectrometry/timstof.html)。

旧 forward-simulation-shared 缓存不打开，磁盘和内存预测缓存均关闭。报告绑定资产 gate SHA、adapter SHA、观测数组 SHA、候选顺序 SHA 和跳过原因。真实支持条件下的后端错误直接报错；r1 尚不含后续 R8 的空 author-root 预先排除补丁，不能将此类异常静默变成零分成功。

## 6. 校准须按来源处理

[#748882 主办方 comment 3538202](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882#3538202) 说明：电子质量修正已用于 hidden test，未用于 train.parquet 中 Enveda-180 或其公开 Zenodo release；正模式相应修正为减去 0.000548 Da。

该答复只写 m/z values，没有逐字段明确 precursor_mz 与 MS2 峰数组范围。因此：

- hidden test 不机械重复修正。
- 不把 Enveda-180 的说明推广到 GNPS、MassBank 等所有训练来源，不对结构库精确中性质量施加谱图仪器偏移。
- 自有 Stage5 当前消融保留已核验训练缓存原配方，明确 electron_mass_correction_applied=false。
- 未取得支持全局 -1.5 ppm 或固定 ±3 ppm 硬窗口的官方证据，不把它们当作默认事实。当前消融窗口至少 10 ppm，默认 15 ppm。
- 若新校准进入生产，须记录来源、离子模式、字段、公式、符号、单位和是否已修正，参数仅在 tuning 确定，之后补完整 assessment 与运行记录。

仅 Enveda-180 正模式的官方参考库 v3 已生成，并通过原谱逐行对照。2,539,608 个官方原始行中，887,895 个目标行分别对 precursor 与 MS2 m/z 应用 −0.000548 Da。48,171,325 个峰均用相同原始峰位置核验，其他来源及模式数组逐字节一致。引用依据见第 6 节。

- v3 产物 manifest SHA256 63f5a2a1217b690bfac8ce8bbcfb62737496c27ddc198c61611857c5161da58f
- 全行物理偏移审计 SHA256 fc1df4774994d0b556a9691ad28379971384b056678f4bc60ebbe317e0750a66
- 带中性单组分 RDKit 理论质量诊断 SHA256 cbeadaab45707375067566a47e0712c21de59e5f69e0e4ba2c69f9a6f29086ec

对照训练数据的理论质量，Enveda-180 timsTOF 正谱 precursor 残差中位数从 1.88 ppm 降到 0.38 ppm。负谱原始中位数为 0.62 ppm。排队的排序配置以 −1.5 ppm 为 timsTOF 质量成本中心，在 ±3 ppm 内不惩罚。对 [M+H]+/[M−H]− 中性质量一致性低于 25 ppm 的组使用 3 ppm 零惩罚带，保留 20 ppm 检索池与真实观测 m/z。完整评估将报告该配置的整体效果。

## 7. 未准入或不继承的通道

| 对象 | 本次处理 | 原因 / 缺口 |
|---|---|---|
| 原 0.531 内嵌学习树、旧 ranker、未知数值表 | 不继承，新方案另行训练树 | 内嵌编码不能证明训练链；未解码其学习树权重用于重建 |
| 原挂载未知模型、特征与排序缓存 | 当前不准入；待新输入 manifest 证明移除或逐项准入 | 不宣称新发布已经清理完成 |
| jnliang V 系列 kit / checkpoint | 仅文本审阅，不使用 checkpoint 数值 | 所见 kit 多为架构/推理代码或 toy smoke，真实训练、划分及父模型链未闭合；CC0 标签不能补齐来源 |
| 参与者 fold-safe FPNet / bit pool / cache | 未启用 | 有训练循环但外部代码、输入及 bit/cache 构建链未闭合，不能凭“五折”名称认定 GREEN |
| 旧指纹、embedding、NP-likeness、先验表 | 不直接接入数值 | 位宽和旧 manifest 不能证明生成来源，需合法原始输入与生成代码重建 |
| Atlas public MGF | 未使用 | 匿名 H+ / H− 均 401；sample_bytes=0，无受限访问绕过 |
| NIST / METLIN 等受限谱库及不允许的派生权重 | 不准入 | 比赛及上游数据限制 |
| AutoDL 全量 test400 扫描 / 标签驱动选择 | 不运行 | 用户限定 AutoDL 仅 30 个测试分子检查 |

Atlas 探测报告 work/evidence/atlas_probe.json SHA：
bbb5db5385848090d1848080eb92e88fc0da3f01a404dfbdc62d172e84c09445

原 analog 源码默认 library 仅排除指定 Enveda 来源，缺少本次 NP250 held-out 身份全局排除。把全部官方训练谱直接作为 NP250 参考可产生真值谱泄漏。新谱库和检索策略必须记录所有 held-out 身份排除，不能直接继承原行为来宣称无泄漏验证。

## 7A. 新增独立 MassBank 伴随谱库

仅使用实际持有的原始 MassBank/MassBank-data release 2026.11 tarball，不读取旧 massbank_spectra.parquet、旧索引或他人派生数值表。

- 原始 commit：72980b3af504cfd1e89ac54d7698d3da45d85a58
- 原始归档：MassBank-2026.11-72980b3.tar.gz，62,004,882 字节
- 原始归档 SHA：ba5937bc83018a229e486657bdfd9cb21a6b2ab8c50542fd9b18d540613f2a1d
- 已回收 receipt：work/evidence/massbank_releases_receipt.json；SHA 3eb2cce1dffe90c58c0bdccac4e7b545915394d8f08e3c89f26bf1550f7ab9c3
- [固定源仓库](https://github.com/MassBank/MassBank-data/tree/72980b3af504cfd1e89ac54d7698d3da45d85a58)、[官方记录格式](https://github.com/MassBank/MassBank-documentation/blob/dev/MassBankRecordFormat.md)

新 src/build_massbank_library.py SHA：
ee8c741bf8d9639439c6cc0c2a2d040cf8bc00d91f27aff388df2b701449d821

15 项测试通过，包含真实 RDKit / PyArrow 对 synthetic 原始 tar 的端到端构建、只读加载、检索与署名测试；这些 synthetic 数量不是实际原始归档的接受数量。AutoDL 使用实际原始压缩包重建，6,713 条谱图、581 个规范结构，产物 11,919,725 字节，约 21.93 秒。检索增益待主链验证。

新 builder 核对原始 archive 与 receipt，然后只按单条 record 的显式 CC-BY-4.0 / CC0 准入；裸 CC BY、3.0、NC、SA、缺失或冲突许可不沿用聚合许可证。数值峰解析发生在逐条许可与 provenance 检查之后。要求 primary 实验元数据、LC-ESI、MS2、匹配 polarity 的已支持 adduct、已知单位 CE 和有效 peaks，并排除明确 NIST / METLIN / 模拟谱 provenance。该检查有明确边界，不声称能凭关键词证明整个来源绝对没有限制。

CE 保存原文和明确单位；不把 NCE、V、ramp 转成虚构标量 eV。检索不使用 CE。规范身份、adduct 中性质量、top64 sqrt-intensity L2 峰和评分复用同一 library_core；不施加 Enveda 专用修正。

每条实际选中 reference 新生成 attribution.jsonl，保留作者、accession、原始许可、版权/文献、固定源路径、record SHA 和修改说明。伴随产物还包括 reference_metadata.parquet、只读 NPY 索引、许可声明及完整文件/源码 SHA manifest。已有 7013 条 accepted-pool credit 仅是历史署名 superset，不是本次可用或已索引谱数。

MassBankSpectralLibrary 和可选 CombinedSpectralLibraries 使用与官方库一致的 search 接口。CV 在官方及外部所有来源统一排除 held-out 规范身份，且排除发生在读取参考谱 peaks 前；合并按身份取最大分数，reference ID 带 official: / massbank: 命名空间。原官方库仍只接受官方输入；不通过改写其准入规则混入外部来源。

伴随库默认 2 GiB 产物预算与至少 40 GiB 余量保留；候选 shortlist 与 virtual 产品上限保留，无健康构建墙钟截断。实际产物 manifest SHA 为 `f10de796d8f3ea8231f11614ff1475d1da6b6708f9e2e13fd651626ec7d22c49`。拒绝计数及逐条署名另存私有证据。

### 外接 GNPS 取舍

GNPS2 原站提供 GNPS-LIBRARY 与 NIH Round 2 负离子集合。官方 Standard 分类也包含 NIST14 matches，类别字段无法证明原谱实验来源或许可。对 NIH negative 样本，GNPS 任务 48d5ba679f764b79bcb17a9390a47940 证实是原始批量注释任务且能映射到 mzXML 文件。公开 annotation 链接未提供可核对的表格，逐谱原始文件、scan、结构、许可链未闭合。本轮省略额外 GNPS 数据，仅以主办方授权使用官方训练包内已有 GNPS。 [GNPS2 源列表](https://library.gnps2.org/libraries) [GNPS 原站许可说明](https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/)

可选的 Zenodo Enveda-180 记录在本次 AutoDL 探测中返回 HTTP 403，未重复下载。官方训练包中的 Enveda-180 已按相应规则使用。 [Enveda-180 公开记录](https://doi.org/10.5281/zenodo.21346580)

## 7B. 重新拟合的排序树

排序树用 650 个查询的 82,602 行重新计算的特征训练。三折以规范查询身份分组，seed 为 614。两棵树均使用 128 轮 LambdaRank，叶节点最少 10 个样本，从头拟合。训练查询与上游 NegPhys 训练身份排除。独立调参和评估分别使用另外 125 个查询。OOF 指标含候选未命中的查询。

| 模型 | OOF MRR@25 | OOF Top-1 | 候选覆盖率 |
|---|---:|---:|---:|
| 主排序树 | 0.621730 | 0.592308 | 0.709231 |
| 类似物排序树 | 0.533973 | 0.472308 | 0.709231 |

拟合特征 manifest SHA-256 为 `007d3acac70c9ebeaf9e9777f556de9a5cd329dc11c9ed23c00f4936f695130c`。拟合回执 SHA-256 为 `517abb1ef30dee4041efbe70763854498f8829787f6d108b12caadeb2d5e0805`。主树和类似物树的文件 SHA-256 分别为 `619d9d2538aaff101acd55a0301da3138123d3fe9755eee68b5a4bf4f0483ec2` 和 `daaced25646c0201fcafb65eb40432bb814ec10ba6923b08947c7d2f7246e325`。

初次拟合在导入 scikit-learn 时退出，没有写出排序树文件。对官方 PyPI 提供的 scikit-learn 1.8.0、joblib 1.5.2 与 threadpoolctl 3.6.0 wheel 逐个核验 SHA-256，经小型分组拟合验证后，使用同一特征与原验证计划续跑。两棵树的整个三折和最终拟合实耗 10.62 秒，沿用 LightGBM 4.6.0。

## 7C. 独立调参与留出评估

125 题调参运行完成了 30 个预先声明的融合配置。零虚拟路线权重方案的最佳调参 MRR@25 为 0.172691。选中的 `W_TF=0.05` 调参 MRR@25 为 0.174037。调参回执 SHA-256 为 `cf4918276cc36e6ef842b44daabb6b37db24419ea4dfa9c3277d3be9f046a5d4`。

冻结后独立评估了另外 125 题。谱库与质量基线 MRR@25 为 0.021371，最终模型为 0.206201，Top-1 为 11.2000%。初始候选覆盖率为 79.2000%，重排后的覆盖率为 72.8000%。触发 Rank-1 交换 0 题。评估回执 SHA-256 为 `01ed6e13a3f80d023971a6c16f9d08aab3ffd1661c4512ec56c4bea6492a1e97`。

| 留出子集 | 查询数 | 谱库与质量基线 MRR@25 | 最终 MRR@25 | 最终候选覆盖率 |
|---|---:|---:|---:|---:|
| 仅负离子 | 9 | 0.175926 | 0.222222 | 88.8889% |
| 仅正离子 | 45 | 0.013990 | 0.292965 | 77.7778% |
| 混合极性 | 71 | 0.006457 | 0.149179 | 67.6056% |

验证集按查询身份排除，使用对应的单个 Stage5 排除折。生产推理使用五折融合。留出评估中一张 `[M-H2O-H]-` 谱因适配器能力域被跳过，该查询保留其余合格的谱图。公开测试的 30 题断网样本覆盖公开真实谱图中实际出现的全部 7 种加合物。两组评估的加合物覆盖分别记录。

## 7D. 30 题断网和资源验收

两次运行使用同一批 30 个公开真实分子及同一冻结配置。样本共 124 张谱，涵盖可见公开测试的全部 7 种加合物。IPv4 与 IPv6 套接字在进程及其子进程中均返回 EPERM。10 项格式断言全部通过。

| 指标 | 实测值 |
|---|---:|
| 全命令墙钟，含 CUDA 计时 | 223.57 秒 |
| CUDA 内核、传输及 CUDA API 区间并集 | 8.53 秒 |
| 显存峰值 | 2.52 GiB |
| 进程峰值 RSS | 3.81 GiB |
| T4 处理 400 题的保守外推 | 3.539 小时 |

首次把神经与正向阶段的所有墙钟折算为 GPU 用时，得到 6.372 小时。复测从 CUPTI 记录排重后的实际 CUDA 活动，余下墙钟按 CPU 部分折算。外推按单张 T4、CPU 3 倍、CUDA 活动与启动 10 倍，另加 25% 余量和 15 分钟安装解包时间。计时器本身的 CPU 开销也计入墙钟。两轮生成的基线和最终提交文件都逐字节匹配，最终提交 SHA-256 为 `3b3c973a5352935e4d12b2b4f61d79c137a40c554b202671f74703f6e75cfd52`。验收回执 SHA-256 为 `102b87f75c19daa66da2822b2cf2a8587d83a64af04fca55098d53013be9b3f7`。CUDA 记录回执 SHA-256 为 `4f990e5147f18b8920f177d3fadb100e03baad2f61c8fb15fc18a0fced0dc33a`。

公开样本未出现的官方负离子脱水形式 `[M-H2O-H]-` 在发布解析器中按 `-H2O-H+` 质量增量处理，附带别名 `[M-H-H2O]-`。已用一张官方实际留出谱核验中性质量，也用合成测试核验反向极性拒绝和旧谱库兼容。给该离子分配独立的加合物族，原冻结谱库在该族中没有参考谱。既有谱库的 ID 与生成文件保持原字节。MassBank 兼容限于原始清单 SHA-256 及已验收的运行源码版本。复验前后的可见提交文件逐字节一致。留出分数沿用在追加该离子前完成的独立评估。 [原谱库构建源码](source_snapshots/massbank_v1/library_core.py) [原 MassBank 构建源码](source_snapshots/massbank_v1/build_massbank_library.py)

## 7E. 私有运行包及 Kaggle 解包校验

主运行包包含 213 个封存路径，代码与配置文本检查数为 138，实际旧挂载引用和路径 glob 命中均为 0。原作者源码的两个空包初始化文件仍保留已验证的原始字节。四条已固定源码哈希的 Python 版本和内部模块命名赋值单独记录。主私有数据集 v1 为 READY。活动归档共 2,846,412,800 字节，原始归档 SHA-256 为 `bc9799b968e7d16db384401b0b3b1c36d04aa018a035c07ad0ac0830186b0719`，运行清单 SHA-256 为 `9318e34b80f5a3211747b843511ba2a631e3ec52d585f41284067ba085943c6e`。 [私有运行包](https://www.kaggle.com/datasets/zgs6666/casmi26-6c-clean-runtime-20261210)

Kaggle 导入时递归解开两份作者发布 ZIP。发布前从作者原地址各取得一份文件，逐字节匹配原封存 SHA-256。额外的私有传输数据集只包含两份经过往返校验的 Base64 文件。Notebook 在启动时恢复 ZIP，对照主运行清单校验原始哈希，并逐份校验 Kaggle 自动解包的五个额外副本。两份原 ZIP、三个 checkpoint、运行源码、排序树和融合配置继续使用原封存身份。传输回执 SHA-256 为 `c330ae46bf724f7871889b9a31a222f0b79777b97cd431e60593f6ca8098fe3b`。更新后的 Notebook 输入审计 SHA-256 为 `2dfb2791dbc610d4b471ac5efdc1bb9b3dc2d57a69aa2d7c7fcb27631840d372`。 [Kaggle 数据集解包说明](https://www.kaggle.com/docs/datasets) [私有 ZIP 传输包](https://www.kaggle.com/datasets/zgs6666/casmi26-6c-author-archives-20261210)

v1 在 Kaggle 实际通过 213 份资产核验、还原两份原 ZIP，并识别到两张 Tesla T4。随后因比赛输入目录使用官方混合大小写而退出。v2 在固定比赛 slug 范围内识别目录，已实测找到 `competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet` 和 400 个可运行分子。v2 元数据与 v1 逐字节一致。v1 问题日志 SHA-256 为 `4e6f254eb2638e07a79f37b70978977770347cf539ca916eb15ce479259bbeb2`，v2 Notebook 审计 SHA-256 为 `ca8c954afd452622ebaea64b54d00072aa066eed14a82a6b1fd065f865fcf04b`。 [独立 Notebook](https://www.kaggle.com/code/zgs6666/casmi26-6c-clean-rebuild-20261210)

AutoDL 在主数据集 v1 确认 READY 且日志回传后执行关机。关机命令返回 0，随后三个单独的 SSH 连接均在 banner 阶段断开，回执 SHA-256 为 `7136befa241ded3df67fd54c292dba872fed7a13118410ff8fafeca1a2e605ac`。

## 8. Kaggle v2 验收和正式提交

| 验收项 | 实际结果 |
|---|---|
| Notebook | `zgs6666/casmi26-6c-clean-rebuild-20261210`，版本 2，Kaggle 状态 COMPLETE |
| 运行设置 | 私有，断网，平台超时 32,400 秒，运行识别两张 Tesla T4 |
| 实际处理 | 400 个真实分子，CSV 每个分子一行，分块失败 0 次，Rank-1 交换 0 次 |
| 提交断言 | 10 项全部通过，RDKit `2026.03.3` |
| 实推耗时 | 3899.243 秒 |
| 提交 CSV SHA-256 | `0d9450b19cbf6c987542fc4f817d659eaf6727fbe9bf3edee0d834363714ed19` |
| 正式提交 | 编号 `59639912`，绑定 Notebook v2 及 `submission.csv`，隐藏重跑报错，无公开分数 |

来自 Kaggle 的顶层 CSV、分块目录 CSV 与运行回执中的 SHA-256 完全一致。本地独立核验回执为 `217d9bc3e77f4df5a23b8e1ad2b7a19eeccf0d0cdb7ca08c13e52c747bc57992`。实际 v2 源代码与从 Kaggle 回拉的代码逐字节相同。 [Notebook v2](https://www.kaggle.com/code/zgs6666/casmi26-6c-clean-rebuild-20261210) [比赛提交记录](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions)

本轮正式提交使用独立新 Notebook。原 0.531 的 Notebook 与历史提交继续保留。本地运行证据保存在 `D:/gpt/work/evidence`，v2 实际输出另存于 `D:/gpt/work/kaggle6c_commit_v2`。GitHub 发布包含源码、测试、构建快照及本审计记录。


## 9. 隐藏重跑故障与输入边界复验

正式提交 `59639912` 的后台处理已结束。Kaggle 返回通用的隐藏重跑异常，公开分数和私有分数均为空。平台未返回具体 traceback，因此实际触发原因未能确认。公开 v2 验收结果见第 8 节。 [Kaggle 官方错误说明](https://www.kaggle.com/code-competition-debugging)

v3 在冻结主链外增加独立生产护栏。未知加合物或无效峰数据只在读取实测谱时按原因记录并排除。Stage5 只使用有仪器和碰撞能量的谱，再对保留谱的权重归一化。质量窗内没有任何候选时，从验证过的原候选库按实测质量给出最近候选。完全没有可评分谱但仍有实测质量的分子也使用这一明确标记的质量后备路径。资产哈希、模型完整性以及其他未知错误继续触发失败。

v3 继续绑定 v2 的原始谱库、模型、候选池、阈值和融合回执。所有代码通过 200 项本地测试。Kaggle 配置元数据与 v2 逐字节相同。v3 Notebook 审计 SHA-256 为 `8627984610731495ccc58fada9155d4d75bac90c9276ad7e7e56f1bdbb36dd03`。公开 400 题复验已完成。


### v3 Kaggle 复验及正式提交

| 检查 | 实际结果 |
|---|---|
| Notebook | 相同独立私有 Notebook 版本 3，状态 COMPLETE |
| 公开推理 | 400 个分子，实际全流程 3791.263 秒 |
| 输入护栏 | 无空候选池、无异常实测谱被排除、Stage5 无元数据降级 |
| 官方格式 | 10 项全部通过 |
| 输出 CSV | 与 v2 逐字节相同，SHA-256 为 `0d9450b19cbf6c987542fc4f817d659eaf6727fbe9bf3edee0d834363714ed19` |
| 正式提交 | 编号 `59646952`，绑定 Notebook v3，等待隐藏重跑评分 |

从 Kaggle 回收的两份 v3 CSV 与 v2 的原始哈希一致。v3 验收回执 SHA-256 为 `794d87b05639611959ad3c5b563271b557cb44320143f8facb5542a51dbfc6cf`。 [独立 Notebook](https://www.kaggle.com/code/zgs6666/casmi26-6c-clean-rebuild-20261210) [比赛提交记录](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions)
