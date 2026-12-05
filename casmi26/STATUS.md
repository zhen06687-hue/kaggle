# 当前状态：Stage 3 已正式提交，线上评分待定

状态核对：**2026-12-05 08:55（Asia/Shanghai）**。训练、真实五折评测、4,230,315 行逐折索引、AutoDL 真实 GPU400 重放及回传归档均已完成。**Kaggle v3 已实际完成三题的全部十个模型推理，完整 400 行 CSV 的十项格式断言也通过；但线性外推 400 题约 8.13 小时，未满足额外两小时性能目标，因此该公开 Notebook 实际终态为 ERROR。** 按用户最新三题试机/格式验收要求，独立核验后已通过官方代码提交 API 提交精确 v3，平台接受的 submission 为 **59369065**，当前 **PENDING、无分数**；不能称隐藏评测已完成或性能达标。获批 AutoDL 关机仅尝试一次，独立平台停费证明仍未知。


| 实际完成项 | 结果 |
| --- | --- |
| 模型与结构库 | 30 个历史训练模型完成；部署复用 5 个外折的 10 个 NN/CF 模型，20 个历史折对模型不再用于当前交付；正式库为用户接受的 4,230,315 个混合来源合规结构 |
| 五折评测与索引 | 5 折 /1,250 分子、原/扩展两种候选视图共 14 张 OOF 表；完整逐折 FP16 索引已在私有部署包中回传并验证 |
| AutoDL 真实 400 分子重放 | 1,213 条当前测试谱图；整体 **1,561.059 秒（26.02 分钟）**；应用十项断言与独立 CSV 复核十项均通过；400 个分子均有全部 5 个分子式模型成功，失败查询 0、OOM 重试 0 |
| 大包与日志 | 私有部署 ZIP **19,108,786,846 字节（约 19.11 GB）**，真实 ZIP SHA 已验证；168 个私有日志/报告文件也已回传核验，之后才签发 HMAC 确认 |
| 公开归档 | **133 个公开载荷文件、14 张每张 1,250 行的 HMAC 匿名 OOF 表及 SHA 清单**，归档回执验证通过；不含结构真值、权重字节或私有盐键 |
| Kaggle 三题与格式验收 | 实际 Tesla T4 /Python 3.13 /系统 CUDA Torch 保留；3 题全部五对 NN/CF 执行，CF 失败 0、成功分布 `{'5':3}`；三题真实预测＋397 行显式格式 fallback 的完整 CSV 经原校验与独立复核十项通过 |
| Kaggle 性能与终态 | 三题 worker **312.349458 秒**；400 题引擎粗估 **29,268.621397 秒（8.13017 小时）**，`estimated_400_under_two_hours=false`；公开 Notebook 最终执行日志计时 **658.573051 秒（约 10.98 分钟）**，因严格性能门槛实际为 ERROR，不能记为 COMPLETE 或 3–5 分钟达标 |
| 正式比赛提交 | 官方 `competition_submit_code` 精确 v3 已接受，submission **59369065**；实际查询 **PENDING /public_score=None**，隐藏分支全量推理尚待平台执行/评分；仍仅 Dataset v1、3 个 Notebook 版本，无 v4 重跑 |
| 验证记录 | 恢复归档时完整回归 **1,262 passed /3 skipped**；wrapper/Notebook/缓存相关 **61 项通过（0.83 秒）**，提交控制器相关 **504 项通过（2.88 秒）**，分别报告，未相加声称一轮新完整套件 |

分子级 **MRR@25** 已从最终验证归档中的匿名 OOF 重算，与评测汇总一致：

| 候选视图 | Stage 2 对照 | 固定先验融合 | level-2 crossfit（探索性） |
| --- | ---: | ---: | ---: |
| 原候选 | 0.20375136 | **0.24829516** | 0.27845794 |
| 扩展候选 | 0.20375136 | **0.23520479** | 0.26434283 |

**扩库总体低于原候选，不能宣称扩库提分。** 扩展 NP250 固定先验为 0.89527391、level-2 crossfit 为 0.85799192，均低于 Stage 2 NP250 的 0.91577436。level-2 crossfit 不属于 strict nested 或完全无泄漏/无偏估计。**公开 CV 的每个查询使用其持出外折的一对 NN/CF 模型，部署则使用五对模型集成；这些 CV 数值不是部署五对集成的直接无偏评估，也不是 FP16 量化部署索引的 CV 成绩。**

当前数值与产物以 [验证归档回执](reports/stage3-20261205-recovery1/archive_receipt_verified.json)、[真实评测汇总](reports/stage3-20261205-recovery1/verified_archive/reports/evaluation_aggregate.json)、[匿名 OOF 重算](reports/stage3-20261205-recovery1/verified_archive/reports/oof_recomputed_metrics.json)、[400 分子实机证明](reports/stage3-20261205-recovery1/verified_archive/reports/offline400_aggregate.json) 和 [SHA 清单](reports/stage3-20261205-recovery1/SHA256SUMS) 为准，详见 [Stage 3 报告](reports/stage3_retrieval_report.md)。

**每次关机均须用户单独审批**，回传确认和队列完成不自动授权关机；06:29 归档回执记录的“等待审批”是当时状态，用户于约 06:32 随后批准了本次操作。本次核验记录为 `shutdown_command_attempted=true`、`shutdown_acknowledged=false`、`autodl_shutdown_verified=false`，见 [单次关机核验](reports/stage3-20261205-recovery1/shutdown_dispatch.json)，没有重复关机；连接丢失与平台计费证明分开记录。自动任务保持暂停。

Kaggle 真实结果以 [三题实测及独立验证](reports/stage3-20261205-recovery1/kaggle_three_query_result.json) 和 [正式代码提交回执](reports/stage3-20261205-recovery1/kaggle_code_submission.json) 为准。公开 v3 的三题真实 worker 用时 **312.349457668 秒**，冷启动 **93.522516486 秒**、循环 **218.813241601 秒**，平均 **72.9377472003 秒/题**；按 `cold + loop/3*400` 得到 **29,268.6213966193 秒（8.13017 小时）**。这是包含准备、特征/检索/评分与 CSV 验证的引擎线性粗估，排除 wrapper/bootstrap 额外耗时，批量效应未知；既不是纯 GPU forward 计时，也不保证隐藏测试在九小时预算内完成。

公开 Notebook 的 **ERROR** 由额外两小时估算健康门槛触发，不能隐去或改写成 COMPLETE；三题模型执行和完整 CSV 格式并未失败。原通用 helper 的严格默认门禁继续拒绝该两小时不达标结果，没有伪造 `VERIFIED`。依据用户最新“三题快速试机达到比赛提交要求”的验收，主流程实际下载 ERROR 版本全部输出，独立使用官方 RDKit 对当前完整 400 ID 重跑十项断言，并核对三题原始缓存 CSV/报告 SHA、精确源码版本、Dataset/bundle 绑定；随后在提交锁与 `SUBMIT_STARTED` 记录下，仅调用一次官方 `competition_submit_code` 提交精确 v3，取得 **59369065**。平台接受不等于隐藏评测通过；当前实际状态 **PENDING**，没有新 LB。

[官方公开样例身份](reports/stage3-20261205-recovery1/public_placeholder_identity.json)已确认 1,213 谱图 /400 ID 及固定原始 SHA。只有非 rerun 且该 SHA 精确匹配，才允许三题真实推理＋397 行经官方验证的 `C` 格式 fallback；任何非空 rerun 环境值（包括 `0`、`false`）或 SHA 改变均执行**当前测试全部分子**，无子集、无 fallback、不固定 400 ID。正式隐藏分支尚未完成，不得用公开 400 行格式通过替代隐藏模型推理结果。

历史阶段分别保留 [v1 超时 104/400](reports/stage3-20261205-recovery1/kaggle_gpu_v1_timeout.json)、[v2 用户授权取消](reports/stage3-20261205-recovery1/kaggle_gpu_v2_retired.json)、[v3 启动时身份](reports/stage3-20261205-recovery1/kaggle_fast_v3_running.json) 和 [Dataset v1 核验](reports/stage3-20261205-recovery1/kaggle_dataset_verified.json)。本轮仅 1 次 Dataset 创建、3 个有意 Notebook 版本；没有 v4、额外 GPU commit、再次上传、重训或重新调用 AutoDL。Stage 2 提交 **59318980** 的 **LB 0.167** 仅为已核实历史对照。等待本次线上评分，Git commit/main 推送记录待收尾更新。


以下为过去快照，已被上述当前状态取代。旧打包失败/待重启、95% 索引进度、未运行 400、未回传归档及自动关机描述均不表示当前状态；原始退出码和事件仍作为历史证据保留。

---

# 历史快照：Stage 3 验证与回传中，关机须逐次审批

更新：**2026-12-05 05:48（Asia/Shanghai）**。已重新连上原 RTX PRO6000 实例，核实五折评测真实退出0，以及全部 **4,230,315** 个结构的五折独立 FP16 索引完整保留。正式模型、缓存、评测和索引均未重跑。

上一轮打包漏带依赖清单的真实退出1保留在失败历史。补齐121个源码文件的新快照已部署，并通过远端真实依赖解析；新的 `release-package-recovery1` 已真实退出0，19.1GB离线包正在回传，并已进入400分子GPU断网验证。**400分子 GPU断网推理、完整ZIP/日志回传、最终归档和Kaggle提交仍待实际完成。** 见 [恢复记录](reports/stage3-20261205-recovery1/README.md)。

**最新用户规则：以后每次关机先获用户审批。** 控制器已明确使用 `require-approval`，28项测试验证正常结束、失败和中断均不调用关机。回传确认或队列完成不代表关机授权。申请关机时会说明预计隔多久再次需要 AutoDL/Kaggle GPU。定时自动任务保持暂停。

五折分子级 MRR@25（真实结果，最终归档回传待核验）：

| 候选视图 | Stage2对照 | 固定先验 | level2 crossfit（探索性） |
| --- | ---: | ---: | ---: |
| 原候选 | 0.20375136 | 0.24829516 | 0.27845794 |
| 扩展候选 | 0.20375136 | 0.23520479 | 0.26434283 |

扩库总体分数低于原候选；level2 crossfit并非strict nested或完全无泄漏/无偏估计。正式库为混合生物/公开合规结构，不称千万级纯天然产物。Stage2提交59318980真实LB0.167已核实；当前没有新的Stage3线上分数。详见 [真实CV数字投影](reports/stage3-20261204-continuation/five_fold_retrieval_metrics_prearchive.json) 与 [Stage3报告](reports/stage3_retrieval_report.md)。

以下为上一轮中断时快照，已由本页当前状态取代：

# 历史快照：Stage 3 五折与全库索引完成，打包失败待恢复

CV Status: **STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED**；交付状态：**STAGE3_RELEASE_PACKAGE_FAILED_AWAITING_INSTANCE_RESTART**。更新：**2026-12-05 04:55（Asia/Shanghai）**。正式五折评测与 4,230,315 行全库五折嵌入阶段均真实退出 **0**；随后发布打包真实退出 **1**，部署快照遗漏 `requirements_stage2_lock.txt`。400 分子正式推理、完整包回传和 Kaggle 提交尚未执行，不能标记 Stage 3 完成。

| 项目 | 已核实状态 |
| --- | --- |
| 历史 CV 模型训练 | 15 个检索模型和 15 个分子式模型均完成；部署仅复用五个外折的 10 个模型，不再重训两个全量生产模型 |
| 正式候选库 | **4,230,315 个**经去重与校验的混合生物/公开合规结构，用户已正式接受；不再扩充至千万，也不称为纯天然产物库 |
| 五折评测 | 全部完成，GPU full-evaluation 真实退出 0；原/扩展两种候选视图各 7 种方法，共 14 张 OOF 表 |
| 发布输入与运行环境 | `release-inputs`、`gpu-runtime-ready` 均真实退出 0；Python 3.13.5 / Torch 2.8 CUDA 及原生断网 GPU smoke 已通过 |
| 五折全库嵌入 | **4,230,315 /4,230,315（100%）**；索引阶段于 04:49:44（北京时间）真实退出 0，完整索引/包仍在远端持久化盘，尚未回传 Cloud |
| 当前阻塞与待交付 | 打包源快照缺少根目录依赖锁文件；控制器失败保护已尝试关机，入口不可达但平台停机未独立证实。恢复实例后只接续打包、400 GPU 断网重放、回传/归档、Kaggle 验证/提交及最终 commit/push |

五折分子级 **MRR@25**（完整数值与协议见 [归档前真实指标投影](reports/stage3-20261204-continuation/five_fold_retrieval_metrics_prearchive.json)）：

| 候选视图 | Stage 2 对照 | 固定先验融合 | level-2 crossfit |
| --- | ---: | ---: | ---: |
| 原候选 | 0.20375136 | **0.24829516** | 0.27845794 |
| 扩展候选 | 0.20375136 | **0.23520479** | 0.26434283 |

**扩库后的总体分数低于原候选，不能宣称扩库提分。** 扩展候选的 NP250 MRR 为固定先验 **0.89527391**、level-2 crossfit **0.85799192**，均低于 Stage 2 NP250 对照 **0.91577436**。level-2 crossfit 在四个外折分数表上拟合权重并预测第五折，其他外折模型可能训练过当前报告折，因此它不是 strict nested，也不宣称完全无泄漏或无偏；固定先验对照单独保留。

固定先验对五个通道预先各赋权 0.2。GPU float64 融合表与官方身份 literal 核验实际耗时：原候选 **400.56 秒**、扩展候选 **917.85 秒**，没有将其写成秒级完成。打包前全套本地回归 **1,200 passed /3 skipped**；远端真实 GPU 融合指标一致性测试 **1 passed /0 skipped**。

旧慢评测器已以真实 **143** 安全主动退役，新唯一控制器接管并保留嵌入任务。Fold 0/1 完整结果已复用；旧 Fold 2 的 75 分子仅在进程内存、未作为缓存冒充复用。原定 20 个内层特征上下文与额外生产重训已取消。自动任务已按用户要求暂停，不再恢复定时发送。

失败源码与 20 份本轮原始日志已私有归档，见 [真实失败记录](reports/stage3-20261204-continuation/release_failure.json)。本地修复已准备：新版源码包包含 121 个文件，解包后真实依赖解析通过；修复相关 **159 项检查全部通过**。见 [新版源码包核验](reports/stage3-20261204-continuation/release_source_recovery_ready.json)。该源码包尚未重新部署。恢复实例后保留全部正式权重、缓存、五折结果及已完成索引，只从新的打包阶段接续；不重训、不重建索引。随后实际完成 400 分子 GPU 断网推理、完整 ZIP/日志回传与 SHA 校验，才签发回传确认并完成归档、关机和 Kaggle GPU 正式提交。已尝试的关机命令、连接变化与平台电源/计费状态分开记录；404 不证明停费。

Stage 2 提交 **59318980** 的真实线上 **LB 0.167** 已由官方 API 核实并补记排行榜日志；本轮两个候选视图均精确复现其本地 CV **0.20375135975135975**。当前没有新的 Kaggle 成绩。详见 [Stage 3 当前报告](reports/stage3_retrieval_report.md)、[GPU 接管证据](reports/stage3-20261204-continuation/gpu_handoff_verified.json) 与 [原生 GPU 断网 smoke](reports/stage3-20261204-continuation/native_driver_ipc_gpu_probe.json)。

以下均为历史快照，不表示当前状态。旧“千万库、20 nested 特征上下文、额外全量生产重训、不提交 Kaggle”要求已被用户最新指令替代；当前范围和待办以上文为准。

---

# 历史快照：Stage 3 基础数据就绪，GPU smoke 待重跑

Status: **STAGE3_GPU_SMOKE_INTERRUPTED_SETUP_ERROR**。更新：2026-12-04（Asia/Shanghai）。

RTX PRO 6000 Blackwell 96GB、22 核 CPU、110GiB 实例上完成：Stage 1 全量重建 **35/35 原 SHA 一致**；2,539,608 条观察谱图 mmap、277,566 条官方身份/质量/分子式机械缓存、六来源候选输入准备。实际 GPU FP32 batch 1/32 差异为嵌入 1.19e-7、指纹 logits 2.03e-6，均通过 1e-5 门槛；BF16 硬件检查通过。最新完整 CPU 回归 **470 passed、0 skipped**。

候选基准脚本误用了镜像缺失的 `/usr/bin/time`，返回127，控制器归档全部活动日志后执行远端关机保护。脚本已改用 Bash 内置 `time`，可审阅配方见 `scripts/jobs/`。并行的两分钟训练 smoke 被中断，尚无正式权重、新 CV 成绩或 Kaggle 提交；不能标记 STAGE3_COMPLETED。

当前只配置 SSH/Jupyter 执行凭证，无法从关机状态自行开机。关机命令后服务连接断开，平台电源状态仍缺少独立 API 证明，严格字段 `autodl_shutdown_verified` 为 false。恢复实例与有效直连入口后，只需接续未完成任务。完整证据见 [Stage 3 报告](reports/stage3_retrieval_report.md) 和 `reports/stage3-20261204-gpu/session.json`。

合规核心来源名单去重前不足约600万，千万级候选库尚未构建。生物相关性优先与独立专利扩展库的范围选择仍待确认；专利结构未混称为天然产物。见 [来源审计](docs/stage3_source_audit.md) 与 [PubChem 扩展审计](docs/stage3_pubchem_expansion.md)。

---

以下保留 Stage 2 与 Stage 1 执行历史。

# 历史快照：Stage 2 已正式提交，当时等待评分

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
