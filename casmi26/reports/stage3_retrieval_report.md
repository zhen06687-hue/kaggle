## 后续线上核对：2026-12-05

正式提交 **59369065** 现已由官方 API 核实为 **COMPLETE、公开榜0.171**，见 [核验记录](stage4-20261205/stage3_online_baseline_verified.json)。以下正文中的PENDING和“无新LB”是提交时的历史状态，不再代表当前线上结果。

---

# Stage 3 执行报告：已正式提交，隐藏评测与评分待定

状态核对：**2026-12-05 08:55（Asia/Shanghai）**。训练、真实五折评测、全部 4,230,315 行五折索引、AutoDL GPU400 重放与回传归档均已完成。**Kaggle v3 的三题全部十个模型实际执行、完整 400 行 CSV 十项格式校验及本地独立复核通过；400 题引擎线性粗估 8.13 小时，未达到额外两小时性能目标，公开 Notebook 因此实际为 ERROR。** 按用户最新三题试机/格式验收要求，精确 v3 已通过官方代码提交 API 被接受，submission **59369065**，实际状态 **PENDING、public_score=None**；不声称隐藏模型推理/评分完成。AutoDL 获批单次关机已尝试，无执行确认或独立平台停费证明。


## 正式范围与验证边界

正式候选库为用户接受的 **4,230,315 个去重合格的混合生物/公开合规结构**，不再扩充至千万，也不描述为纯天然产物库。六来源 11,695,311 条输入经过原始字符串去重、质量/元素/电荷过滤与官方身份去重；LOTUS 重复观测行不冒充独立结构，HMDB 与受限的新版 NPAtlas 未混入。

15 个检索模型与 15 个分子式模型均完成正式训练。当前交付复用五个外折的 **10 个 NN/CF 模型**；20 个历史折对模型权重保留但不用于当前评测/部署，不再运行 20 个内层特征上下文或重训两个全量生产模型。检索模型每个 **30,242,476** 参数，分子式模型每个注册 **27,686,312** 参数、其中 **25,499,393** 参与分子式损失。未加载外部 DreaMS/MIST/JESTR 预训练权重。

**公开 CV 中每个查询使用其持出外折的一对 NN/CF 模型；部署使用五对模型集成，因此这些 CV 数值不是部署五对集成的直接无偏评估，也不是 FP16 量化部署索引的 CV 成绩。** 五个独立学习空间各自绑定相应检索权重，通过候选分数集成，不直接平均不同折的原始潜在向量。

固定先验在最终评分前声明，`stage2/cosine/fingerprint/formula/np_prior` 五个通道各权重 **0.2**。level-2 crossfit 在其他四个外折分数上拟合权重、预测第五折；目标折标签不参与其融合拟合，但其他外折模型可能训练过当前报告折分子。因此它是探索性结果，**不是 strict nested、完全无泄漏或无偏的 meta OOF**。

## 最终验证归档中的真实五折结果

评测覆盖 **5 折 /1,250 分子**、NP 子集 250 分子，Class 1/2/3 分别为 263/495/492 分子。评测阶段真实退出 0；133 个公开归档文件完成回传校验，14 张 HMAC 匿名 OOF 表各 1,250 行的重算 MRR 与评测汇总全部一致。数据源为 [验证后的评测汇总](stage3-20261205-recovery1/verified_archive/reports/evaluation_aggregate.json) 和 [匿名 OOF 重算结果](stage3-20261205-recovery1/verified_archive/reports/oof_recomputed_metrics.json)，不再只引用归档前投影。

分子级 **MRR@25**，表格显示九位小数，完整精度见 JSON：

| 候选视图 | 方法 | 总体 1,250 | NP250 | Class 1 | Class 2 | Class 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 原候选 | Stage 2 对照 | 0.203751360 | 0.915774359 | 0.912242510 | 0.017980673 | 0.011928834 |
| 原候选 | 固定先验 | 0.248295159 | 0.912632035 | 0.908909848 | 0.130274193 | 0.013902303 |
| 原候选 | level-2 crossfit（探索性） | 0.278457938 | 0.806128083 | 0.807250474 | 0.259534778 | 0.014828930 |
| 扩展候选 | Stage 2 对照 | 0.203751360 | 0.915774359 | 0.912242510 | 0.017980673 | 0.011928834 |
| 扩展候选 | 固定先验 | 0.235204787 | 0.895273913 | 0.892755394 | 0.106288692 | 0.013411408 |
| 扩展候选 | level-2 crossfit（探索性） | 0.264342835 | 0.857991923 | 0.856994857 | 0.198616336 | 0.013666280 |

全部 14 张 OOF 表的总体消融：

| 方法 | 原候选 MRR@25 | 扩展候选 MRR@25 |
| --- | ---: | ---: |
| `stage2_only` | 0.203751360 | 0.203751360 |
| `cosine_only` | 0.142264243 | 0.066665442 |
| `fingerprint_only` | 0.041262371 | 0.013679162 |
| `stage3_retrieval` | 0.141222163 | 0.111662065 |
| `formula_only` | 0.116851339 | 0.026599139 |
| `fixed_prior` | 0.248295159 | 0.235204787 |
| `level2_crossfit` | 0.278457938 | 0.264342835 |

固定先验在当前本地总体 CV 高于 Stage 2 对照，但 **扩展候选总体分数低于原候选，不能声称扩库提分**。扩展 NP250 的固定先验 **0.8952739130434783**、level-2 crossfit **0.8579919228114881**，均低于 Stage 2 NP250 的 **0.915774358974359**。这些本地结果不代表线上提升；当前没有本轮 Kaggle 分数。

两种视图的 Stage 2 对照均精确复现 **0.20375135975135975**。独立分子式五折 Top-1/5/10 召回为 **68.88% /87.04% /90.64%**，67 个真值超出化学上限、8 个枚举失败按未命中计，没有注入真值；分子式召回和结构 MRR 是不同指标。

融合表真实采用 CUDA/float64，复现 CPython 3.12+ Neumaier 补偿求和，并执行排名并集的官方身份 literal 核验；原候选耗时 **400.556778 秒**、扩展候选 **917.846946 秒**，未将其描述为秒级完成。完整 CV 源报告 SHA 为 `6087dc693a72f62600a5bae5e006e6f55ffdb9e75d85622b1b9fe9ce4392bd8a`。

## 真实 400 分子 GPU 断网重放

在实测 **RTX PRO 6000 Blackwell 96 GB、22 CPU /110 GiB** 上，以独立 **Python 3.13.5 /Torch 2.8.0+cu128** 环境重放当前 **1,213 条谱图 /400 分子**，真实退出 **0**。完整新进程耗时 **1,561.059007 秒（26.02 分钟）**，应用计时 **1,541.512088 秒（25.69 分钟）**。见 [400 分子验证汇总](stage3-20261205-recovery1/verified_archive/reports/offline400_aggregate.json) 和 [已验证回执](stage3-20261205-recovery1/archive_receipt_verified.json)。

- 应用十项断言和独立 CSV 再验证十项均通过：精确 RDKit 2026.03.3、两列 schema、非空输出/字段、ID 唯一/当前查询覆盖、每分子 1–25 候选、合法官方身份、同分子规范化身份无重复、CSV round-trip 完整性。
- 实际输出 **400 行、10,000 个候选**，每行 25 个候选。400 个分子均有 **全部 5 个分子式模型成功**，`formula_failure_queries=0`；未发生 OOM 重试。
- 实际 CPU 准备为 12 个 worker、分子式准备为 8 个 worker。CUDA 峰值分配 **3,512,079,360 字节（约 3.27 GiB）**；这不是 NVML 总保留显存。逐任务 CPU wall 等字段未写入最终报告，未据此编造 Kaggle 用时。
- 五折 FP16 索引按需读取，候选分数在 GPU 批量计算；CPU 化学、Stage 2 analog、冷启动和全包校验仍计入实际耗时。该 26.02 分钟不是较少 CPU 的 Kaggle 主机耗时保证。
- 原生 OS guard 与同进程过滤复核均通过，阻断 IP 网络并允许 GPU 驱动所需的本地 UNIX IPC；威胁模型信任本地 peer，不声称隔离恶意 UNIX IPC或禁止全部 socket。应用报告自身的 `network_isolation_verified=false` 保持原值，独立 OS guard 证明另行核实，未将两者混写。

可见测试是官方占位数据，400 重放证明完整管线和提交格式可用，不是泛化成绩。私有 CSV 只作为实际输出/复核证据，不上传为候选 Dataset，也不用作 Kaggle 推理替代；Notebook 始终读取当次 `test.parquet` 的动态查询 ID。

## 部署包与归档回传

完整部署包 **19,108,786,846 字节（约 19.11 GB）**已真实回传并校验。168 个私有日志/报告文件的快照也已回传，通过独立校验后才签发 HMAC 确认；随后 `assets-return-gate`、`archive-final` 均真实退出 0，watchdog 验证公开归档回执。守护队列于 **06:27:16** 完成，当时没有执行关机，而是等待用户审批。

| 对象 | 实际 SHA-256 |
| --- | --- |
| 私有完整部署 ZIP | `fbee24f5f1f09f3a38ac111f0ca9620f91aca77ef58cdaf19f5595120ed58256` |
| 私有日志快照 | `34a64d0c008f040e44c1b9446ffb5bca669281e52b6886f7c63375ee748a1a86` |
| 已验证公开归档 | `f42d6a4e4a460d866176eccd5f1e6a375c582079cab8545a91dc8d81170137df` |
| Bundle manifest | `960d923361e647722d3f795c664c5cd9213f99b7f933f9c7b4d0937d8308da16` |
| 实际 400 输出 CSV（仅私有保存） | `36f0d86509fae7995c9af688bf574aa2a9863d86b17ad00a9d700e3cced3521d` |

公开归档为 **1,510,450 字节、133 个公开载荷文件**，包含汇总、checkpoint/索引哈希清单和 14 张匿名 OOF 表；HMAC 盐键保留在私有远端数据盘，不返回原始结构真值、真实分子 ID 或权重字节。见 [运行清单](stage3-20261205-recovery1/verified_archive/run_inventory.json)、[载荷清单](stage3-20261205-recovery1/verified_archive/payload_manifest.json)、[SHA256SUMS](stage3-20261205-recovery1/SHA256SUMS) 和 [归档回执](stage3-20261205-recovery1/archive_receipt_verified.json)。恢复归档时的完整本地回归为 **1,262 passed /3 skipped**，记录见 [pytest-full-recovery.xml](stage3-20261205-recovery1/pytest-full-recovery.xml)；实机 GPU 重放另有上述成功证据。

## 关机记录与 Kaggle 精确 v3 正式提交

最新规则是 **每次关机必须取得用户单独审批**；ZIP 回传确认、公开归档成功或队列完成都不能代替授权。06:29 归档回执中的待审批字段记录当时状态；用户于约 **06:32** 随后明确批准本次 AutoDL 关机。本次单次关机核验区间为 **06:31:36–06:33:09**：`shutdown_command_attempted=true`、`shutdown_acknowledged=false`、`autodl_shutdown_verified=false`，见 [单次关机核验记录](stage3-20261205-recovery1/shutdown_dispatch.json)。连接随后丢失，与实例停机相符，但不提供独立平台计费证明；没有重复关机，当前不声称 `autodl_shutdown_verified=true`。

私有 Dataset **`zgs6666/casmi26-stage3-private-gpu-assets` 第 1 版**已在服务端 READY，保持私有；平台已自动展开运行时包，**106 个文件**的名称和大小与已验证本地清单完全相符。完整包 SHA/bundle manifest 绑定与本轮回传一致。此处诚实区分 `server_file_sizes_verified=true` 与 `server_file_hashes_verified=false`：列表核验不是服务器内容 SHA 证明，完整内容仍由 Notebook 启动时逐项验证。见 [Dataset 实测核验](stage3-20261205-recovery1/kaggle_dataset_verified.json)。

私有 Notebook **`zgs6666/casmi26-stage3-five-fold-gpu-ensemble` 第 1 版**的实际终态为 **CANCEL_ACKNOWLEDGED**，官方错误类别为最大执行时长 **3,600 秒**超限。最后真实日志为 **104/400 分子、13 个 query batch、推理计时 3,214.657877 秒**；没有完整 400 报告或 Kaggle 十项断言通过证明，也没有正式提交。见 [v1 真实超时证明](stage3-20261205-recovery1/kaggle_gpu_v1_timeout.json)。这次失败没有重传数据或重新训练。

GPU 可用配额刷新实测为 **108,000 秒**后，曾启动第 2 版并设置 21,600 秒时限。随后用户明确要求改为公开样例三题快速试机；v2 已通过精确官方版本身份执行一次取消请求，平台终态实际为 **CANCEL_ACKNOWLEDGED**，见 [v2 授权取消](stage3-20261205-recovery1/kaggle_gpu_v2_retired.json)。v2 未完成的全量公开评测不记为成功。

私有 Notebook **`zgs6666/casmi26-stage3-five-fold-gpu-ensemble` 第 3 版**仅 push 一次。其启动时 GPU/Internet=false、Dataset v1 与精确源码身份见 [启动记录](stage3-20261205-recovery1/kaggle_fast_v3_running.json)；最终执行和独立核验见 [三题真实结果](stage3-20261205-recovery1/kaggle_three_query_result.json)。实际环境为 **Tesla T4 /Python 3.13 /系统 CUDA Torch 保留**。保持输入顺序的三题已运行全部 **5 NN＋5 CF**；`formula_failure_queries=0`、成功模型分布为 **`{'5':3}`**。三题原始预测保留，其余 397 行仅以经官方身份验证的 `C` 作为公开试机格式 fallback；完整当前 400 ID 的 CSV 在原 `write_submission` 与独立官方 RDKit 复核中均通过十项断言。

实际计时如下，数值来自三题 worker，没有编造纯 GPU 分段：

| 实测/计算项 | 秒 |
| --- | ---: |
| 公开 Notebook 最终执行日志计时 | 658.573050868 |
| wrapper 实测总耗时 | 415.294982099 |
| 三题 worker 总耗时 | 312.349457668 |
| 冷启动：包复核、模型/目录加载合并 | 93.522516486 |
| 三题循环：CPU 准备、特征/检索/评分及 CSV 校验合并 | 218.813241601 |
| 平均循环耗时/题 | 72.9377472003 |
| 400 题引擎线性粗估：`cold + loop/3*400` | 29268.6213966193 |

粗估约 **8.13017 小时**，`estimated_400_under_two_hours=false`。估算排除 wrapper/bootstrap 额外耗时、批量效应未知，不保证隐藏测试能在比赛九小时预算内完成。公开 Notebook 最终执行日志计时约 **10.98 分钟**，三题 worker 自身也超过五分钟，不能称为 3–5 分钟达标；该结果不能记为“两小时性能目标通过”。

**公开 v3 Notebook 的实际终态是 ERROR**，原因是保留的严格两小时估算健康门槛失败，三题模型执行和完整格式校验本身均成功。原通用提交 helper 继续按默认严格门禁拒绝该性能不达标结果；没有伪造 generic `VERIFIED` 或把 ERROR 改为 COMPLETE。用户随后明确以“三题快速试机达到比赛提交要求”验收，采用比赛九小时约束。主流程实际下载该 ERROR 精确版本全部文件，在独立官方 RDKit 环境对完整当前 400 ID 重跑十断言，并核对三题原始缓存 CSV/报告 SHA、源码精确版本、Dataset/bundle 绑定。

在上述实际验收后，通过操作锁与 `SUBMIT_STARTED` 记录，仅一次直接调用官方 **`competition_submit_code`**，绑定**精确 Notebook v3**及 `submission.csv`，平台接受 submission **59369065**。见 [正式代码提交回执](stage3-20261205-recovery1/kaggle_code_submission.json)。实际 `GetSubmission` 查询为 **PENDING**、`public_score=None`；API 返回 `daily_submissions_remaining=4`（当日剩余 4 次）。代码提交被接受不等于隐藏评测完成或已有分数；没有 v4 重跑或额外 GPU commit，也未重新调用 AutoDL、重训、重建索引或重传 Dataset。

[官方重新下载的公开样例](stage3-20261205-recovery1/public_placeholder_identity.json)为 **4,848,729 字节、1,213 条谱图 /400 ID**，原始 SHA `2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0`。只有**非比赛 rerun 且原始 SHA 精确匹配**时才允许公开三题＋397 格式 fallback；prepare/merge 还显式复查 1,213 谱图/400 ID。任何非空 rerun 环境值（包括 `0`、`false`）或输入哈希变化，均调用原 worker 推理**当前测试全部分子**，无子集、无 fallback、不固定为 400 ID。隐藏分支仍待平台执行/评分，公开格式通过不能冒充真实隐藏全量模型结果。

Notebook 保留系统 CUDA Torch，仅离线补缺失非 Torch 依赖和精确 RDKit。`/tmp` 缓存路径按原字节复制并同流校验 SHA，所有资产完整校验后才执行 bundle 代码/安装，原 worker 全部校验保留。相关 wrapper/Notebook/缓存测试为 **61 passed（0.83 秒）**；提交控制器相关回归为 **504 passed（2.88 秒）**，两者分别记录，不加总声称完成一轮新的完整套件。旧完整恢复回归 **1,262 passed /3 skipped** 的适用范围保持不变。

Stage 2 提交 **59318980** 的真实公开榜 **0.167** 是已核实历史对照，本轮暂无新 LB，不能据本地 CV 推测线上提升。全部五折指标、匿名 OOF、归档 SHA 和关机核验如上；最终 Git commit/main 推送记录由收尾流程更新。自动任务保持暂停。


## 近期失败历史（已恢复）

先前 `release-package` 因源快照漏带 `requirements_stage2_lock.txt` 真实退出 1。错误及旧控制器失败关机尝试保存在 [原失败证据](stage3-20261204-continuation/release_failure.json)，没有改写成成功。用户随后重新启动实例；补齐根依赖清单的 121 文件快照通过解包后的真实依赖解析，新阶段 `release-package-recovery1`、400 重放与后续回传/归档全部实际通过。旧权重、评测与完整索引始终复用，未重训或重建。产品源码快照与更新后的本地控制器分别记录哈希，不宣称后续 Git 工作树与已打包源码逐字节相同。

---

## 历史准备与连接故障记录

**以下为过去阶段原始记录，不表示当前状态或当前验收范围。旧千万规模、20 个 nested 特征上下文、全量生产重训及不提交 Kaggle 限制已经作废；当前范围、进度和下一步以上文为准。**


2026-12-04（Asia/Shanghai）。当前状态：`STAGE3_GPU_SMOKE_INTERRUPTED_SETUP_ERROR`。用户在本轮明确选择调整资源后再完整构建，并持续授权直接使用 AutoDL、结束后关机。本报告不包含新的模型 CV 或排行榜分数。

已通过配置的 Jupyter HTTPS/终端通道执行远端命令。直连 SSH 失败，CONNECT 后 SSH banner 读取失败；连接地址、口令及令牌不记录在本报告。远端确认 `/root/autodl-tmp/` 持久化盘存在，可用约 161 GB；初始无历史 Stage 1 数据，无 `/dev/nvidia*`，`nvidia-smi` 无执行权限，PyTorch `cuda.is_available()` 为 false。cgroup 实际限额为 **0.5 CPU 核、2 GiB 内存**，不能将 `os.cpu_count() == 208` 当作已分配的算力。因此本轮仅下载和校验输入、开发代码及运行 CPU 测试；未启动全量 Stage 1 重建、候选库规范化或 GPU 训练。

## 已实现并验证的准备工作

- 远程执行器支持 SSH、HTTP CONNECT、Jupyter 回退，分块文件传输、后台任务与监控。日志统一脱敏，Git 检查实际暂存 blob；包括配置的主机地址、Jupyter URL、SSH 口令和 Kaggle 令牌。
- 候选库采用 SQLite 磁盘去重及排序，再生成 mmap 数组；官方 RDKit 2026.03.3 `Canonicalize` 身份、合法元素、140–1200 Da、中性单组分、压缩 Morgan/MACCS 指纹、来源标志及 NP 分数。每折必须加载 Class 3 禁止键，支持原候选与扩展候选对照视图。未构建生产索引；没有宣称达到千万分子。
- 分子式枚举器有质量窗口、价态/RDBE 过滤及明确搜索预算；超预算会报错，不返回伪装成完整的候选集合。分子式排序网络已实现；全元素高质量枚举性能及完整分子式训练仍待完成。
- 谱图编码器、跨谱集合聚合、2D GINE 图与多尺度指纹编码器、同质量/分子式负例及多任务损失已实现。FP32 eval 的 batch 1/32 嵌入及指纹 logits 不变性测试通过，覆盖长短悬殊谱图和恶意 padding。
- 训练数据读取只缓存观测字段，折内训练排除验证分子官方身份别名及相同谱图。训练器提供 GPU BF16、两阶段域训练与 smoke 入口；CPU 测试不能证明 GPU 执行或训练质量。
- 独立就绪检查器逐一核对原清单 35 个文件，区分缺失与哈希不符。只有原始数据、Stage 1、完整候选库和实际千万行证据全部通过才允许标为 `STAGE3_DATA_READY_FOR_GPU`。

## 数据来源与缓存

来源许可、版本、下载地址及可验证校验和见 [数据源审计](../docs/stage3_source_audit.md)。采用 COCONUT CC0、LOTUS CC BY 4.0、NPAtlas **2024_03** CC BY 4.0、ChEBI CC BY 4.0，以及提供方声明 MIT 的固定 MassSpecGym 4M 检索池。HMDB 与新版 NPAtlas 的非商业限制不能视为无条件开放，默认排除。相关来源的重叠意味着下载行数不能证明千万级独立候选。

实际获取结果、SHA-256 和远端就绪状态将归档在 `reports/stage3-20261204-preparation/`。数据及临时文件位于远端 `/root/autodl-tmp/casmi26/`；私有训练结构和压缩包不进入 Git。此次采集不改变原 `artifacts_manifest.json`，也不把原始数据下载等同于 Stage 1 重建完成。

## 未完成的验收项

完整 Stage 1 哈希对齐、千万级合规候选构建、GPU 两分钟 smoke、完整分子式训练、五折检索训练与两组候选库评测、Nested OOF 融合、全库模型嵌入、Python 3.13 离线推理包及 400 分子断网测试均未完成。未生成模型权重或 OOF 分数，未调用 `kaggle competitions submit`。Stage 2 已验证基线仍为 **MRR@25 0.20375135975135975**。

后续算力满足条件后，应先使用 `scripts/check_stage3_readiness.py` 查看缺失项，重建并核验 Stage 1 与候选索引，然后补齐分子式训练/评测及正式离线推理集成。当前训练器的单折损失和权重不能直接视为完整 Stage 3 评测或部署交付。

## 本轮收尾证据

本轮完整回归 **390 passed，0 skipped**，含真实官方 v14 Notebook AST 一致性。另以固定版本 NPAtlas 的前 100 条真实记录做开发限额 smoke，得到 98 个通过过滤的唯一结构，索引哈希通过；这不是生产候选库。测试、来源缓存及远端关机证据归档在同目录运行记录。只在实际取得关机证据后更新 `autodl_shutdown_verified`；网络断开本身不能证明计费后台状态。

本轮实际获取完成：官方压缩包与五个外部结构快照合计 3,945,163,344 字节；官方三个 raw 文件哈希全部与原清单一致，六份来源许可/版本旁证齐备。完整 Stage 1 检查仅 3/35 文件存在，另外 32 个 processed/CV 文件缺失，候选生产索引未构建，因此仍为 `STAGE3_DATA_NOT_READY`。

北京时间 2026-12-04 07:51:53 发出 `/usr/bin/shutdown -h now` 后终端连接丢失；后续 15 轮探测中 SSH 不可达，Jupyter 显示 AutoDL 网关 404。严格核验器将 404 记为未知，不把它当作平台已关机或停费的证明。因此当前 `autodl_shutdown_verified: false`，不是停机验收通过；平台电源状态仍待确认。临时 Kaggle 令牌已删除。AutoDL [官方文档](https://www.autodl.com/docs/save_money/)支持使用完整路径 shutdown 作为任务后关机命令，但没有为此 404 提供电源状态保证。

用户随后报告已重新开机、连接信息未变。完整 Jupyter 链接、带随机参数的 `/api/status` 及文档中的 `/jupyter/api/status` 均返回同一 AutoDL 网关 404，SSH 两种通道也未恢复。当前接续状态为 `STAGE3_WAITING_FOR_REMOTE_RECONNECT`，未核实重启后的硬件，不把上一轮连接观测当作当前实例电源状态。


## GPU 接续实测与本轮中断

用户提供新的直连入口后，实测为 RTX PRO 6000 Blackwell 97,887 MiB、22 核与110GiB，PyTorch2.8.0+cu128。全量 Stage1 重建耗时约6.3分钟，35个文件全部与原SHA一致；观察缓存2,539,608谱图/201,328,932峰/11,053空谱，机械身份缓存277,566条且0无效结构，六个候选输入与私有分发范围准备完成。

实际GPU、FP32、6层512维编码器的batch1/32测试：嵌入最大绝对差1.1920928955078125e-7，指纹logits2.0265579223632812e-6，均低于1e-5。硬件BF16矩阵检查通过。分子式训练/评测与检索严格NestedOOF代码、身份缓存与加权采样优化均已补齐并通过CPU测试；这不代表已完成真实训练。

`core-catalog-benchmark` 因作业脚本误用未安装的 `/usr/bin/time` 返回127。这是控制脚本缺陷，现已改为不依赖外部程序的Bash内置 `time`，并将完整非秘密作业配方保存到 `scripts/jobs/`。控制器归档了所有活动任务日志后发出关机命令；同时运行的 `retriever-gpu-smoke` 因此中断，没有2分钟smoke通过记录、正式权重或CV成绩。全部准备数据留在持久化盘。关机服务连接已断，缺少平台API仍不能独立证明电源/计费状态，严格字段继续为false。完整控制器记录见 `stage3-20261204-gpu/session.json`。

当前来源名单去重前也不足约600万。已另审计了998,957个合规来源且关联生物测定的PubChem候选，以及15,303,594个广泛专利化学候选的查询；它们的规范化去重数量尚未测定。专利结构不能冒称天然产物/代谢物，也未自动混入核心库。详见来源扩展审计。千万级门槛未通过；当前不能标记STAGE3_COMPLETED。
