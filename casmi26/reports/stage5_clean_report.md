# Stage 5 实际评测与交付报告

最后平台核验：2026-12-08T12:16:37+08:00（Asia/Shanghai；04:16:37Z）。按用户要求停止后续监控，本次报告不等待评分。

完整五折科学评测已独立核验：1,250 个唯一分子（NP 250 个）、2,000 个查询视图、28,000 行匿名 OOF。五折 NN／CF 模型和全库检索嵌入复用，正式混合来源结构库为 4,236,694 个（原 4,230,315 个＋6,379 个 PubChem 身份），不表述为纯天然产物或千万库。

50/50 LightGBM／CatBoost 带 lib_guard 融合的 EXPANDED MRR@25 为 **0.346798**；用户假设加权 NP MRR@25 为 **0.632629**。

Stage 5 正式提交 **59526033** 已获平台受理，最后核验状态为 **PENDING，线上分数为空**。Stage 4 的提交 59483535／LB 0.215 仅保留为历史对照。

## 五折与 NP 三视图

三个 NP 视图对同一组 250 个分子作不同反事实掩码，并非互斥的比赛 Class 成员。0.17／0.50／0.33 为用户提出的权重假设，不是已验证的隐藏分布。EXPANDED 的分母为 1,250，每个 NP 视图的分母均为 250。

| 方法 | EXPANDED MRR@25 | Recall@1 | Recall@25 | NP1 MRR | NP2 MRR | NP3 MRR | 假设加权 NP MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stage2_only | 0.203393 | 0.190400 | 0.235200 | 0.919951 | 0.166108 | 0.136175 | 0.284383 |
| cosine_only | 0.259610 | 0.188000 | 0.458400 | 0.073065 | 0.072161 | 0.023431 | 0.056234 |
| fingerprint_only | 0.047969 | 0.017600 | 0.232000 | 0.050849 | 0.048447 | 0.024233 | 0.040865 |
| forward_only | 0.288373 | 0.206400 | 0.505600 | 0.425823 | 0.352434 | 0.053602 | 0.266296 |
| pubchem_prior_only | 0.151298 | 0.132000 | 0.180000 | 0.756489 | 0.715051 | 0.000000 | 0.486128 |
| fixed_prior | 0.223711 | 0.186400 | 0.416000 | 0.918471 | 0.184398 | 0.011878 | 0.252259 |
| fixed_prior_lib_guard | 0.223711 | 0.186400 | 0.416000 | 0.918471 | 0.184398 | 0.011878 | 0.252259 |
| lgbm_without_guard | 0.309960 | 0.221600 | 0.582400 | 0.644135 | 0.859593 | 0.209002 | 0.608270 |
| lgbm_lib_guard | 0.311693 | 0.224000 | 0.582400 | 0.652802 | 0.857593 | 0.209002 | 0.608744 |
| catboost_without_guard | 0.374701 | 0.291200 | 0.592800 | 0.809625 | 0.869009 | 0.197192 | 0.637214 |
| catboost_lib_guard | 0.375101 | 0.292000 | 0.592800 | 0.811625 | 0.867009 | 0.197192 | 0.636554 |
| lgbm_catboost_mean_lib_guard | 0.346798 | 0.261600 | 0.593600 | 0.759818 | 0.871127 | 0.205747 | 0.632629 |
| lgbm_without_forward | 0.261036 | 0.164800 | 0.584000 | 0.629872 | 0.861710 | 0.222714 | 0.611429 |
| lgbm_without_pubchem | 0.310993 | 0.223200 | 0.582400 | 0.418647 | 0.775214 | 0.201585 | 0.525300 |

CV 每次只用该持出折的基模型；树的训练分子可能已参与对应基模型训练，存在 in-sample／held-out 特征分布偏差。生产使用五折神经集成，另有 OOF 到生产的分布变化。本评测不称 strict nested 或无偏估计。

## 质量目标与消融

| 目标 | 实测 | 结果 |
| --- | ---: | --- |
| NP2 cosine_only >0.20 | 0.072161 | 未达标 |
| NP2 fingerprint_only >0.12 | 0.048447 | 未达标 |
| 带门控 LightGBM 在三个 NP 视图均胜过本批全部单通道 | 三视图严格逐一比较 | 未达标 |

| 移除通道后重拟合 | 视图 | Full−Removed 配对 MRR 差 | 改善／下降／相同 |
| --- | --- | ---: | ---: |
| lgbm_without_forward | EXPANDED | +0.050657 | 299／145／806 |
| lgbm_without_forward | NP_CLASS_1 | +0.022930 | 61／31／158 |
| lgbm_without_forward | NP_CLASS_2 | -0.004117 | 7／14／229 |
| lgbm_without_forward | NP_CLASS_3 | -0.013711 | 11／16／223 |
| lgbm_without_pubchem | EXPANDED | +0.000700 | 190／247／813 |
| lgbm_without_pubchem | NP_CLASS_1 | +0.234155 | 151／15／84 |
| lgbm_without_pubchem | NP_CLASS_2 | +0.082379 | 41／14／195 |
| lgbm_without_pubchem | NP_CLASS_3 | +0.007417 | 19／12／219 |

消融复用相同已生成 Top-K 候选池，再移除特征重拟合；没有独立重建“不用该模块”的候选池，不作因果归因。负差值如实保留。

## LightGBM 实测 Top-30

| 排名 | 特征 | Gain | Split |
| ---: | --- | ---: | ---: |
| 1 | stage2_raw_score | 81739.051932 | 698 |
| 2 | pubchem_pmid_log1p | 38769.696425 | 1547 |
| 3 | z_forward_mean | 34639.362142 | 726 |
| 4 | external_source_count | 14308.780860 | 718 |
| 5 | stage2_candidate_gap_from_top1 | 11178.529666 | 473 |
| 6 | z_iceberg | 4992.591666 | 564 |
| 7 | stage2_parent_similarity | 2279.335578 | 544 |
| 8 | stage2_best_sqrt_cosine | 2232.145104 | 384 |
| 9 | stage2_max_query_score | 2064.134356 | 165 |
| 10 | cosine_gap_from_best | 1732.231682 | 1356 |
| 11 | stage2_matched_peaks_available | 1607.662089 | 533 |
| 12 | stage2_nl_entropy_sim | 1528.131868 | 405 |
| 13 | candidate_in_catalog | 1477.454283 | 382 |
| 14 | in_chebi | 1465.015128 | 322 |
| 15 | cosine | 1147.476560 | 1252 |
| 16 | mass_abs_error_ppm | 1032.661719 | 669 |
| 17 | analog_candidate | 955.130991 | 129 |
| 18 | np_likeness | 946.786997 | 838 |
| 19 | cosine_z | 942.611872 | 1105 |
| 20 | fp_loglikelihood | 738.000774 | 1193 |
| 21 | metfrag_weighted_explained_intensity | 617.947354 | 299 |
| 22 | fp_logodds | 564.362145 | 1071 |
| 23 | fp_soft_cosine | 467.677098 | 714 |
| 24 | in_lotus | 462.715952 | 205 |
| 25 | virtual_route_prior | 386.763953 | 163 |
| 26 | metfrag_fragment_count | 371.471040 | 471 |
| 27 | candidate_exact_mass | 360.817823 | 226 |
| 28 | fp_soft_tanimoto | 322.926837 | 660 |
| 29 | stage2_top1_margin | 306.282165 | 234 |
| 30 | metfrag_neutral_loss_score | 285.979194 | 280 |

以上为实际树模型报告的全局 Top-30；控制端核验每折 Top-30 的形状、顺序和全局 gain 上下界。每折截断表不一定覆盖全部 79 个特征，不能一概声称控制端重算了全部 79 项重要性总和。

## 外部预训练参考队列

| 公开参考集合 | NP seen | NP unseen | unseen <50 | unseen 融合加权 MRR |
| --- | ---: | ---: | --- | ---: |
| whole_msg15 | 236 | 14 | 是 | 0.484846 |
| msg15_source_train | 215 | 35 | 是 | 0.616894 |
| msg15_source_val | 11 | 239 | 否 | 0.630107 |
| msg15_source_test | 10 | 240 | 否 | 0.628815 |
| msg15_source_train_or_val | 226 | 24 | 是 | 0.584563 |
| msg15_known_ce_source_train | 187 | 63 | 否 | 0.561546 |
| msg15_simulation_known_ce_whole | 204 | 46 | 是 | 0.499309 |
| msg15_simulation_known_ce_source_train | 184 | 66 | 否 | 0.562688 |
| msg15_simulation_known_ce_source_train_or_val | 194 | 56 | 否 | 0.539463 |
| msg15_train_declared_iceberg_conditions | 215 | 35 | 是 | 0.616894 |
| author_bundled_msg_labels_whole | 204 | 46 | 是 | 0.499309 |

seen／unseen 只表示公开参考快照中的身份成员关系，11 组集合互有重叠，并非真实历史 checkpoint 训练／选模暴露清单。小样本不能支持稳定泛化或因果结论；空组显示“—”，不冒充零分。这些标签只用于评后分层，没有进入训练或生产特征。

## 历史完整 400 题与本次 30 题部署复核

此前 AutoDL 原生 Python 3.13 已真实完成 400／400 题，CUDA 推理、断网隔离及十项格式断言通过，保底 0。原报告内计时 **1501.834 秒（25.03 分钟）**，其开发包主体仍为 `e7cd77c570b379fd0ae00ec03049d9069a243daacf75a6fd886575b36663d59e`，不会改写为新布局的 400 题执行证明。

本次按用户更新要求，只在 AutoDL 对新布局真实复核 **30／30 题**，保底 0；原生 Python 3.13、系统 CUDA Torch、断网保护、十项格式断言通过，五个 CF 模型对全部 30 题均成功。新进程总计时 **219.259 秒（3.65 分钟）**。30 题是部署复核样本，不是新的完整 400 题评测，也不是 Kaggle T4 全量计时。

重复的 runtime-v4 400 题任务按用户指示取消，保留真实 CANCELLED／143 退出证明；它没有被记成成功。旧完整 400 题、模型、优化器、候选库、全库嵌入和五折科学结果均保留。

## 数据集 v2 与来源审计

Kaggle 私有 Dataset **v2（base v1）** 的 **390 个文件**及全部路径／大小已实证核验，合计 **20,042,650,339 字节**；本地逐文件 SHA-256 和独立 GCS 大小／MD5 已验证，不声称 Kaggle 服务端提供了逐文件 SHA-256。

交付桥接逐项对照原 385 项开发资产：仅 11 个压缩审计文件名改为 `.gz.bin`，并重序列化 ancestry manifest 的对应路径；模型、数值推理源码、候选库和全库索引字节及角色不变。v1 被平台自动解压导致的真实库存不匹配及失败历史保留，未把 provider READY 冒充库存核验成功。

新 formal-v7-30 完成原 stock 来源／许可证及全部资产字节审计；正式包为 389 项资产。保留旧 full400 三份原始证明，同时以独立的真实 30 题证明和精确交付桥接绑定新布局，不重训、不重做 CV，也不伪称新布局重跑了完整 400 题。

## Kaggle 公开快速试机与正式评分

最后只读核验时点为 **2026-12-08T04:16:37.238164Z（北京时间12:16:37）**，不是持续监控的实时状态。按用户最新要求，后续不再轮询或等待评分。

原v1已取消；原控制器在04:13:23Z记录的`CANCEL_ACKNOWLEDGED`保持原样，未将取消记为成功。用户随后保存并正式提交同一Notebook的v2；代理没有调用第二次Save或比赛Submit。

| 最后核验项目 | 实际记录 |
| --- | --- |
| Notebook | `zgs6666/casmi26-stage5-clean-gpu-ensemble` |
| Kernel ID／版本 | 150405991／2 |
| Notebook状态 | RUNNING；未返回失败消息 |
| GPU／Internet配置 | 开启／关闭 |
| 数值代码SHA-256 | `2acd8251c83bfb9f83191c222fb4ee8b55cba6b5607ceb0100585e9a63e080c8`；与本轮prepared和v1一致 |
| 正式提交 | 59526033；04:13:53.153Z；平台说明Version2 |
| 评分状态／公开分数 | PENDING／空 |

该快照尚不构成v2 Public3 COMPLETE、3题真实GPU推理／十项格式断言已通过或官方评分已完成的证明。GPU开启是已核验的配置，不能替代实际GPU输出验收；线上LB在ledger中留空。

公开占位快速路径必须同时满足无非空`KAGGLE_IS_COMPETITION_RERUN`且当前test.parquet的精确SHA与官方公开占位文件相同，才执行3题真实推理＋397行合法格式保底。正式隐藏重跑或文件变化时，全部真实测试ID走完整五折GPU管线；不能把公开397行保底当作真实预测或隐藏全量完成。用户提交的是Notebook比赛版本，代理没有上传保底CSV作普通文件提交。

## 已披露的科学与来源边界

NP 三个视图是同一批 250 分子的反事实掩码，并非互斥比赛类别；0.17／0.50／0.33 是用户提出的权重假设。基模型训练分子可能出现在 ranker 训练特征中，另有单折 OOF 到五折生产集成的分布偏差，因此不称 strict nested 或无偏估计。质量目标和负向消融以上表实测为准，不因交付修复改写结论。

公开参考集合成员关系不等于历史 checkpoint 真实训练身份暴露；MSG ICEBERG／GLACIER 使用范围和间接 NIST CE 背景已披露，不能声称历史间接影响为零。HMDB 新增 0、未逐条获准的新外部 GNPS 新增 0。MassBank 接受池 7,013 条、可用索引谱 6,706 张，分母各自保留。

原 runtime-v2 漏 LICENSE、formal-v3/v4 的来源登记失败、CF guarded-reference 角色登记恢复、12 个 Numba 缓存保全，以及 ICEBERG 空根结构失败与 F0–3 历史复用／F4 实际补算，均由原始完整科学回传核验，失败不改写为成功；原 347 文件源码 inventory 的科学主体不变。

## AutoDL 关机证据

AutoDL在2026-12-08T03:58:40Z执行一次`/usr/bin/shutdown -h now`；命令确认收到：是。
后续客体连接不可达：是。平台电源状态与停费尚无独立证明，网关 404 不视为停费证据。

## 字节承诺

| 证据 | SHA-256 |
| --- | --- |
| 历史正式 manifest（原 full400 交付主体） | `c72e74ad190766b944e9dcac2e230e011a1c5f9fcb99f78c57672790f27cd213` |
| 本次正式 manifest | `6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1` |
| 本次归档 archive | `1c4d7b7dd1759401e2f2c3bd82ca916755fe47a1b7582e82558aeb10931e5f1e` |
| 本次归档 manifest | `6982b74fe5ca319322627a06836e111cc6aecea7fbb6ff0fc802ab6e19a78355` |
| 交付桥接 | `c2c18afa4ccf6d79b888d929fa07580368078245a4bc9bfcbcab15c14695f705` |
| 新 30 题报告 | `fa929453b74b9fae926f73f443c923892e66d6bdf4df15575cd063ee8a253ec6` |
| 新 30 题原生证明 | `db58a4737949d792280a6ed42711223e2b3be19dbfa8b83f4b9216b019f8a125` |
| 原始 CV 报告 | `341ca839491343826cb98ba3ad9be19a7af4cf99119c054c39de5446bd43a252` |
| 公开匿名 OOF | `4fe66283e84979475d3ffb7ede1f83bf5932185d185944e82d208c1d534e673c` |
| 公开 payload manifest | `c9b6ce88c48c25229defefc689c9e72b2d7ff8c2892bf88b583a074385bf2c23` |

科学表格来自已独立验证的归档和冻结渲染器；本次仅据已保存的只读快照补记Kaggle状态，没有新API调用、监控、推理或Git操作。


公开验收数据与匿名 OOF： [SHA 清单](stage5-20261207/verified-return/SHA256SUMS)、[匿名 OOF](stage5-20261207/verified-return/anonymous_oof.csv)。原始归档、桥接表和 SDK 记录保留在私有目录。


最后平台快照：[2026-12-08 12:16:37 只读核验记录](stage5-20261207/kaggle_last_verified_snapshot.json)。版本备注沿用了旧的“deployment400”文案；Dataset v2描述已更正为本次30题复核、400题仅为历史验证，实际读回仅移除了HTML注释marker，其他设置保持原样，见[元数据更正实核](stage5-20261207/dataset_v2_scope_description_correction_actual.json)。
