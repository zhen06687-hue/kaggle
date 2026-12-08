<!-- STAGE6B_CURRENT_STATUS_BEGIN -->
# 当前状态：Stage 6B v2 已启动，监控停止，用户手动提交

报告更新：**2026-12-08 20:42（Asia/Shanghai）**。新私有 Notebook **`zgs6666/casmi26-slot1-0531-plus-ours-fusion`，kernel 150486004／v2** 已于北京时间 **20:37:19 SAVE_ACCEPTED**；最后一次只读核验 **20:39:57 为 RUNNING**，T4 x2、断网、私有配置已核验。**只停止本地监控，Kaggle v2 保持运行，由用户在 COMPLETE 和真实验收通过后手动 Submit；代理不会自动提交。当前没有完整 400 题／十项断言／非零差异通过证明、新比赛提交、CV 或 LB。**

最新用户将时限调整为平台 **540 分钟（32,400 秒）**、内部 **525 分钟（31,500 秒，8.75 小时）**，替代旧 60／180 分钟；仅改时间策略，8 份科学文件、全部非策略 Notebook 代码单元逐字不变，只有第 0／44 单元变化。原 0.531 Notebook 保持；64 项针对时间策略测试通过（3.81 秒），不是 GPU 或 400 题成绩。

v1 的真实历史仍保留：平台 60 分钟时限停止（CANCEL_ACKNOWLEDGED），只回传观察谱、缺八项产物且无 CSV，因此没有提交。AutoDL 已实际通过 12 题／41 谱诊断（300 NN／299 CF，纯打分13.460377秒、完整15.736673秒）及远端276项测试、519 Python＋3 Notebook AST。回传核验后曾授权发送一次关机请求，WS及三次入口断连，但无命令退出 ACK 或平台电源／计费独立证明，不冒称停费。

用户已跳过本轮 NP250 重算，固定先验与全部算法保持。本次代码与报告按最后核验快照交付，后续提交和评分另补。见 [最新报告](reports/stage6B_slot1_fusion_report.md)、[v2 启动／手动交接证据](reports/stage6b-20261208/kaggle_v2_timeout_only_launch_actual_summary.json) 及 [v1／AutoDL 历史证据](reports/stage6b-20261208/autodl_diagnostic_and_launch_actual_summary.json)。以下为上一阶段历史快照，不代表当前状态。
<!-- STAGE6B_CURRENT_STATUS_END -->

---

<!-- STAGE5_CURRENT_STATUS_BEGIN -->
# 当前状态：Stage 5 已提交59526033；最后核验为RUNNING／PENDING

**最后核验：2026-12-08 12:16:37（Asia/Shanghai；04:16:37Z）**。按用户最新要求停止后续监控，本次交付不等待评分；以下平台状态仅代表该时点。

**本轮已验收**：五折检索模型各续训 3 epochs，共15,282 optimizer steps；4,236,694 个混合来源结构的五套独立 FP16 索引已在 CUDA/BF16 下刷新，实际572.835秒。保留原权重、优化器和缓存。没有加载 DreaMS/MIST 预训练 checkpoint。

完整五折 CV 已实际成功，覆盖1,250个唯一分子／NP250／2,000个视图；20个外折树模型目录与两棵生产树已生成。生产者报告中，预设50/50树融合 Expanded MRR@25 **0.346798**，NP三个反事实视图 **0.759818／0.871127／0.205747**；用户假设权重0.17/0.50/0.33加权值为**0.632629**。这些视图不是互斥真实类别，CV不是strict nested或无偏估计。匿名OOF的控制端独立算术与公开预训练参考组交叉复核已实际完成。**NP2 cosine 0.072161、fingerprint 0.048447未达到目标；融合NP1未超过Stage2单通道0.919951。**

**历史AutoDL原生Python3.13/CUDA断网400题已实际完成**：400真实预测、0保底、10项断言全部通过、每题25候选。应用计时**1,501.834秒（25分01.834秒）**，含77.334秒冷加载。采用AutoDL20个CPU worker；这是AutoDL实测，不能当作Kaggle4核/T4的耗时证明。Kaggle公开试机的代码策略为仅3题真实推理＋397行合法保底；正式隐藏重跑分支对全部题目执行完整管线，不运行额外公开400题benchmark。此处不声称v2已执行完成。

LICENSE补充已按原Git字节独立验收。来源登记中的三项遗漏与CF辅助引用分类已纠正，原347件冻结源码、385项已测资产、模型和结果保持不变。完整预检实际核验388项资产，原独立审计全部字节SHA通过；正式阶段`stage5-r8-formal-close-v5`两步均实际SUCCEEDED/0。**该历史正式manifest SHA为`c72e74ad190766b944e9dcac2e230e011a1c5f9fcb99f78c57672790f27cd213`，389项资产／20,042,549,075字节。**此前缺法律文件、来源分类、预检脚本包装及额外Numba缓存引发的真实失败记录均保留。12个额外Numba缓存共534,849字节已完整保全到包外，未删除证据。

390个文件／20,042,650,167字节已全部实际上传并逐件GCS校验。发布请求曾HTTP499，控制端随后独立确认私有Dataset v1为READY／390文件；但Kaggle自动解压了10个ancestry pool及1个MassBank ledger的`.gz`，实际路径和总字节变为20,628,460,328，严格库存验收因此正确失败。其余379项路径与大小均匹配，模型与索引未变，**平台READY不等于本项目交付验收通过**。原两次失败保留，无重复Create。

按用户最新要求，本次仅做**30题部署复核**，没有重复跑满400题。重复400题任务已实际取消／退出143，独立断网子进程也已停止，现场与既有结果保留。新30题实际全部通过：30题／90谱图、0保底、10项断言、原生断网保护、五个CF模型各30次成功且0失败；完整新进程墙钟**219.259秒（3分39.259秒）**，应用217.919秒，其中冷加载80.423秒、推理循环136.352秒。此小样本不构成新的完整400题或Kaggle T4计时证明。

`.gz.bin`新交付包已完成严格路径／字节桥接及原来源审计；模型、推理源码、索引和CV不变。当前正式阶段`stage5-r8-formal-close-v7-30`两步实际SUCCEEDED/0，正式manifest为`6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1`，389项资产／20,042,549,203字节；旧400题证明仍保持旧subject，新30题证据独立绑定新包。

**私有Dataset v2已真实READY／390项路径与大小验收通过，共20,042,650,339字节。** 376项既有上传对象（19,862,197,695字节）经实际GCS复核复用；14项改名文件及关联清单（180,452,644字节）实际新上传。源文件SHA与GCS大小／MD5均已验证，未声称平台提供了独立SHA证明。首次v2准备因两个合法空源码文件省略原生请求中的长度0字段而中止，未执行Version写入；最小兼容修复后的r2仅创建一次v2，旧失败及99项部分复用记录保留。

最终私有归档已实际回传并独立验收：2,120,066字节，SHA `1c4d7b7dd1759401e2f2c3bd82ca916755fe47a1b7582e82558aeb10931e5f1e`。旧400题科学证据、新30题、新正式包、v2库存及匿名OOF算术／参考组复核分别绑定，状态为`VERIFIED_STAGE5_RETURN_READY_FOR_ROOT`。[公开验收数据](reports/stage5-20261207/verified-return/verified_public_payload_receipt.json)仅含匿名OOF和聚合报告；原始归档及SDK记录留在私有目录。

**AutoDL于2026-12-08T03:58:40Z按用户授权执行一次关机命令，命令回执成功、随后三次入口探测均断开。** 没有平台电源／停费API证明，相关字段保持未验证，404不作停费证据。

**Kaggle最后已核验状态**：原v1已取消，原控制器保留`CANCEL_ACKNOWLEDGED`（04:13:23Z），未改写其终态。用户随后保存并正式提交同一Notebook的v2；最后只读API快照确认kernel **150405991／version2／RUNNING**，GPU配置为开启、Internet关闭，数值代码SHA为`2acd8251c83bfb9f83191c222fb4ee8b55cba6b5607ceb0100585e9a63e080c8`，与本轮已准备源码及v1相同。正式比赛提交 **59526033**（04:13:53Z，平台说明Version2）已受理，最后状态 **PENDING／分数为空**。v2保存与提交由用户完成；代理仅只读核验，未追加Save或Submit。

截至该快照，**尚无v2 Public3 COMPLETE／3题真实GPU输出与十项断言的独立验收，也无本轮已完成官方评分**；开启GPU配置不等于已证明GPU推理完成。代码保持公开占位3题真实推理＋397行格式保底、正式隐藏重跑全量推理的分支设计。本次按用户要求停止轮询并交付代码／现有报告，不据此推断后续平台状态；Stage5 ledger的线上LB留空。

旧向量约4.03GiB和旧分片约12.19GiB已保全；原390分片全SHA与独立抽查范围分别披露。最新综合本地回归604 passed／7 skipped／18 subtests，后续部署契约测试另计，不混成同一次全量测试。实际远端证据与本地夹具测试分开验收。

使用主办允许的作者MSG ICEBERG/GLACIER；历史CE标签的间接NIST背景已披露，不能宣称任何历史间接影响为零。未新增授权未闭合的HMDB或无逐条白名单的新外部GNPS。T4全400题≤45分钟仍未实测。历史Stage4官方LB0.215仅作对照，定时自动任务仍暂停。

见[实际报告](reports/stage5_clean_report.md)、[训练摘要](reports/stage5-20261207/training_actual_summary.md)、[本地测试摘要](reports/stage5-20261207/local_tests_actual_summary.json)和[来源说明](COMPLIANCE_AUDIT.md)。
<!-- STAGE5_CURRENT_STATUS_END -->

---

# 历史快照：Stage 4 官方COMPLETE，LB0.215

更新核对：**2026-12-07 18:38（Asia/Shanghai）**。正式库为**4,230,315个混合来源结构**；训练、索引、真实CV、AutoDL400题与归档、Dataset v1 READY均已完成，用户确认AutoDL关机。Kaggle v2实际三题GPU试机与400行格式验收通过；正式提交**59483535**已由**Kaggle GetSubmission API**实核为**COMPLETE／LB0.215**。隐藏预测和真实推理耗时未在控制端独立下载验收，Git状态另行核对。

**Kaggle v2三题试机已实际COMPLETE**：旧v1取消已获API确认。新v2只实际Save一次，沿用同一Notebook ID `150187576`；标题变更后的当前引用为`zgs6666/casmi26-stage4-public3-hidden-full-gpu`，旧引用保留为历史，引用迁移没有重复Save。平台于2026-12-07T07:48:55Z（北京时间15:48:55）实际返回COMPLETE。Notebook日志总耗时301.360883016秒（约5分01秒）；push后338.094秒是包含轮询的控制端观测时长，不等于精确执行耗时。

实际环境为Python3.13.16、保留系统CUDA Torch；检测到两张Tesla T4，CUDA设备0／1探测通过。设备枚举不证明预测器同时使用两张卡。公开占位试机已真实完成3个分子的完整模型管线，其余397行是明确格式保底；完整400行CSV的十项格式断言和真实3题子表的十项格式断言均经独立复核实际通过。397行保底不是模型真实预测，也不构成隐藏400题推理完成。

按这3题的实际计时线性外推，400题估计11,091.940897170秒（约3.081小时），低于9小时上限；这只是小样本估算，不能声称Kaggle全400题已完成或达到25／30分钟。隐藏重跑分支设计为对全部真实测试分子完整推理，不使用公开保底；平台现已完成官方评分，但控制端未独立下载隐藏输出或核验其真实推理耗时，不能将上述3题外推当作实际400题计时。

**官方评分已COMPLETE，LB0.215**：正式控制器实际完成paced Dataset复核128次、失败0，进入`VERIFIED_PUBLIC3`；提交前复核64次、失败0。唯一一次官方比赛代码提交API于2026-12-07T08:18:04.327572Z（北京时间16:18:04.327572）接受精确Notebook v2，提交编号为**59483535**。监控于09:45:53Z（北京时间17:45:53）观测到COMPLETE／public_score=0.215，正式ledger于10:38:23Z（北京时间18:38:23）再次以**Kaggle GetSubmission API**复核相同结果；分数来源是实际平台API，并非用户估测。

受理提交至首次分数观测为5,269.280011秒，其中包含平台排队及约50秒轮询，不能当作隐藏400题真实推理耗时。公开Notebook试机仍为301.360883016秒；控制端没有独立下载隐藏400题的预测／日志并复核其输出或墙钟。此前一次HTTP429已恢复，没有再次Save或重复正式提交。

**AutoDL全400题通过／归档回传已核验**：`offline-full400-v10`与`archive-run-v10`均真实SUCCEEDED/0，v9的CV／bundle没有重跑。guard为`ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED`，真实400题推理与全部十项断言均通过；外部守卫覆盖的完整新进程墙钟468.931939777秒（约7分49秒），应用467.605581671秒，400／400题、CUDA实际评分已核验、fallback为0，实际under30门禁通过。

这是同一Source12／bundle9、20个CPU worker、机械／图缓存复用下的结果；NN与CF使用新的随机缓存命名空间重新执行GPU评分，不能称为完全冷启动化学benchmark。该AutoDL耗时不代替Kaggle 4 worker／T4上的全400题与25分钟目标，后者仍待真实运行。13个pyc原字节共468,566字节及7个空目录已保全移出，恢复精确源树，62个已知bundle硬链的postpublish严格核验通过，冻结158文件源码未改。

控制端collector已真实exit0并达到READY，242项证据、115份原始日志及全部五份NN正式训练报告已核验；公开归档SHA为`e5f4d9973d4d2eee4ffbe8b76bee4b8704c640649e8349cdc2310f409314cca5`。Kaggle私有Dataset v1已实际READY，123个文件、19,141,636,013字节（约19.14 GB）；此前10／123上传快照已被完成状态取代。用户已确认本轮AutoDL关机；此处依据用户确认，不以网关404或连接断开代替平台停费证据。Dataset READY不等于Notebook过检、正式比赛提交或隐藏评分完成；Kaggle v2三题试机及正式控制器复核均已通过，比赛提交59483535已由GetSubmission API核实COMPLETE／LB0.215；Git推送状态另行核对。见 [V10真实400题摘要](reports/stage4-20261205/v10_actual_native400_summary.json)。

**当前Source12／v9实际终态**：`evaluate-five-fold-v9`与`release-bundle-v9`均真实SUCCEEDED/0。评测从UTC 01:51:07至02:14:39（北京时间09:51:07至10:14:39），任务墙钟约23分32.68秒，bundle约40秒；评测summary自身计时1,388.154秒（约23分08秒），口径不同，分别保留。完整12方法的24,000行匿名OOF的rank／RR及聚合已由独立评测校验器重算核对，符合first-hit@25数学语义；本次未重新调用外部官方v14函数对全SMILES解码再评分。覆盖：1,250个唯一分子、250个NP、2,000个查询视图、20个context。每折Expanded 250个和同50个NP的三种掩码视图均完整，全部context的实际文件／feature SHA及当前Source12绑定通过；每题候选不超过150、MetFrag不超过80，同折持出与无truth注入核对通过。

**历史v9 native400失败**：`offline-full400-v9`于02:24:21Z（北京时间10:24:21）真实FAILED/1，`archive-run-v9`于02:24:31Z真实BLOCKED/78。失败guard实际报告`GUARD_OR_INFERENCE_FAILED`、`OSError`、child exit1，未给出errno或具体原因；任务从02:15:39Z至02:24:21Z约8分42秒，没有完整400题执行／十项断言通过证明。该次OSError根因仍未知，不能将容量风险或释放容量后的重试成功写成已证实disk full，也不能先归因于GPU。旧FAILED/1与BLOCKED/78终态保留；随后v10完整400题与归档回传已通过，用户已确认本轮AutoDL关机，见页首；Kaggle和Git仍待完成。

**历史容量保全与v10准备**：已将旧Stage3索引的Fold 0／1／2三个唯一实体共6,497,764,224字节（约6.052 GiB）保全迁移，每折两处原hardlink别名改为可读symlink；旧manifest全SHA、迁移目标及别名回读一致。另保全CSV 576,924,886字节，本轮合计7,074,689,110字节。独立核对数据盘可用7,222,984,704字节（约6.727 GiB）、根盘可用10,372,984,832字节；当前Stage4源码、模型、索引和缓存未动。私有最终回执SHA为`02b59489c449d2e80e6627bd01d6cfff52fd12f1c4a94fc8d85ef35ca72284fb`。旧Stage3的严格no-symlink消费者未来如需运行，应先恢复regular文件；本轮Source12消费者无影响。释放容量不等于确认或解决本次OSError根因。该核对时v10尚为native400＋archive本地计划；随后已实际运行并成功，见页首。本次没有重跑已成功的v9 CV／bundle。

**评测方法限制**：五个LightGBM折模型均以其他四折的1,000个Expanded OOF查询训练300轮；NP掩码视图只用于评测，没有重复计作训练组。部署LightGBM以五折1,250个Expanded查询训练300轮，并非额外神经网络重训。该评测为探索性level-2 crossfit：排序器排除了本折标签，但其他外折基模型可能训练过本折分子，故不是strict nested或无偏零泄漏CV，不能据其高分推断线上LB达到0.45。

| 方法 | Expanded MRR@25 | NP类1 | NP类2 | NP类3 | 用户假设加权NP |
| --- | ---: | ---: | ---: | ---: | ---: |
| stage2_continuous | 0.20333577 | 0.91860769 | 0.16985314 | 0.13550317 | 0.28580592 |
| fixed_untrained_prior | 0.22568256 | 0.92118095 | 0.18431771 | 0.01130037 | 0.25248874 |
| cosine_only | 0.27024331 | 0.07967711 | 0.07871474 | 0.03151058 | 0.06330097 |
| fingerprint_only | 0.04567468 | 0.04948639 | 0.04704255 | 0.02343351 | 0.03966702 |
| fp_logodds_only | 0.04638941 | 0.07159578 | 0.07003673 | 0.03075067 | 0.05733737 |
| formula_only | 0.04527081 | 0.08727917 | 0.07416888 | 0.02326031 | 0.05959780 |
| metfrag_only | 0.29379636 | 0.21542341 | 0.18784271 | 0.03374552 | 0.14167936 |
| lgbm_exploratory | 0.59223079 | 0.94055397 | 0.44501593 | 0.08622621 | 0.41085679 |

**未达到的质量目标明确保留**：纯指纹Expanded MRR@25为0.04567468，低于0.15目标；探索性融合的NP类3为0.08622621，低于同次评测Stage2对照的0.13550317。其他视图的改善不能覆盖这一退步。NP加权采用用户提出的0.17／0.50／0.33分布假设，0.41085679是本次加权CV指标，不是Kaggle分数；Stage4线上LB已实测0.215，未达到0.45目标。Stage2提交59318980的LB0.167、Stage3提交59369065的LB0.171继续作为实际历史记录。AutoDL完整400题已实际7分49秒通过；Kaggle CPU4／T4的全400题和25分钟目标尚待验收，不能用CV墙钟或102行专项reader测试替代。

完整12方法／四视图指标、召回率、20个context计数及来源SHA见 [V9真实CV摘要](reports/stage4-20261205/v9_actual_cv_summary.json)。

**v7／v8失败与缓存复用历史**：v7因规范属性修正实际FAILED/1、下游BLOCKED/78，原Fold 0／1的8个完整context／500个唯一分子结果保留。v8约40秒后因旧whole-context binding不匹配真实失败。v9只改配置为`contexts={}`，不采用旧whole-context；复用Source11纯CF／NN／化学／图缓存，全部20个context按当前Source12重新聚合。首折4个context于09:55:40完成；09:57回传核对实际20worker、600／600任务完成0失败，旧NN命中415,475对、18对新增GPU评分、CF命中250。旧whole-context采用false，不将缓存原producer冒充当前CPU执行。所有已完成10模型、5索引、权重／优化器及source4／5／9训练来源不变；当前源码／属性wrapper／CPU20／全400题新推理／整体小于1,800秒门禁均未放宽。

**Source12规范属性修正已实际验证**：全库4,230,315行／523,060种分子式已完成分子式质量审计，分子式解析失败0，发现102行旧质量错误；仅对这102行进一步重新解析SMILES，解析失败0，其中76行BaseDB普通指纹及NP分数与规范结构不一致。不能把102行的SMILES／指纹审计写成全库重新解析。模型原生机械路径对102行的指纹及图结构均与原索引完全相同，因此保留全部模型指纹和五份向量，未执行GPU forward或重新编码。新的属性overlay校正质量、NP分数及受影响的61个NP种子排名，训练权重／优化器和原模型来源保持不变。6个修正后质量低于旧140 Da下界，最小131.094628656 Da；保留全库行数，不能再声称全库均在140～1200 Da。

102行专项真实reader检查已通过：修正质量检索、自身零ppm命中、mask与新RDKit质量均核对，510份逐折向量与原表一致；实际完整SHA读取13,595,403,161字节。此检查未执行400题谱图推理，也不证明完整CV、吞吐或线上提分。公开仅投影计数和SHA，见 [规范属性修正报告](reports/stage4-20261205/canonical_correction_report.json)。

**Source12验证范围**：稳定158文件运行时树的完整回归为2,372 passed／33 skipped／1个旧fixture失败（191.78秒）；补齐该fixture缺失的`rdkit_version`后，单个真实spawn测试另行通过（4.63秒），另有18项catalogue针对测试通过（2.44秒）。这些是不同范围的运行，不能合称一次完整套件零失败。Source12源码归档SHA为`dacadf07fa2c2dc3396a4b67837ac16691fb5422a9bda9181ee8339abc8a337e`，158文件；原训练的source4／5／9来源没有改写为Source12。

**NN 已完成5/5折：第0～4折分别为13,599、13,602、13,611、13,593、13,611步，合计68,016步；每折均完成全部6个主训练epoch和3个领域精调epoch，真实进程exit0。** 五折的终态、完整覆盖、权重与审计SHA已独立核对。第4折250个持出分子的指纹诊断AP为0.60828304→0.66517705；五折各自前后诊断均改善，不等于正式检索CV或线上提分。GPU新索引任务已实际SUCCEEDED/exit0：4,230,315个结构全部完成65个分片与五份最终数组，producer全SHA与绑定验证完成、65个临时分片已清理；终态元数据已核对，此次控制端查询未重新读取全部向量做独立SHA。**CF现完成5/5：第0～4折均实际完成5轮、19,695步，合计98,475步，正式终态、eligible覆盖及权重／审计全SHA均已独立核验。** 第三折从14,000步检查点真实续训，其elapsed仅覆盖恢复段；最后一折覆盖252,052个eligible分子，全五轮呈现1,260,260次。全部10模型、5份新索引及原优化器／缓存继续保留，训练的source4／5／9来源保持原样。先前满batch冒烟的OOM与后续通过记录均保留。

**历史v7真实冷缓存预检**：两组均覆盖24个查询（其中6个NP），掩码由完整250个NP构建，均有真实CUDA打分证据。实际初始化worker分别为4／20，每组任务60／60完成、失败0。特征构建用时分别为90.3763536秒和58.1121527秒，20-worker在该小样本上的实测加速约**1.555倍**；这是特征阶段计时，不是完整400题或全链路加速比。两种worker配置在4个对应视图的候选完全一致，459,900个数值比较的最大差异为6.8787863583e-7，小于1e-5容差；不将容差一致写成逐位相同。worker初始化数也不代表所有CPU核心持续满载。

**历史Source10预检失败与Source11修复（07:54）**：原4-worker开发预检约33秒后因单折入口的全局NP掩码人口检查真实FAILED/1，未进入CPU化学或GPU打分；原20-worker任务因依赖BLOCKED/78。当时两预检及四个主tail均无所属活进程，旧四个主tail的spec／launch intent未落盘。18个原始证据叶已私有回传核验，归档698,204字节、SHA为`2660a42fe901c1d0feccc8581f30525f3cc135504a732e9ca99ed4c76dfb3e95`。Source11仅修复开发入口：以完整250个NP建立全局mask，再选24个开发查询，summary显式标记development，正式五折1,250／NP250守卫保持严格。55项针对回归通过（15.94秒），独立只读复核通过。见 [历史预检失败与Source11修复记录](reports/stage4-20261205/source11_development_preflight_fix.json)；其本地准备状态已由页首实际运行状态更新。

历史Source11归档SHA为`979dade0c3b94dbba8492a0cd3bef4019de294321389a0e537556281a0ebd9c9`，654,403字节、157个源文件；其v7链已失败，不再作为当前运行链。6个继承成功任务未重复启动。正式评测人口仍为1,250个唯一分子／2,000个查询视图，后续仍须全400题断网验证及归档。先前Kaggle只读额度约29.5679小时仅为历史快照，未作预留；当时尚无本轮Stage4 Dataset／Notebook完成或提交证明；Dataset当前READY见页首。

**历史v6切换与实现基础**：旧`evaluate-five-fold-v5`于12月7日06:23:35（UTC 12月6日22:23:35）真实CANCELLED/143，三个等待的bundle／native400／archive任务真实BLOCKED/78，未伪造成功或恢复旧队列；原始退休证据已私有回传。source10共157个文件，源码归档SHA为`05c2fdf93087a9bb9378e14e6c4c83b47c2631c89d1403b696a4cfc58baa120c`。实现了AutoDL 20／Kaggle 4个spawn CPU worker、跨视图机械结果与同模型NN／CF查询打分共享、Top-80并集机械断键复用；虚拟生成使用每次扩展最多8母核、64次轮转反应的新确定性工作量策略，不将其称为与旧2秒deadline完全相同的候选过程。独立科学代码复核完成，实际吞吐、CPU/GPU利用、CV和完整400题仍待验证。

**历史v6验证范围**：首次全量公开回归为2,253 passed／33 skipped／18个旧archive fixture失败（186.49秒）；仅修复该测试fixture后，该文件48 passed（17.64秒），含5个新的门禁反例，运行时源码未因此变更。这是两次不同范围的验证，尚未重跑第二次完整套件。见 [v6回归范围记录](reports/stage4-20261205/full_regression_after_parallel_v6.json)。20个context共2,000个查询视图对应1,250个唯一分子；仅按计数去重，理论减少37.5%，不能当作整条管线75%或15倍加速证明，旧CF／LRU既有复用也不重复计为新增收益。质量目标、25／30分钟及CPU/GPU利用率目标均待真实执行。

**以下05:42及更早记录为历史快照；旧运行状态和耗时预估以页首Source12／v9运行状态取代。**

**连接状态（22:45核对）**：最后成功观测为22:36:50，第三折CF真实13,900/19,695步（约71%），完成3/5个epoch，当时GPU利用率100%；前两折正式完成状态不变。随后只读监控连续连接失败，两个已配置Jupyter入口均实际HTTP404，SSH也未连接成功。控制端未发出本阶段关机命令，未改动、重启或标记远端训练任务。连接故障不能证明训练已停止或平台停费；当前训练是否继续推进尚未核实。恢复连接并确认无新故障的前提下，按正常实测速率剩余CF约5小时，验证、归档和Kaggle收尾暂留3～8小时，平台排队与评分另计；完整Stage4管线耗时尚未实测。

**重启恢复（12月7日00:55核对）**：6008认证接口及终端通道已恢复。第三折正式检查点为14,000步；CPU独立复核完整模型／AdamW、CPU随机状态及CUDA随机状态结构、三轮完整eligible覆盖、训练来源、配置及只读共享候选池全部通过，未声称在CPU上执行CUDA随机状态恢复。原计划、科学源码及已完成任务保持不变；原运行记录、启动意图、日志已在恢复前作不可覆盖SHA快照，并以原七个spec重入监督进程，未伪造旧退出码。新任务于00:49:44启动，00:55:42实际保存到14,600步，GPU利用率100%；未完成分子式仍为第三至第五折，正式Stage4 CV、完整400题、归档和Kaggle提交仍待完成。快照35叶、35,598字节已私有回传并全SHA核对。

**对照提示词的未验证项**：指纹单通道MRR>0.15、线上LB>0.45和完整400题<25分钟尚无实际证据；E180-only纯合成降权缺少明确合成注释，不能将MassSpecGym来源等同合成。实际NP种子为447,771个，虚拟扩展受规则、候选和时间预算限制，不声称覆盖4,500万结构。

**CF第三折完成（01:30核对）**：真实SUCCEEDED/exit0、19,695步、全5个eligible epoch，权重／审计SHA与完整覆盖已独立核验，CF现完成3/5。真实最终报告`resumed_from_step=14000`，恢复后增加5,695步；训练elapsed为2,159.233513秒（约35分59秒），只覆盖恢复段，不代表整折总耗时。252,059个eligible分子共呈现1,260,295次，审计272,154个中20,095个因独立候选未覆盖或构样状态未训练，未注入truth。第四折已自动启动，第五折及后续评测仍待执行。剩余两折暂估约4小时；完整收尾暂估7～12小时，平台排队与评分另计。

**CF第四折完成（03:36核对）**：真实SUCCEEDED/exit0、19,695步、全5个eligible epoch，权重／审计SHA与覆盖独立核验通过。252,057个eligible分子全五轮呈现1,260,285次；独立未覆盖或构样状态未训练20,097个，没有truth注入。完整训练循环7,471.664470秒（约2小时4分32秒）；CF现完成4/5，最后一折已自动启动。剩余训练暂估约2小时，完整收尾暂估5～10小时，平台排队与评分另计。

**CF第五折完成／评测启动（05:42核对）**：最后一折真实SUCCEEDED/exit0、19,695步、全5个eligible epoch，独立收集器已核对完整覆盖及权重／审计SHA。252,052个eligible分子呈现1,260,260次；272,154个审计分子中20,102个因独立候选未覆盖或构样状态未训练，未注入truth。训练循环7,349.714875秒（约2小时2分30秒），不含初始化；正式优化器`resumed_from_step=0`，仍按计划从同折Stage3权重初始化。证明见 [CF第五折正式训练摘要](reports/stage4-20261205/cf4_actual_completed_training.json)。五折NN＋五折CF全部正式完成；`evaluate-five-fold-v5`于2026-12-07 05:39:43.807494启动，无重复启动或额外生产模型重训。正式CV、NP三类掩码、LightGBM及后续400题、归档和Kaggle流程尚待实际完成；评测耗时需根据完整context的真实进展更新，不能由训练速度外推。

新目录推理的旧权重执行测试通过：已知库内候选的 RDKit/GNN 重算次数为0，FP16 索引与动态 FP32 GNN 的48对比较在预定数值容差内。该测试仅用3个查询、每题256候选，**不证明完整 Stage 4 管线的400题时限或质量目标已达成**。

CF预检确认，旧五折样本SQLite已在上一阶段清理；旧权重、优化器及约11GB共享分子式候选缓存完整保留。五折轻量同折监督索引已实际准备完成（5/5），独立五折校验已实际通过（exit0）；保留真实预检失败和撤队状态，NN训练未中断。实际NP种子并集为447,771个。五折及生产ppm校准和全库新索引已完成，正式Stage4 CV与400题验证仍未完成。来源特征现已修正并绑定v2协议：训练成员标记由当前折真实NN训练身份与允许参考身份生成，原始训练来源位仅用于审计。

分子式容量检查v4在GPU模型分配前因路径类型错误实际exit1，下游9任务按依赖BLOCKED78，未启动CF正式训练。调用已最小修复为`sha256_file(Path(__file__))`，完整回归2,202通过、2项本地CUDA检查跳过。修复版sourcev9/phasev5的真实GPU压力测试现已exit0：batch64、BF16、最重64分子池执行2个优化器步骤，峰值分配约25.8GiB、保留约29.8GiB。13.175秒的优化器循环包含两次单批epoch末和最终共3次状态保存及首次优化器初始化，不能用两步平均时间外推正式五折训练。CF正式完成现为5/5，前两折完整训练循环分别7,231.586秒和7,445.325秒，第四、第五折分别为7,471.664秒和7,349.715秒；第三折恢复段为2,159.234秒，不能当作整折总耗时。原v5评测当时自动启动，之后的退休与v6准备见页首。旧失败记录未改。NN、CF训练核心与原科学缓存均保留。

Stage 3 正式提交 **59369065** 现已实际 **COMPLETE、LB0.171**，已核对官方 API 并补记实验表；以下旧历史中“待评分/PENDING”描述已被本次核对取代。Stage 2 提交59318980的LB0.167保留为历史对照。

见 [Stage 4 执行报告](reports/stage4_retrieval_report.md)、[基线核对](reports/stage4-20261205/baseline_audit.json)、[NN满批冒烟](reports/stage4-20261205/retriever_gpu_smoke.json)、[库内索引执行测试](reports/stage4-20261205/catalog_gpu_runtime_smoke.json)。定时任务保持暂停；本轮计算及回传核验已完成，AutoDL关机已由用户确认。Kaggle v2三题试机、正式提交和官方评分已完成，实际LB0.215；隐藏推理输出与耗时没有控制端独立下载验收，连接断开不视为平台停费证明。

---

# 历史快照：Stage 3 提交时状态，当时线上评分待定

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
