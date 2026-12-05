# Stage 3 训练绑定、GPU 检索与五折评测

当前用户修订范围为实际 **4,230,315** 行候选库、五个外层折共1,250分子、五折模型GPU集成部署；不继续20个有向嵌套上下文，也不重训all-clean生产模型。旧模型保留。测试fixture不是生产CV或提分证据，后续离线400分子、归档和关机须另行实测。

## 当前五折GPU协议与受控复用

固定先验对全部可用通道预先等权，不使用CV标签拟合。另报告“其他四个外层折调权→第五折”的level-2 crossfit。其他外层模型训练时可能见过报告折，因此后者是探索性结果，**不是无偏strict nested OOF，也不宣称零泄漏**。报告状态为`STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED`，两个nested完成字段均为false。

`capture_stage3_feature_snapshot.py`先捕获旧源与输入。可将该脚本和`stage3_feature_artifacts.py`平放runtime工具目录，用`--project`指向仍冻结的旧项目，不覆盖运行代码。快照逐项核验候选库/Stage2 manifest声明的载荷SHA、五折Parquet、权重/审计、观察缓存manifest、身份/图机械缓存及实际科学源码。driver外层调度可变，既有`EvaluationRunner`整个class AST和科学模块必须匹配。新GPU/融合模块SHA单独留在新context receipt。

Fold0/1的完整双contrast JSON仅在250条真实ID、原始顺序、真值注释、折/模型/数据证明及文件SHA全部核验后接收，receipt明确标记事后legacy adoption。内存中的部分Fold2不是缓存。缓存接收不重写feature字典或排序key，从而保留求和和tie约定。

```sh
python scripts/evaluate_stage3.py --manifest EVALUATION.json --output PREFLIGHT \
  --device cuda --feature-snapshot SNAPSHOT.json --context-worker fold_2 \
  --preflight-only --preparation-workers 2 --formula-workers 1 \
  --query-batch-size 32 --candidate-batch-size 512 --formula-batch-size 16
python scripts/evaluate_stage3.py --manifest EVALUATION.json --output OOF \
  --device cuda --feature-snapshot SNAPSHOT.json --context-workers 3 \
  --adopt-legacy-contexts fold_0 fold_1 --preparation-workers 2 --formula-workers 1 \
  --query-batch-size 32 --candidate-batch-size 512 --formula-batch-size 16
```

保留被快照捕获的清单字节；历史`nested`条目可留作库存，但不会被新CLI调度。每个context有独立GPU进程，CPU准备用bounded spawn池，任务只有观察白名单与分组ID，同任务Stage2只算一次供两种contrast。pending和待回填结果合计不超过2×CPU worker数，严格按查询原序交付。每进程的谱图/分子塔、分子式模型及学习分数均属于自己的验证折；只读机械缓存可以共享。

真实首批检查旧FP32单query与新batch的NN分数、分子式概率/排名和固定先验top25；未通过不发布完成receipt。proof记录实际CPU等待、GPU调度阶段walltime和进程启动起的首块耗时。融合随机权重表用GPU float64，匹配运行Python的float sum（CPython3.12+含Neumaier补偿），保留候选key/SMILES tie次序；实际入选top25并集仍经过字面官方身份核验。失败仅回收调度器持有的子进程组。

V2将原来仍串行发生在GPU父进程的分子图机械准备也移至CPU池。同任务合并两个contrast的候选，由原helper/只读机械cache生成不可变graphbytes；每个输入绑定exact SMILES、官方key、原质量、schema/helper/RDKit及内容SHA。父进程验证后只assemble tensors，正常评分与歧义回算不再执行RDKit。CPU子进程graph LRU封顶32,768，限制多进程RAM。

批量FP32可能在接近并列的纯余弦排名中产生末位差异。V2检查cosine、fingerprint与固定先验top25及26名边界，gap≤2e-5的组使用原B1/候选batch128算式及已验证bytes完整回算，不做分数四舍五入。proof分别保留raw误差/排名、触发及回算后结果；独立原始`predictor.score`仅用于首批3个真实分子的oracle核验。旧失败proof保留。

V3实测原始oracle同输入重复执行也出现1组纯cosine Top25变化，最大绝对差1.192×10⁻⁷；仅记录现象，不推断原因。V4主cosine契约明确标为`numeric_near_tie_equivalent`：仍要求分数绝对误差<1e-5，并验证全部候选顺序反转在两边的gap均≤1e-5，保留精确排名差异。FP Top25、固定先验和CF Top10仍要求精确一致。使用固定的第一轮oracle，不根据重复结果挑选参照，不重试到“碰巧通过”。V1/V2/V3失败proof分别留存。

每个通过gate的真实batch先写不可变双contrast shard，再原子更新`private_features/partials/fold_N/prefix.json`。prefix绑定完整有序ID清单hash、数据/权重/源代码与每批实际执行参数；后续8→32的batch资源变化可继续，并逐批留痕。恢复只提交prefix之后的查询，孤立未发布shard不算缓存。即使prefix达到250，`complete_context`仍为false，必须另行验证全量双JSON并发布完整receipt。

## 折训练与权重身份

`scripts/train_stage3.py --fold F` 在 `train_indices.parquet` 选定的行上训练，并再次检查全部验证身份、官方 Canonicalize 别名和相同峰谱。`--exclude-fold O` 增加一个外层验证折：新训练行是两个 Stage 1 训练清单的交集，验证结构和查询行是并集，私有 Parquet 保存在输出目录的 `training_manifest/`。所有查询输入均来自观察字段白名单，标签只用于训练监督或训练后评分。

```sh
python scripts/train_stage3.py --raw-train RAW --metadata META --cv-root CV \
  --cache OBSERVED_CACHE --output MODELS/fold_0 --fold 0
python scripts/train_stage3.py --raw-train RAW --metadata META --cv-root CV \
  --cache OBSERVED_CACHE --output MODELS/outer_0_inner_1 --fold 1 --exclude-fold 0
```

权重内部的 `training_provenance` 绑定审计文件 SHA-256、实际训练索引 SHA-256、元数据 SHA-256 和 `excluded_training_folds`。评测会重验这些绑定和训练行交集，避免将同形状的另一折权重配上正确审计。只有预训练、域微调两个阶段均完成且非 smoke 的权重可作为正式折模型。

## 原候选与扩展库

`OriginalCandidateCatalogue` 直接读取该折原始 `candidate_structures.parquet`，不把它替换为扩展库的交集。扩展对照在同一原候选集合之上加入公开库质量窗口候选。两组使用相同 Stage 2 生成器、分子式预测和评分方法；报告分别记录数据库覆盖和独立生成命中。

候选窗口只由实际 precursor/adduct/mode 观察值的多谱图质量定位产生。每个窗口中的结构由该折自己的分子塔即时编码，不跨折使用监督嵌入。指纹分数为预测概率与 Morgan/MACCS 目标位的软 Tanimoto；Stage 2 特征使用其原始排名的倒数，因此分值为零的 fallback 仍保留既有次序。分子式模型缺席时，显式删除相应融合特征。

所有数据库候选均重新解码最终输出 SMILES 的官方身份，并应用该折 Class 3 禁止键及其官方别名。独立规则生成产物保留预测身份：不能用真值黑名单筛除生成结果，否则 Class 3 得分会被人为固定为零。记录中的 `database_candidate` 和 `independently_generated` 区分这两条路径。

## 旧严格Nested协议背景（当前不执行）

仅拿“其他折 OOF 分数”调融合仍可能泄漏：其他折模型训练时见过当前报告折的监督标签。因此完整融合需要 5 个外层评分模型，以及 20 个分别排除外层与内层验证折的模型。分子式模型参与融合时也必须满足相同排除条件。

旧清单中仍保存5个外层与20个有向嵌套条目及其训练证明，旧逻辑保留供审计。当前CLI不执行这条路径，也不接受旧`--no-fusion`参数掩盖协议差异。当前输出为原候选/扩展库的Stage2、余弦、指纹、检索组合、分子式、fixed_prior与level2_crossfit消融；各组报告overall、Class1/2/3、NP250及各折MRR@25。最终排名仍用实际序列化SMILES的官方字面Canonicalize评分。

## 离线接口

`src.pipeline.stage3_evaluation.predict_molecule` 接收真实观察谱图、候选库、已加载的折模型/模型对象和固定融合权重，返回最多 25 个结构。`run_offline_inference` 从实际 `test.parquet` 的 `molecule_id` 分组重新推理，并调用已有的 10 项提交断言，记录耗时及输出文件。它不提交 Kaggle，也不将 CV 或 LB 分数写成已知值。

运行时网络隔离需由外部执行环境验证；此函数的报告默认 `network_isolation_verified: false`。离线 wheel、Python 3.13 环境和正式 400 分子耗时尚需在生产产物齐备后实测。
