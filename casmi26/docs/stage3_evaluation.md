# Stage 3 训练绑定、检索对照与 Nested OOF

这些接口提供实际训练、候选打分和评测路径；测试中的小型合成数据不构成生产 CV 或提分证据。完整运行需要真实五折权重、Stage 1 数据、Stage 2 索引及合规候选库。`STAGE3_NESTED_OOF_EVALUATED` 只说明评测已执行，不等于离线发布、Python 3.13 验证或停机验收完成。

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

## 严格 Nested OOF 融合

仅拿“其他折 OOF 分数”调融合仍可能泄漏：其他折模型训练时见过当前报告折的监督标签。因此完整融合需要 5 个外层评分模型，以及 20 个分别排除外层与内层验证折的模型。分子式模型参与融合时也必须满足相同排除条件。

`scripts/evaluate_stage3.py --example` 打印 JSON 清单格式。`folds` 提供 5 个评分模型；`nested` 提供全部 20 个 `outer_fold`/`query_fold` 组合。每个条目提供 `checkpoint`、`training_audit`；嵌套条目还提供实际 `train_indices`。可选 `formula_checkpoint`、`formula_training_audit`、`formula_train_indices` 指定独立分子式权重和审计。相对路径按清单文件所在目录解析。

```sh
python scripts/evaluate_stage3.py --manifest EVALUATION.json \
  --output /root/autodl-tmp/casmi26/stage3_oof --device cuda
```

`--features-only` 可在权重齐备的折上准备私有特征，不输出 CV 完成状态。`--no-fusion` 明确只执行无融合的五折消融，不宣称 Nested OOF 已完成。缺失正式评分折、内层模型、真实训练审计、1250 个独立验证身份、每折 250 个分子或 250 个 NP 样本时，完整评测会报错。

输出包含原候选/扩展库两组的 Stage 2、余弦、指纹、检索组合和 Nested OOF 融合消融；可用时还包含分子式消融。每组报告 overall、Class 1/2/3、NP 子集、各折 MRR@25，以及覆盖诊断和仅供调参的内层目标值。最终排名采用实际序列化 SMILES 的官方字面 Canonicalize 评分；无效/重复字符串的位置不会被压缩。

## 离线接口

`src.pipeline.stage3_evaluation.predict_molecule` 接收真实观察谱图、候选库、已加载的折模型/模型对象和固定融合权重，返回最多 25 个结构。`run_offline_inference` 从实际 `test.parquet` 的 `molecule_id` 分组重新推理，并调用已有的 10 项提交断言，记录耗时及输出文件。它不提交 Kaggle，也不将 CV 或 LB 分数写成已知值。

运行时网络隔离需由外部执行环境验证；此函数的报告默认 `network_isolation_verified: false`。离线 wheel、Python 3.13 环境和正式 400 分子耗时尚需在生产产物齐备后实测。
