# ICEBERG 作者空根的可审计修复

完整上下文采集在最后一折调用作者 `dag_data.dgl_featurize` 时真实失败：
`ValueError: need at least one array to concatenate`。已完成的前四个
Stage 5 上下文和全部模型、优化器、索引及预测缓存保留；失败不等于完整 CV 通过。

作者 ICEBERG 的 `JointModel.predict_mol` 默认先执行
`rm_stereo → inchi_from_smiles → smiles_from_inchi`，然后将结果作为
`canonical_root_smi=True` 交给 `FragmentEngine`。部分可由 RDKit 读取的结构
无法从 InChI 回读，作者函数返回空字符串；RDKit 将其读成零原子 Mol，
原作者后续图特征堆叠因而失败。

真实公开 MSG4M 第 46,779 行
`CC[N+]1(CCCC(C1)C)CCOS(=O)(=O)O` 可重现该机制：原始结构有 16 个原子，
作者往返后为空根。原 TSV SHA-256 为
`1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f`。
这是公开结构回归样本，不声称已确认它是实际 CASMI 失败请求。

修复仅在 `forward_sim_wrapper.py` 中增加 ICEBERG 的输入门禁。门禁通过原有、
未修改的 AST loader 加载 SHA 验证过的原作者 `chem_utils.py`，执行同一根转换。
事先可证明的空根、无效根或 RDKit 根净化失败返回 availability=0 及明确原因。
未知源码／依赖错误与真正的模型后端错误继续抛出。合法请求仍把原始 SMILES
传给原模型；真正支持但没有预测峰的谱仍是 availability=1 的观测零分。
`[H+]` 作为一原子合法根保留，不能用重原子数量代替该判据。

GLACIER 直接基于原始 Mol 建图，不经过 ICEBERG 的这次 InChI 往返，故不使用
该门禁。两个 tensor adapter、作者源码、三个 checkpoint、GNN/CF 权重、全库索引
和既有数值预测路径均未修改。

| 来源 | SHA-256 |
| --- | --- |
| 原 wrapper 精确快照 | `c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037` |
| 修复 wrapper | `79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1` |
| 作者 chem_utils.py | `0d269101cb1dea8f05db5a1732e528c498b31469772e8cab579381c1eb96dd18` |
| 原 ICEBERG tensor adapter | `7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353` |
| 原 GLACIER tensor adapter／author loader | `f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716` |

原 wrapper 的逐字节快照见
[stage5_forward_sim_wrapper_before_root_guard.py](source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py)。

原数值 model fingerprint 未包含 wrapper SHA。此次不把输入不可定义域的修复伪装为
模型权重更新，也不能利用这一绑定覆盖缺口宣称旧上下文由新 wrapper 执行。
新的恢复证明必须记录旧／新 wrapper SHA、合法输入的原路径数值兼容性、
原有上下文及其原始 producer receipt SHA；四份旧 producer receipt 不得重写。
新的 simulator provenance 另含实际 wrapper SHA 和门禁 policy。

控制端专项实际 **19 passed、0 skipped、2.94 秒**，包含真实作者／RDKit 公开反例、
合法根对照、混合 batch 覆盖、后端异常传播、GLACIER 路径不变、旧／新 fingerprint
一致性。该测试不声称执行了新 AutoDL CUDA 对比、完整 CV、400 题、Kaggle 或评分；
这些必须由随后真实执行回执确认。
