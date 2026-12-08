# Cell 31/32 嵌入资产静态审计

审计对象为已拉取的 `baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb` Version 2，源文件 SHA-256 为 `ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a`。以下 cell 编号为 notebook JSON 的 **0-based** 索引。本审计仅用 AST 提取字面量、Base85 解码及 LZMA 解压，并校验原代码声明的 SHA；未执行 notebook 或模型，未调用外部 API。

## Cell 31 实际载荷

Cell 31 把以下五个资产写入 `/kaggle/working/_v66ag_public_analog_input`。解压总量为 **1,097,601 字节**。

| 文件 | 解压字节 | SHA-256 |
| --- | ---: | --- |
| `analog_core.py` | 11,167 | `1bdd246a392f3eaa0f4d63b9f68201ae21e53fa5202b25d480540506a9adf7db` |
| `analog_fpnet.py` | 3,771 | `113f310d7c9e85258eaab6ae92515de664792decb7b0d730f8d43bdcf5d4b420` |
| `analog_gen.py` | 12,113 | `32b323a033f12aec7dff5c04e05927077efa261d617b3ff066e264b6791385d9` |
| `frag_rescore.py` | 12,857 | `eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7` |
| `analog_ranker3.txt` | 1,057,693 | `83ee5eab12497add3d8c1e31761c5a2c5d704729331f32d5f171bcaf6ce87ee0` |

前四项为通用模拟衍生、谱库检索、指纹推理和断键重打分源码。最后一项是序列化 LightGBM 模型，头部为 `objective=lambdarank`，实际有 **300 棵树、19 个特征**：`n_nb max_sc sum_sc min_rank max_nm min_steps n_alt frag frag_rank frag_gap n_cands path_code q_best_sc sc_gap atoms fp_ab_z fp_ab_rank fp_f0_z fp_f0_rank`。

这五项中没有 400 行公开测试集预测表、逐题答案列表或显式官方训练/验证真值表。LightGBM 的树阈值、叶子参数和训练计数属于学习后的模型参数；其存在不能证明训练成员与验证身份无交集。此结论仅覆盖 cell 31 的五项载荷，不替代其余挂载资产或其他 cell 的审计。

## 实际调用与可重算性

Cell 32 的 `_analog_overlay` 将该目录复制为可写的 `analog_src`，导入 `analog_core`，以 `lgb.Booster(model_file=.../analog_ranker3.txt)` 加载模型。它读取当前 `test.parquet` 谱图，调用 `direct_match`、`neighbours`、`generate_candidates`、`features`、`add_fp_features` 后进行真实 `model.predict`。当前配置 `ANALOG_MODE='dump'`，把逐题新生成的 Top-200 衍生候选及其分数写入运行期 `analog_cands.json`，供后续 VT/analog agreement 使用。该 JSON 是运行产物，不是 cell 31 内嵌的逐题预测。

`_analog_logits` 在子进程内加载挂载的 FPNet A/B 和 fold0 权重，为当前测试谱图重新计算指纹 logits。公开 commit 阶段还读取官方训练文件中的 `enveda-np-examples`，与挂载的 `panel_logits.npz` 做相关系数/尺度检查；可见代码中该 panel 比较只打印诊断结果，不直接把 panel 的答案或排名写入提交。相关 FPNet 权重及 panel 的训练成员/来源仍需分别核验。

因此，给定全部实际权重、谱库、化学版本及当前查询谱图，该 analog 通道的候选与分数有可重算的执行路径；仅有这些源码不能复现 ranker 的原始训练过程，因为 cell 31 未包含训练脚本、训练样本清单、fold 成员或训练许可证证明。

## 本地 NP 评测的明确身份泄漏风险

Cell 32 的 `_analog_overlay` 调用 `ac.library_from_parquet(str(COMP / 'train.parquet'))`。嵌入的 `analog_core.py` 中 `library_from_parquet` 默认仅设置 `skip_libs=('enveda-180',)`，通过 `df[~df.ingest_lib.isin(skip_libs)]` 过滤谱库；它没有自动屏蔽当前外折验证 IK14，也没有排除全部 `enveda-np-examples`。

若将训练文件中的 NP 分子作为本地验证查询，而继续使用这一默认谱库，则其同身份参考谱可能进入 `direct_match`、质量差邻居及衍生候选步骤。不能把这样的得分称为身份无泄漏 OOF。应在构造库之前，以本折验证身份及所评测 NP-Class 规则过滤所有参考谱、候选/别名及相关缓存，并相应重算通道特征；单纯在输出排名阶段删除真值候选不足以消除参考谱暴露。

即便完成上述运行期屏蔽，现成 `analog_ranker3.txt`、FPNet 及其他上游模型是否训练过这些验证身份仍未由 cell 31/32 证明。必须把“运行期参考谱屏蔽”与“所有权重训练成员无交集”分开报告，不能用公开榜结果或 panel parity 代替后者。

本次未读取或记录真实 query ID，也未运行任何 Kaggle/AutoDL 计算、提交或电源操作。
