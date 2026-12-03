# Stage 2 执行状态

Status: **STAGE2_SUBMITTED_SCORING_PENDING**。更新：2026-12-04（Asia/Shanghai）。真实全量CV、完整身份审计、本地及Kaggle断网运行均完成；正式代码提交已获接受，等待隐藏重跑与评分。

已实现多谱质量三角定位、加权谱图熵/中性丢失/sqrt cosine、平移检索、68条真实SMARTS规则、候选融合和离线Notebook。最终全套 **297 passed，0 skipped**，包含SHA固定的真实官方评分Notebook对照；另有7项独立SQLite断点恢复检查。

## 真实五折消融

1,250分子、7,414张查询谱；Class1/2/3为263/495/492。下表是本地受控新颖性代理，不能当作LB。

| 方案 | MRR@25 | Class1 | Class2 | Class3 |
| --- | ---: | ---: | ---: | ---: |
| 单谱sqrt Cosine | 0.186582 | 0.886795 | 0 | 0 |
| 单谱加权熵 | 0.189781 | 0.902001 | 0 | 0 |
| 多谱定位融合 | 0.193222 | 0.918355 | 0 | 0 |
| 多谱融合＋Analog | **0.203751** | 0.912243 | 0.017981 | 0.011929 |

相对同划分Cosine提高9.20%；生产配置选择`entropy_multi_analog`。在1,022个分子上生成8,505个候选，18个Class3真值可由规则生成、16个进入Top25。没有触发常量回退。参数只在其他fold Class1上调优，内层额外移除整个外层验证结构；Analog权重固定0.7。参见[完整消融](reports/stage2-20261204-full/ablation_report.md)、[结果JSON](reports/stage2-20261204-full/stage2_cv_results.json)、[方法与隔离](docs/stage2_protocol.md)。外部0.339和LB 0.48–0.50目标未冒充实测值。

## 官方身份边界的修正

Stage1冻结的`Enumerate/PickCanonical`辅助键不保证等价于直接`Canonicalize`。277,566个真实输入中有2条差异（旧枚举均Completed），官方唯一键 **274,195**，原始`inchikey14`变化 **4,467/277,566＝1.609346966%**。历史Stage1的274,193及4,469仍描述旧辅助命名空间。

全量官方AST复评分的5,000行最终CV输出，全部排名及总体/类别/fold成绩不变；117,823个ranked候选出现5次辅助键差异，原始[FAIL报告](reports/stage2-20261204-full/metric_conformance.json)保留。现最终评分、去重、提交断言与后续coordinator/Optuna均直接解码实际SMILES。实际执行的历史coordinator按原SHA另行归档。

全277,566条官方身份映射和所有五折进一步通过原组别名隔离检查：全部来源、可用清洗行、Enveda查询域三scope及跨fold检查均通过；1,250分子验证池复选完全相同，40,698条独立缓存交叉核验差异0。故本轮保留冻结索引/特征/CV以维持实验可比性，不能把旧辅助键当作全局官方键。新literal映射在私有本地目录，可供后续重新生成产物。见[全量审计](reports/stage2-20261204-full/stage1_literal_official_identity_audit.json)、[边界修复说明](reports/stage2-20261204-full/identity_boundary_remediation.json)。

审计曾中途退出并丢失仅在内存的结果；现使用逐条SQLite提交及SHA绑定恢复。190,000条来自此前实际运行且零差异的有序前缀恢复，87,566条重新真实计算，来源明确区分，未伪称全部重算。

## 离线运行与资源

参考索引实建2,418,827条谱、145,467,009峰，约2GB。五个大型进程曾超过16GiB内存上限，已改最多两个大型工作进程并恢复全部缓存。代码和汇总结果进入Git，原数据、索引、wheels、逐分子输出、CV真值和完整身份映射均留在本地私有目录。

400分子/1,213谱的本地Notebook离线重放实际完成约19分钟，Python进程级网络阻断、只读输入包、本地wheels和fresh解释器依赖检查均通过。该次推理包生成于最终identity修补之前，同一9,944候选随后用literal decoder通过全部10项断言，详见[验证报告](reports/stage2-20261204-full/offline_literal_submission_validation.json)。未把本地进程级网络限制冒充OS网络隔离。

Kaggle私有Notebook为[CASMI26 Stage 2 Entropy and Analog Baseline](https://www.kaggle.com/code/zgs6666/casmi26-stage-2-entropy-and-analog-baseline)。首版被Python版本断言正确阻止：平台为3.13、本地轮子为3.12。已上传匹配3.13的8个固定依赖轮子，第二版CPU/Internet off实际运行已COMPLETE：400分子、1,213谱、9,944候选，推理2,607.82秒、Notebook 2,672.50秒（44.54分钟），10项断言及fresh依赖检查全部通过，CSV SHA与本地独立运行一致。比赛提交 **59318980** 已接受，当前PENDING；LB待平台实际返回，`leaderboard_log.csv`对应列保持空值。参见[运行与测试溯源](reports/stage2-20261204-full/execution_provenance.json)。

本轮只用CPU，未启动AutoDL GPU，也没有声称实际AutoDL停机/停费验证。未使用专有NIST库或衍生权重；NP先验明确为未训练化学启发分。
