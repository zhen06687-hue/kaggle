# Stage 2：真实五折消融

输入为Stage 1冻结的1,250个验证分子（Class 1/2/3：263/495/492），各折250个分子。下表是本地受控新颖性验证，不能当作Kaggle公开榜成绩。四组的实际SMILES均已由官方Notebook AST函数重评分，所有总体、Class、Fold的MRR和排名与快速统计一致。

| 方案 | MRR@25 | Class 1 | Class 2 | Class 3 | Recall@1 | Recall@25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单谱 sqrt Cosine | 0.186582 | 0.886795 | 0.000000 | 0.000000 | 0.1752 | 0.2072 |
| 单谱加权谱图熵 | 0.189781 | 0.902001 | 0.000000 | 0.000000 | 0.1792 | 0.2072 |
| 多谱质量定位与融合 | 0.193222 | 0.918355 | 0.000000 | 0.000000 | 0.1848 | 0.2088 |
| 多谱融合 + Analog | 0.203751 | 0.912243 | 0.017981 | 0.011929 | 0.1912 | 0.2336 |

组合相对本项目同划分Cosine基线的MRR提高9.20%。文档提及的0.339及LB 0.48–0.50目标属于其他场景/目标，本表没有把它们当作本项目实测值。

生产配置按四组预先定义的消融中最高总体OOF MRR选择；当前为`entropy_multi_analog`。这是用于配置选择的开发验证；最终泛化仍应以Kaggle隐藏重跑为准。

## 协议与产物

每个报告fold的参数只用其他fold Class 1调优，调参参考为outer/inner交集再剔除整个outer验证分子集合。Analog权重固定0.7。外层实际检索保留Stage 1政策允许的独立Class 1参考。另有固定默认权重控制结果（MRR 0.202947673），其1,250逐分子排名及总体/Class/fold也已由真实官方AST独立核对，全部一致，见`fixed_control_official_conformance.json`。

在1,022个分子生成了8,505个候选；18个Class 3真值被反应生成，16个进入Top25。已命中的20个Class 3产物实例均从允许父体成功重放；这些Class是人为留出的代理，不宣称真实世界PubChem中不存在该结构。NP先验是明确标注的未训练化学启发分。

原始全量逐结构审计发现5/117,823个ranked候选key与最终SMILES的官方key不同；8505个生成候选中有2次差异。所有1250真值及最终排名均不变，5000输出行无官方身份重复或无效SMILES。原始`metric_conformance.json`保留身份边界FAIL记录，不篡改为全通过。提交端现统一使用直接Canonicalize。全277,566条训练结构复核仅2条旧辅助键不同（均为旧枚举Completed），官方唯一键数274,195；全部五折及三scope的原组别名隔离检查通过，验证池1,250分子完全不变。见`stage1_literal_official_identity_audit.json`及`identity_boundary_remediation.json`。

本地400分子推理已在进程级禁止网络、只读输入包、固定本地wheels及fresh Python环境下完成，约19分钟。原推理包生成时尚未切换最终identity模块；同一9944个候选已用新literal decoder重新通过10项断言。最终Kaggle运行将使用修补后的包。

Kaggle资产与Notebook当前私有，Python3.13第二版CPU/断网运行已COMPLETE（Notebook 44.54分钟，10项断言通过）。比赛代码提交59318980已接受，待隐藏重跑评分；`leaderboard_log.csv`的LB列保持空值。

详见`stage2_cv_results.json`、`metric_conformance.json`、`offline_literal_submission_validation.json`及生产`configs/stage2.json`。
