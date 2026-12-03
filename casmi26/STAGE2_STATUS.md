# Stage 2 执行状态

Status: **STAGE2_RUNNING**。更新：2026-12-04（Asia/Shanghai）。

已完成质量联合估计、加权谱图熵/中性丢失/sqrt cosine、平移检索与68条真实SMARTS转换、候选融合和离线打包源码。已通过266项测试，30分子最终预检已完成，官方SMILES重评分与快速key评分完全一致。

[最终预检](reports/stage2-20261204-smoke-final/stage2_cv_results.json)只覆盖30分子；不能代替全量评测或排行榜成绩。早期smoke报告已标为superseded。

全量参考索引已实际建立：2,418,827条谱、145,467,009个保留峰，约2GB；只保存在本地`/workspace/casmi26-artifacts/stage2/index/`。每折检索先应用自己的参考行与候选限制。

五折1,250分子消融与严格nested调参正在运行。调参额外剔除外层全部验证结构，只用其他折Class1的exact证据。Analog权重固定，生成结构只由允许父体和预定义反应得到；不使用Class3真值黑名单筛掉预测。

五进程并行载入曾触及16GB内存上限并被系统终止一项。已改为最多两个工作进程，缓存逐分子原子落盘并复用；原始文件与已完成结果未损坏。不会据未完成的fold写成绩。

离线包已完成本地wheels闭包、SHA校验和安全解包测试，实际Notebook推理在资源调度后继续。尚未声称完成Kaggle实际运行、提交或获得LB分数。未使用专有NIST数据/权重，未启动AutoDL GPU。
