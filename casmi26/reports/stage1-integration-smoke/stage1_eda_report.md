> **Dataset kind: synthetic_fixture_1000_row_smoke. This is an integration/smoke report, not a full competition-data EDA or validation score.**

# Stage 1 数据实测报告

本报告由传入的实际 Parquet 文件生成。不是从比赛介绍或提示词复制的统计。
公开 test 是流程样例，Kaggle 隐藏评测时会替换；这里的测试统计不代表隐藏测试。

## 文件与 schema

- Train: 1,000 行，18 列，19,595 字节。
- Test: 24 行，12 列，8 分子。
- Schema 与文件绝对路径见 `stage1_eda_stats.json`；训练 ID 列不作预设。

## 规范化与质量

- 有效 canonical 分子数：80。
- 与原始键可比较的唯一 SMILES：80；变化 0，比例 0。
- 变化比例为本次测量结果，不预先采纳提示词中的 1.82%。规范化失败数量独立记录，不计入有效结构。
- ppm 超阈值的分母仅为有限且非空的 ppm 值；缺失不视为已观测的质量错误。

## 来源库对比

| 来源 | 谱图 | canonical 结构 | 峰数中位数 | 峰数 P95 | abs ppm>20 比例 | abs ppm>50 比例 | 峰诊断样本数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| enveda-180 | 600 | 60 | 3 | 3 | 0 | 0 | 600 |
| enveda-np-examples | 200 | 20 | 3 | 3 | 0 | 0 | 200 |
| gnps | 200 | 40 | 3 | 3 | 0 | 0 | 200 |

## 域对齐与谱峰特征

`enveda-np-examples` 与 `enveda-180` 应分别对比其他来源，不能把仪器匹配等同于化学空间匹配。
仪器、加合物和正负模式的完整计数/比例见 `stage1_category_distributions.csv`。
碰撞能量保持列表：JSON 分别统计列表长度、展开的有限能量值和缺失情况，不将列表误读成标量。
每个来源的弱峰比例、最小正强度、清洗后峰数和常见碎片/中性丢失来自固定种子均匀抽样，详见 JSON 与 `stage1_sampled_fragments_losses.csv`。
名义质量 bin 每张谱图最多记一次，表示出现频率，不是精确化学碎片注释。

## 计算与复现范围

- exact: schema, rows, source/category counts, canonical unique keys, ppm threshold counts, range and means
- quantiles: uniform scalar reservoir, at most 100000 values per field per library; exact below limit
- peak_diagnostics: uniform reservoir up to 2000 spectra per library
- memory: bounded Parquet batches; stores molecule keys and bounded reservoirs; never explodes all peak arrays
- 随机种子：42；batch_size：65536。
- 此报告包含 EDA；清洗索引及五折无泄漏断言由对应流水线另行产生。
