# Stage 1 数据实测报告

本报告由传入的实际 Parquet 文件生成。不是从比赛介绍或提示词复制的统计。
公开 test 是流程样例，Kaggle 隐藏评测时会替换；这里的测试统计不代表隐藏测试。

## 文件与 schema

- Train: 2,539,608 行，18 列，3,033,286,496 字节。
- Test: 1,213 行，12 列，400 分子。
- Schema 与文件绝对路径见 `stage1_eda_stats.json`；训练 ID 列不作预设。

## 规范化与质量

- 有效 canonical 分子数：274,193。
- 与原始键可比较的唯一 SMILES：277,566；变化 4,469，比例 0.0161。
- 变化比例为本次测量结果，不预先采纳提示词中的 1.82%。规范化失败数量独立记录，不计入有效结构。
- ppm 超阈值的分母仅为有限且非空的 ppm 值；缺失不视为已观测的质量错误。

## 来源库对比

| 来源 | 谱图 | canonical 结构 | 峰数中位数 | 峰数 P95 | abs ppm>20 比例 | abs ppm>50 比例 | 峰诊断样本数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drug_plus | 2545 | 2534 | 108 | 200 | 0.03497 | 0.03497 | 2000 |
| enveda-180 | 1153785 | 182941 | 137 | 829 | 0 | 0 | 2000 |
| enveda-np-examples | 1184 | 250 | 141.5 | 846.5 | 0.0008446 | 0 | 1184 |
| gnps | 220849 | 45646 | 46 | 686 | 0.07314 | 0.06973 | 2000 |
| masaryk | 652 | 415 | 9 | 28 | 0 | 0 | 652 |
| massbank | 101727 | 9151 | 11 | 92 | 0.07092 | 0.06698 | 2000 |
| mona | 92416 | 11620 | 57 | 878 | 0.05831 | 0.05419 | 2000 |
| msdial | 40765 | 9101 | 11 | 135 | 0.002134 | 0.002134 | 2000 |
| pluskal_ms2 | 527581 | 46810 | 21 | 118 | 0.09631 | 0.09631 | 2000 |
| riken | 347171 | 15845 | 9 | 119 | 0.1154 | 0.06714 | 2000 |
| spectraverse | 50933 | 9631 | 47 | 402 | 9.817e-05 | 9.817e-05 | 2000 |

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

本次运行：`stage1-official-full-20261203`，数据来源：`official_download`。

[完整产物目录](stage1-official-full-20261203/stage1_eda_report.md)；[规范化审计](stage1-official-full-20261203/molecule_normalization_audit.json)；[ppm 核验](stage1-official-full-20261203/adduct_ppm_crosscheck.json)。

## ppm 定义交叉核验补充

全量算术核验与源字段存在差异，不能把它们当作同一标度：`enveda-np-examples` 的全部 1,184 条记录与有符号离子质量公式在 0.01 ppm 内一致；其他来源多使用非负误差，且普遍保留四位小数 m/z。电子质量约定和舍入能解释大部分差异，剩余尾部没有被隐藏或改写。详见[全部定义对照](stage1-official-full-20261203/ppm_definition_diagnostics.md)。
