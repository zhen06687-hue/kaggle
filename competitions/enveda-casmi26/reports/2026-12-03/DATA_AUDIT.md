# 比赛数据实测审计

审计时间（北京时间）：2026-12-03 16:47（机器可读 JSON 保留 UTC 时间）。通过已配置 Kaggle API 身份读取文件清单并下载原始文件；未调用 GPU。训练集全量分批扫描，无抽样。

## 文件

| 文件 | 大小（字节） | 行数 | 字段数 |
| --- | ---: | ---: | ---: |
| `train.parquet` | 3,033,286,496 | 2,539,608 | 18 |
| `test.parquet` | 4,848,729 | 1,213 | 12 |
| `sample_submission.csv` | 43,619 | 400 | 2 |

训练集：275,810 个 `inchikey14`、275,950 个完整 `inchikey`、277,566 个 `normalized_smiles`。这些是所提供标签的原始去重计数，尚未执行评分器的 RDKit 互变异构标准化。每个结构有 1–1,468 个谱，中位数 6。

测试集：400 个分子、1,213 个唯一 `spectrum_id`，每个分子 1–9 个谱，中位数 3；无目标结构标签。样例提交 400 行、`molecule_id` 与 test 完全一致，每行 25 个重复占位 SMILES。

## 字段

| 数据集 | 字段 |
| --- | --- |
| train | `ingest_lib`, `normalized_smiles`, `inchikey`, `inchikey14`, `molecular_formula`, `ionization_mode`, `instrument_type`, `adduct`, `adduct_orig`, `precursor_mz`, `precursor_error_ppm`, `ms2_mzs`, `ms2_normalized_intensities`, `num_peaks`, `base_peak_intensity`, `collision_energy_ev`, `collision_energy_orig`, `collision_energy_orig_units` |
| test | `molecule_id`, `spectrum_id`, `ms2_mzs`, `ms2_normalized_intensities`, `base_peak_intensity`, `adduct`, `ionization_mode`, `instrument_type`, `precursor_mz`, `collision_energy_orig`, `collision_energy_ev`, `collision_energy_orig_units` |

`ms2_mzs` 与 `ms2_normalized_intensities` 都是变长双精度数组；前者是质荷比，后者是归一化峰强度。`collision_energy_ev` 也是数组，不能假设为单个数值。

## 对建模有影响的观察

- 可见 test 的全部 1,213 个谱按 precursor m/z、adduct、ionization mode、m/z 数组和强度数组精确匹配后，在 train 中都各出现一次，全部来自 `enveda-180`；400 个分子各匹配一个唯一结构标签。可见 test 不能用于泛化评估；与[官方 Data 页](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)“占位文件会在重跑时被隐藏测试替换”的说明一致。
- train 的 timsTOF 谱为 1,154,969 条（45.48%），test 全部为 timsTOF。train 有多个仪器命名别名及字符串缺失占位符，不能只处理 Arrow null。
- train 正/负离子模式为 1,899,640 / 639,968；test 为 987 / 226。
- test 主要 adduct 为 `[M+H]+`（959）和 `[M-H]-`（193），其余共 61 条；训练集存在二聚体、多电荷和多种脱水加合物。不能统一用 precursor m/z 减固定质子质量得到中性质量。
- train 的 `instrument_type` 有 33,053 个 null；`precursor_error_ppm` 有 4,286 个；`base_peak_intensity` 有 1,163,138 个；`collision_energy_ev` 有 337,443 个；`collision_energy_orig` 有 320,464 个。其余列 Arrow null 数为 0。
- `collision_energy_orig_units` 为 eV/NCE/unknown/V，不能把所有碰撞能量数值按同一标度使用。
- 峰数组长度与强度数组、`num_peaks` 全部一致；峰 m/z 无非正/非有限值，强度无负/超1/非有限值。
- precursor m/z 范围为 2.0–2,430,333.0；<50 有 52 条、>2000 有 25 条、>10000 有 1 条。建议清洗前记录阈值与剔除统计，不能假定原始数据全无异常。
- train 峰数范围 1–73,318，中位数42；test范围4–3,259，中位数230。网络/批处理应考虑长谱截断或动态 padding，避免按最极端峰数扩张内存。

## 可复现与存储

本机忽略目录 `competitions/enveda-casmi26/local/audit_data.py` 会分批读取全部训练行，并输出聚合统计、schema、SHA256 与精确谱重叠统计；不输出原始谱、具体测试分子或对应标签。示例：

```sh
python competitions/enveda-casmi26/local/audit_data.py \
  --data-dir enveda-casmi-2026/data --output /tmp/data_audit.json
```

完整字段类型、分布、缺失、哈希见 `data_audit.json`；原始比赛文件不应提交到公开 GitHub。

本次未发布新增比赛代码；独立审计脚本保存在当前云端忽略目录，避免遗漏规则要求的 Kaggle 同步分享步骤。审计依赖版本见 `requirements-audit.txt`，Kaggle SDK 安装在 `/workspace/scratch/casmi-audit/.venv/`；下载时使用可写的 `KAGGLE_CONFIG_DIR`，凭据值不写入报告。这份基础审计产生时，完整 Stage 1 尚未执行；后续完成状态见仓库 `casmi26/STATUS.md`。没有训练或提交成绩。
