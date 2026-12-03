# Stage 1 执行提示词：仓库初始化、数据分析与零泄漏三类本地评测基准（CV Harness）

> **给你的角色设定**：你是一名顶尖计算代谢组学与 Kaggle 金牌算法工程师。我们正在参加 Kaggle 比赛 **Enveda CASMI 2026 - Molecule ID From Mass Spectra**（截止日期 2026-12-14）。我已完成服务器、Kaggle 与 GitHub 登录认证。请你严格按本提示词完成 **Stage 1** 的全部代码开发、运行验证与结果归档，不要省略实现细节，不要写占位符伪代码。

---

## 一、全局硬性约束（每个阶段必须严格遵守）

1. **GitHub 状态同步（核心持久化仓库）**：
   - 远端仓库：`https://github.com/zhen06687-hue/kaggle`（在仓库内创建子目录 `casmi26/` 管理本项目全部代码与实验记录）。
   - 开始工作前：先检查本地是否已 clone 该仓库；若无则 `git clone https://github.com/zhen06687-hue/kaggle.git`，若有则 `git pull --rebase`。
   - **严禁将大文件推入普通 Git**：配置 `.gitignore` 忽略 `*.parquet`、`*.mgf`、`*.ckpt`、`*.pt`、`*.safetensors`、`*.bin`、`*.feather`、`*.duckdb` 等超过 `25MB` 的数据或权重文件（大数据与模型权重统一存放在 AutoDL 持久化数据盘 `/root/autodl-tmp/casmi26/`，并在仓库 `casmi26/artifacts_manifest.json` 中记录文件路径、大小与 SHA256）。
   - **必须提交进 GitHub 的内容**：全部源代码、配置文件、EDA 统计报表（Markdown/CSV/小尺寸图表）、CV 划分索引摘要、每次实验的本地验证分数日志 `casmi26/experiments/leaderboard_log.csv`，以及供下一阶段衔接的状态文档 `casmi26/STATUS.md`。
2. **AutoDL RTX 6000 资源与自动关机铁律**：
   - 本阶段（Stage 1）以数据处理与构建本地 CV 为主，CPU 即可高效完成；但**若当前运行在已挂载 GPU 的 AutoDL RTX 6000 实例上**，必须在主流程外包裹 `try...finally` 守护脚本：
     1. 先用 1,000 行样本跑通 `--smoke-test`（验证读写、指标计算与 `git push --dry-run` 正常）；
     2. 跑完全量任务后，确认大文件已落盘 `/root/autodl-tmp/casmi26/`，且代码与实验报告已成功 `git commit` 并 `git push` 到 `https://github.com/zhen06687-hue/kaggle`；
     3. 若发生未捕获异常，也将异常堆栈写入 `casmi26/logs/stage1_error.log` 并 `git push`，随后**立即执行 `/usr/bin/shutdown -h now || sudo shutdown -h now`** 关机停费，绝不空转 GPU！
3. **外部数据合规红线（一票否决项）**：
   - **绝对禁止**使用任何专有 **NIST** 质谱库（如 NIST17/20/23）或基于专有 NIST 训练/衍生的预训练权重。
   - 允许使用公开免费及 CC-BY-NC 数据集（如官方允许的 `GNPS-NIST14-MATCHES`、`MassSpecGym`、`DreaMS/GeMS`、`COCONUT`、`PubChem`、`LOTUS`、`HMDB`）。

---

## 二、比赛任务与数据结构精确说明（勿猜字段名）

- **任务定义**：输入未知小分子的 LC-MS/MS 二级质谱数据，按 `molecule_id` 聚合预测**最多 25 个按置信度降序排列的候选 2D 分子结构（SMILES 字符串，用英文分号 `;` 连接）**。
- **隐藏测试集三类新颖度（Three Hidden Novelty Classes）**：
  - **Class 1**：公开质谱库中已有参考谱图（可通过谱图相似度检索命中）；
  - **Class 2**：无公开质谱，但分子结构存在于 `PubChem` 或天然产物库 `COCONUT` 中（需跨模态检索/指纹检索）；
  - **Class 3**：`PubChem` 中完全不存在的全新结构（需类似物结构修饰传播或 De Novo 生成）。
- **官方评分指标（MRR@25）**：
  $$\text{MRR@25} = \frac{1}{U} \sum_{u=1}^{U} \frac{1}{\text{rank}_u}$$
  - **关键技术细节（必防大坑！）**：官方评测使用固定版本 **`rdkit==2026.03.3`**，将预测 SMILES 与真实 SMILES 先经过 **RDKit 互变异构体规范化（Tautomer Canonicalization）**，再转换为 InChIKey 并截取前 14 位骨架块（`tautomer_inchikey14`，忽略立体化学与互变异构差异）做精确匹配！
  - **重要陷阱**：`train.parquet` 自带的 `inchikey14` 列**跳过了互变异构体规范化**，约有 `1.82%` 的分子与官方评测真值不一致！因此我们必须自行用 `rdkit==2026.03.3` 重新计算全量 `tautomer_inchikey14` 作为分组和去重的唯一标准！
- **数据文件与精确字段（位于 `/root/autodl-tmp/casmi26/raw/`，若未下载请调用 `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra` 下载解压）**：
  - `test.parquet`（共 12 列；隐藏测试集约 400 个 `molecule_id`、约 1,500 张谱图，每个分子有 1~16 张谱图，中位数 3 张；全部采集自 **Bruker `timsTOF`**，单同位素质量 `157–1,159 Da`）：
    - `molecule_id` (str), `spectrum_id` (str)
    - `ms2_mzs` (list/array of float), `ms2_normalized_intensities` (list/array of float, 基峰=1.0)
    - `base_peak_intensity` (float, 原始基峰强度，`train` 中部分为 null)
    - `adduct` (str, 测试集可能出现的加合物包括：`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`)
    - `ionization_mode` (`positive` / `negative`)
    - `instrument_type` (测试集恒为 `timsTOF`，训练集为自由文本或 null)
    - `precursor_mz` (float)
    - `collision_energy_ev` (**注意是 list[float] 或 null**，例如 `[20]` 单能量或 `[20, 40, 60, 80]` 合并能量谱，千万不要当成标量 float 解析！)
    - `collision_energy_orig` (str), `collision_energy_orig_units` (str)
  - `train.parquet`（约 2,539,176 行谱图，约 27.5 万个结构，来自 11 个 `ingest_lib`，其中 `enveda-180` 含 115.3 万张谱图、`enveda-np-examples` 含 1,151 张天然产物谱图，这两者与测试集一样均为 Bruker `timsTOF`！）：除上述 12 列外，还包含标签列 `normalized_smiles`、`inchikey`、`inchikey14`、`molecular_formula`、`ingest_lib`、`adduct_orig`、`precursor_error_ppm`、`num_peaks`。
  - `sample_submission.csv`：两列 `molecule_id,smiles`。

---

## 三、Stage 1 具体执行任务清单

### 任务 1：工程目录初始化与环境锁定
在 `kaggle/casmi26/` 下建立清晰的模块化工程结构：
```text
casmi26/
├── configs/
├── src/
│   ├── chemistry/       # RDKit 2026.03.3 互变异构规范化、精确质量与加合物换算表
│   ├── data/            # Parquet 高速流式读取、质谱清洗预处理与中性丢失计算
│   ├── evaluation/      # 官方一致的 MRR@25 评测器、候选去重器与 3-Class CV 切分
│   └── utils/           # 日志、随机种子、AutoDL 安全关机与 Git 同步工具
├── scripts/
├── notebooks/           # 离线提交 Notebook 模板
├── experiments/         # leaderboard_log.csv 与每次实验 JSON 详情
├── reports/             # EDA 分析报告
└── STATUS.md            # 当前进度、关键路径、最佳 CV 分数与下一阶段接口说明
```
- 安装并锁定 `rdkit==2026.03.3`、`polars` / `pyarrow`、`numpy`、`scipy`、`numba`、`tqdm`、`pytest`，导出 `casmi26/requirements_lock.txt`。

### 任务 2：实现精确化学工具库与官方一致评测器（含单元测试）
1. 在 `src/chemistry/mol_utils.py` 中实现多进程加速的 `smiles_to_tautomer_inchikey14(smiles)`：
   - 使用 `rdkit.Chem.MolStandardize.rdMolStandardize.TautomerEnumerator()` 对分子进行互变异构体规范化（请对齐 Kaggle 官方 metric notebook `metric/casmi-mean-reciprocal-rank` 的参数设置，注意设置合理的 `MaxTautomers` / `MaxTransforms` 防止极端多互变异构大分子卡死，并对异常分子做稳健容错处理）。
   - 使用多进程（如 16–32 核 + 对唯一 `normalized_smiles` 去重缓存）计算 `train.parquet` 全部 ~27.5 万个唯一 SMILES 的 `tautomer_inchikey14` 与精确单同位素中性质量 `exact_neutral_mass`，保存映射表至 `/root/autodl-tmp/casmi26/processed/unique_molecules.parquet`，并统计到底有多少比例的分子与原始 `inchikey14` 不同，写入报告。
2. 在 `src/chemistry/adducts.py` 中实现 10 种标准测试集 `adduct`（及训练集常见 `adduct`）的双向精确单同位素质量换算：
   - `precursor_mz_to_neutral_mass(precursor_mz, adduct)` 与 `neutral_mass_to_precursor_mz(neutral_mass, adduct)`（严格考虑电子静止质量 `0.00054858 Da`！并用 `train.parquet` 中 `precursor_error_ppm` 列做交叉校验，确保公式误差 `< 0.01 ppm`！）。
3. 在 `src/evaluation/metrics.py` 中实现：
   - `deduplicate_candidates(smiles_list, max_k=25)`：对候选 SMILES 列表按顺序验证 RDKit 合法性并计算 `tautomer_inchikey14`，剔除重复骨架（保留排在最前的合法 SMILES），绝不让同一骨架占用多个排名槽位！
   - `compute_mrr_at_25(predictions_df, ground_truth_df)`：严格按 `molecule_id` 计算整体 `MRR@25`、`Recall@1`、`Recall@5`、`Recall@10`、`Recall@25`，以及按 Class 1 / Class 2 / Class 3 分层的详细指标。
   - 编写 `pytest` 单元测试验证：互变异构体等价匹配、立体异构体等价匹配、重复骨架去重、`>25` 截断、空值/非法 SMILES 防护。

### 任务 3：深度数据探索（EDA）与测试域对齐清洗管线
对 `train.parquet` 与占位 `test.parquet` 运行高速 Polars/PyArrow 分析脚本，生成 `casmi26/reports/stage1_eda_report.md`：
1. 各 `ingest_lib` 的谱图数、唯一 `tautomer_inchikey14` 数、`instrument_type` 分布、`adduct` 分布、`ionization_mode` 比例、`collision_energy_ev` 列表长度与数值分布、`num_peaks` 分位数、`precursor_error_ppm` 异常值分布（统计 `|ppm| > 20` 或 `> 50` 的脏标签比例！）。
2. 专门剖析 `enveda-np-examples`（250 个天然产物 timsTOF 谱图）与 `enveda-180`（115 万合成化合物 timsTOF 谱图）相对于其他 Orbitrap/QTOF 库（`pluskal_ms2`, `riken`, `gnps`, `mona`, `massbank`）的谱图特征差异（峰数量、噪音底、常见碎片/中性丢失）。
3. 实现与官方测试集清洗标准完全对齐的谱图预处理函数 `clean_spectrum(...)`：
   - 剔除 `m/z > precursor_mz + 2.0 Da` 的峰；
   - 按基峰归一化强度 `base_peak = 1.0`，过滤极端微弱电子噪声峰（可配置阈值如 `< 1e-4`），保留按强度排序 Top-K（如 256/512）峰并按 `m/z` 升序排列；
   - 同步计算每个碎片峰对应的**中性丢失（Neutral Loss）**：`nl_mz = precursor_mz - peak_mz`。
   - 对 `train.parquet` 标记明显质量错误的噪声样本（如 `|precursor_error_ppm| > 50 ppm` 或 `num_peaks == 0`），生成干净训练索引 `/root/autodl-tmp/casmi26/processed/clean_train_meta.parquet`。

### 任务 4：构建高拟真“三类隐藏测试集”本地交叉验证基准（3-Class Local CV Harness）
这是决定后续所有模型能否稳定提分的核心！切忌直接做普通 KFold！请构建一个贴合测试集分布（**全部验证谱图来自 `timsTOF`**，且按 `molecule_id` 聚合包含 1~16 张多能量/多加合物谱图）的 5-Fold 评测集（重点利用 `enveda-np-examples` 的全部 250 个天然产物分子 + 从 `enveda-180` 中按分子量 `157–1159 Da` 分层抽样的 ~1,000 个分子组成验证池）：
- 在每一折验证中，将验证分子按比例划分为三个严格隔离的评估子集：
  - **Val-Class 1（谱库内可见）**：挑选既在 `timsTOF` 有谱图、也在其他公开库（`gnps` / `riken` / `mona` / `massbank` / `pluskal_ms2`）存在同 `tautomer_inchikey14` 谱图的分子——验证时仅隐去其 `timsTOF` 谱图，保留其他公开库谱图在参考库中；
  - **Val-Class 2（已知结构但无谱图）**：将该验证分子的 `tautomer_inchikey14` 所有谱图从训练/参考谱库中**100% 彻底移除**，但允许该分子结构保留在候选分子结构库中；
  - **Val-Class 3（全新结构 De Novo）**：将该验证分子的 `tautomer_inchikey14` 从训练/参考谱库**和**候选结构检索库中**双重彻底移除**（评估模型仅靠类似物修饰传播或 De Novo 生成命中真值的能力）！
- 将该 5-Fold 切分协议固化保存在 `/root/autodl-tmp/casmi26/cv_splits/`，并将切分统计摘要与无泄漏校验断言结果保存至 `casmi26/experiments/cv_protocol_summary.json`。

---

## 四、交付验收标准（完成后再结束任务）

1. 所有 `pytest` 单元测试 100% 通过。
2. 生成详实的 `casmi26/reports/stage1_eda_report.md` 与 `casmi26/STATUS.md`（清晰列出已生成的预处理文件绝对路径、Schema、接口调用方式，供 Stage 2 直接调用）。
3. 初始化 `casmi26/experiments/leaderboard_log.csv`（表头：`timestamp,stage,exp_name,val_mrr25_all,val_mrr25_class1,val_mrr25_class2,val_mrr25_class3,val_recall1,val_recall25,lb_score,notes`）。
4. 确认 `git status` 干净（无超限大文件），执行 `git commit` 与 `git push` 推送至 `https://github.com/zhen06687-hue/kaggle`。
5. 若检测到当前环境挂载了 NVIDIA GPU（`nvidia-smi` 存在），在确认 `git push` 返回码为 `0` 后立即执行自动关机。
