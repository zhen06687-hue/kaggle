# Stage 2 执行提示词：快速冲分基线（谱图熵检索 + 多谱图质量三角定位 + 类似物生物转化传播 + 打通离线提交）

> **给你的角色设定**：你是一名顶尖计算代谢组学与 Kaggle 金牌算法工程师，正在推进 **Enveda CASMI 2026 - Molecule ID From Mass Spectra** 的 **Stage 2**。目标是构建物理化学机理极强的高速基线（目标公开榜 **LB 0.48–0.50+**，大幅超越单谱 Cosine 基线 `0.339`），并率先跑通 Kaggle 离线代码赛提交管线（`< 9 小时`，断网输出 `submission.csv`）。

---

## 一、全局硬性约束与前置衔接

1. **读取上一阶段状态**：先 `git pull` 拉取 `https://github.com/zhen06687-hue/kaggle` 最新代码，阅读 `casmi26/STATUS.md`、`stage1_eda_report.md` 及已实现的 `tautomer_inchikey14`、加合物换算和 **3-Class Local CV Harness**，严格遵守 CV 无泄漏隔离规则。
2. **合规红线**：**严禁使用专有 NIST 库及衍生权重**；可合法引入主办方明确白名单放行的公开子集 **`GNPS-NIST14-MATCHES`**。
3. **AutoDL RTX 6000 守护与及时关机**：先跑 30 个验证分子的 `--smoke-test`；全量评测与离线提交脚本完成后，将全部代码、实验记录更新至 `https://github.com/zhen06687-hue/kaggle`；**若运行在 AutoDL GPU 实例上，确认落盘 `/root/autodl-tmp/casmi26/` 且 `git push` 成功后（或异常记录日志 push 后），立即执行 `/usr/bin/shutdown -h now || sudo shutdown -h now` 关机停费！**

---

## 二、Stage 2 核心模块实现

### 模块 1：多谱图前体中性质量三角定位器（`src/chemistry/mass_triangulation.py`）
利用同一 `molecule_id` 下全部 1~16 张测试谱图的 `(precursor_mz, adduct, ionization_mode, base_peak_intensity)` 联合反推高精度中性单同位素质量估计及置信窗口，检验多加合物自洽性与 C13 同位素偏移假设。

### 模块 2：超高速倒排质谱熵与中性丢失检索引擎（`src/retrieval/spectral_library.py`）
1. 实现 *Spectral Entropy*（Li et al., *Nature Methods* 2021）动态强度幂次归一化（当谱图香农熵 S < 3 时做 I' = I^(0.25 + 0.25*S) 平滑）。
2. 基于排序精确质量二分查找（`±15 ppm`），毫秒级计算 **Weighted Spectral Entropy Similarity** + **Neutral-Loss Entropy Similarity** + **Sqrt Cosine**，并对 `timsTOF` 同源仪器、同 `adduct`、相近 `collision_energy_ev` 赋予可学习增益权重。
3. 实现跨多谱图分子级聚合，在本地 **Val-Class 1** 上通过 Optuna 寻优融合超参。

### 模块 3：平移余弦类似物检索与虚拟生物转化衍生（`src/analog/analog_propagation.py`）
1. 构建 **60+ 种天然产物生物转化反应库**（精确质量差 delta_m 与 RDKit SMARTS 规则：甲基化 ±14.01565 Da、羟基化 ±15.99491 Da、加氢/脱氢 ±2.01565 Da、脱水 ±18.01056 Da、甲氧基化 ±30.01056 Da、乙酰化 ±42.01056 Da、脱羧 ±43.98983 Da、异戊烯基化 ±68.06260 Da、己糖基化 ±162.05282 Da、鼠李糖基化 ±146.05791 Da、葡萄糖醛酸化 ±176.03209 Da、硫酸酯化 ±79.95682 Da 及常见二阶组合修饰）。
2. 对每个 delta_m 二分检索质量位于 `M_query - delta_m ± 15 ppm` 的母体谱图，高速计算 **Modified Spectral Entropy / Shifted Cosine**（同时对齐未偏移碎片与 `+delta_m` 偏移碎片）。
3. 对高分母体 SMILES 应用对应 SMARTS 枚举合法区域异构体，过滤质量误差 `<= 12 ppm`，结合特征中性丢失（如 `-162.0528 Da` 验证糖苷键）、训练/天然产物存在先验与 NP-likeness 排序。

### 模块 4：候选融合、去重与 Kaggle 离线提交打包
融合 Exact Match 与 Analog 候选，严格按 `tautomer_inchikey14` 去重截取 Top-25；记录 5-Fold 3-Class CV 消融成绩至 `leaderboard_log.csv`；输出自包含离线推理 Notebook `casmi26/notebooks/stage2_offline_infer.ipynb` 并通过 10 项提交断言校验。

---

## 三、交付验收标准
1. 输出纯 Cosine vs Spectral Entropy vs 加入多谱图与 Analog 传播的 3-Class CV 消融对比表。
2. 生成轻量预计算参考索引打包脚本 `scripts/prepare_kaggle_dataset.py`。
3. 更新 `STATUS.md` 与 `leaderboard_log.csv` 并 `git push` 至 `https://github.com/zhen06687-hue/kaggle`，GPU 实例随即自动关机。