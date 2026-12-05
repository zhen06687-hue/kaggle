# A40 Stage 3 执行路径

此文是可运行配方，不是训练或 CV 完成记录。复用已经校验的 Stage 1、277,566 条机械身份缓存及 2,539,608 行观察缓存，不重建它们。命令由控制面的远端守护执行；本文和训练脚本都不触发 Git 推送、比赛提交或本机关机。

## 实际 smoke 与正式 Fold 0

现有 `scripts/jobs/retriever_smoke.sh` 使用实际目录和完整 `d=512`、6 层谱图模型运行 120 秒 GPU 训练。输入路径为：

- `/root/autodl-tmp/casmi26/raw/train.parquet`
- `/root/autodl-tmp/casmi26/processed/clean_train_meta.parquet`
- `/root/autodl-tmp/casmi26/cv_splits`
- `/root/autodl-tmp/casmi26/stage3/observed_cache`
- `/root/autodl-tmp/casmi26/identity_cache`

```sh
bash /root/autodl-tmp/casmi26/control_repo/casmi26/scripts/jobs/retriever_smoke.sh
```

smoke 计时覆盖优化循环；原始文件/缓存哈希校验、数据审计、模型初始化和末尾归档另计。`training_report.json` 的 `optimizer_steps`、`elapsed_seconds` 和 `history` 是实际测量，不能用 smoke loss 代替 CV。

```sh
/root/autodl-tmp/casmi26/venv/bin/python \
  /root/autodl-tmp/casmi26/control_repo/casmi26/scripts/train_stage3.py \
  --raw-train /root/autodl-tmp/casmi26/raw/train.parquet \
  --metadata /root/autodl-tmp/casmi26/processed/clean_train_meta.parquet \
  --cv-root /root/autodl-tmp/casmi26/cv_splits \
  --cache /root/autodl-tmp/casmi26/stage3/observed_cache \
  --identity-cache /root/autodl-tmp/casmi26/identity_cache \
  --output /root/autodl-tmp/casmi26/stage3/models/fold_0/retriever \
  --fold 0 --pretrain-steps 10000 --finetune-steps 2000 --batch-size 16
```

训练从第一步开始输出进度，默认每 20 步刷新 `training_progress.json` 和标准输出，每 250 步原子替换 `training_state.pt`。后者包含优化器、采样器随机状态、PyTorch CPU/CUDA 随机状态、当前阶段、下一个 step、历史损失、原始/缓存/审计绑定和图特征版本。中断后在**完全相同配方和输出目录**的正式命令上附加：

```sh
--resume /root/autodl-tmp/casmi26/stage3/models/fold_0/retriever/training_state.pt
```

正式 `retriever_weights.pt` 只存推理权重与来源，不携带优化器；`training_state.pt` 是继续优化的唯一输入。smoke 与未完成两阶段的检查点不会通过正式评测入口。

## 先恢复 Stage 2 比较基线

Stage 1 原始/索引文件不等于 Stage 2 谱库。完整评测还要求真实 `SpectrumLibrary` mmap 索引及已提交的五折融合配置。使用 `scripts/restore_stage2_for_stage3.py --root /root/autodl-tmp/casmi26 --verify-baseline` 创建它们并重新运行原 1,250 分子 Stage 2 评分；恢复目录默认是 `ROOT/stage2/`。仅索引恢复成功不能证明重新得到 0.20375135975135975。

## 五折与严格 Nested OOF 的数量

5 个正式评分折需要 5 个各排除自己验证折的模型。Nested OOF 的 20 个有向 `(outer, inner)` 上下文只需要 10 个**无序折对**模型：排除 `{0,1}` 的训练行、验证结构及谱图别名在两个方向完全相同。因此每种模型合计 15 次独立训练，检索与分子式合计 30 次。不能用只排除 inner 的普通五折模型替代折对模型。

```sh
/root/autodl-tmp/casmi26/venv/bin/python \
  /root/autodl-tmp/casmi26/control_repo/casmi26/scripts/plan_stage3_training.py \
  --raw-train /root/autodl-tmp/casmi26/raw/train.parquet \
  --metadata /root/autodl-tmp/casmi26/processed/clean_train_meta.parquet \
  --cv-root /root/autodl-tmp/casmi26/cv_splits \
  --cache /root/autodl-tmp/casmi26/stage3/observed_cache \
  --identity-cache /root/autodl-tmp/casmi26/identity_cache \
  --models-root /root/autodl-tmp/casmi26/stage3/models \
  --candidate-db /root/autodl-tmp/casmi26/candidate_db \
  --stage2-index /root/autodl-tmp/casmi26/stage2/index \
  --stage2-fold-configs /root/autodl-tmp/casmi26/stage2/fold_configs.json \
  --formula-config /root/autodl-tmp/casmi26/stage3/formula_config.json \
  --output /root/autodl-tmp/casmi26/stage3/plan
```

规划器只写 `training_plan.json` 的命令 argv 和 `evaluation_manifest.json`，状态为 `PLANNED_NOT_EXECUTED`。其中嵌套检索索引指向 `pair_A_B/retriever/training_manifest/train_indices.parquet`；分子式有自己独立的 `pair_A_B/formula/formula_train_indices.parquet` 和审计。每个折对权重在两个有向评测条目中共用，数据/检查点绑定仍逐条验证。

分子式的准备时间发生在 GPU 优化计时前。先用 2–4 分子的明确 smoke 配方测候选枚举/碎片解释吞吐，再准备正式折内完整样本，不能把 32 个默认 smoke 分子的 CPU 枚举等待当作 GPU 两分钟测试。化学枚举预算失败和真值未覆盖均须记录；不能偷偷把真实分子式插回候选。

正式完整融合：

```sh
/root/autodl-tmp/casmi26/venv/bin/python \
  /root/autodl-tmp/casmi26/control_repo/casmi26/scripts/evaluate_stage3.py \
  --manifest /root/autodl-tmp/casmi26/stage3/plan/evaluation_manifest.json \
  --output /root/autodl-tmp/casmi26/stage3/oof --device cuda
```

该步骤需要全部模型、完整候选索引和 Stage 2 索引就绪。缺失项会报错；`--features-only` 仅准备已有折特征，`--no-fusion` 明确排除未执行的 Nested OOF 融合。聚合值、原候选/扩展库对照、Class 1/2/3、NP 子集、分子式 recall、断网 400 分子推理与 Python 3.13 离线包都须实测后单独归档。

## 严格 CV 完成后训练唯一发布模型

五折评分权重只用于评测。为全库生成一致的单份 256 维嵌入，最终在所有干净训练行上重新训练一个发布分子塔/谱图塔。沿用正式训练命令的输入、缓存和输出参数，使用 `--production-all-clean --cv-selection-report REAL_STAGE3_OOF_RESULTS.json` 替代 `--fold`，输出目录单独设为 `stage3/models/production/retriever`。

入口要求选择报告确实完成同一 raw/meta 输入上的严格 Nested OOF，并含原候选与扩展库各自 1,250 分子、250 NP 的真实汇总。生产清单保存于 `production_manifest/train_indices.parquet`，审计为 `production_training_audit.json`。检查点绑定 `purpose=production_all_clean`、`training_scope=all_clean_release`、空的排除折列表，以及选择报告的 SHA-256。

生产模型不能进入 OOF 评分；加载发布模型必须显式指定 `allow_production=True` 并提供经 `validate_release_checkpoint_provenance` 验证的来源摘要。验证原始数据、所有 clean 行、观察缓存、审计和 CV 报告在打包准备阶段执行，Notebook 只需权重及摘要证明，不需要完整训练数据。

## 单进程检索训练队列与可选分片

先等待已有独立训练进程结束，再运行队列。驱动直接在同一 Python 进程调用 `train_stage3.main(argv)`，每个模型结束后回收模型和 CUDA 缓存，同时保留不含学习参数的 CPU 图特征 LRU。

```sh
python scripts/run_stage3_plan.py \
  --plan /root/autodl-tmp/casmi26/stage3/plan/training_plan.json \
  --journal /root/autodl-tmp/casmi26/stage3/plan/retriever_queue.json
```

驱动只有在实际权重、两阶段完成状态、精确配方、数据/折审计绑定及训练报告全部一致时才跳过已完成模型；文件存在或旧 journal 写着完成都不够。未完成任务从校验通过的 `training_state.pt` 恢复；存在优化进度但没有可恢复状态、模型/报告冲突或配方变化时会报错，避免悄悄从头重训。每个模型使用独立输出锁，所有事件原子记录在 journal 中。

`--include JOB...` 和 `--exclude JOB...` 按规划器中的检索任务名筛选。需要多个互相独立的进程时，可用 `--shard-count 3 --shard-index 0`，另外两个进程分别使用索引 1、2，且各用独立 journal 路径。分片只划分模型任务，不共享学习权重、优化器或随机状态；是否并行由实际 GPU 显存和 CPU 预算决定。默认仍是单进程顺序执行。

规划器的全部 15 个分子式任务固定共享 `MODELS_ROOT.parent/formula_universe_cache`，避免重复枚举同一观察谱图的分子式候选。默认从头训练分子式网络；明确传入 `--formula-init-from-retriever` 才会为每个任务附加匹配排除集合的检索权重作为谱图塔初始化。此选项不会缩短配置中的训练步数。可选 `--graph-cache PATH` 将已验证的只读机械图字节缓存传给检索任务。

## 分子式队列、真实召回评测与样本库清理

```sh
python scripts/run_stage3_formula_plan.py \
  --plan /root/autodl-tmp/casmi26/stage3/plan/training_plan.json \
  --journal /root/autodl-tmp/casmi26/stage3/plan/formula_queue.json \
  --evaluate-single-folds \
  --evaluation-output /root/autodl-tmp/casmi26/stage3/formula_cv \
  --cleanup-examples
```

该驱动顺序调用实际分子式 CLI；支持与检索驱动相同的任务筛选和分片。需要谱图塔初始化的任务必须先有对应排除集合的正式 NN 权重。已完成模型只有在实际权重、完整训练步数、配置、审计、原始/缓存哈希、样本清单及可选初始化源 SHA 一致后才跳过。未完成任务必须有真实优化器状态和完整样本 SQLite，随后通过 CLI 的 `--resume` 继续。

`--evaluate-single-folds` 对五个单折模型逐折推理实际 250 个查询，再核对报告中的真实折 ID、明细 fold 和重算召回指标。仅全部五折都有匹配检查点的有效报告时，才写出 1,250 分子的 `five_fold_formula_recall.json`；折对模型无需额外的单折召回报告。只有选中任务完成、尚缺其他折时，journal 明确记录五折聚合未完成。

`--cleanup-examples` 默认关闭。启用后，在再次完整验证正式 CF 模型之后，且已执行所请求的单折评测，才删除该输出目录下的 `examples/formula_examples.sqlite`、`-wal`、`-shm` 三个精确文件。数据库 SHA 必须匹配检查点所绑定的原样本清单；清理拒绝重定向的目录和符号链接。检查点、优化器状态、审计、训练索引、训练/召回报告及原 `formula_examples_manifest.json` 均保留。额外的 `cleanup_receipt.json` 和 journal 记录原 SQL SHA、清单 SHA、检查点 SHA 与释放字节数。共享的 `formula_universe_cache` 不在清理范围内，未完成训练的样本库也不会删除。

正式 CF 推理、CV 和发布验证只需要权重、审计及保留的样本清单，不读取训练 SQLite。为控制峰值磁盘占用，应按一个上下文的准备、训练、评测、清理顺序推进，而非预先同时保留十五份大型训练 SQLite。

## 发布输入和具体 bundle spec

训练仍在运行时，可执行 `scripts/prepare_stage3_release_inputs.py --root ROOT --output ROOT/release --plan-only` 写出具体 `release_spec.json`。计划模式不读取或生成生产候选，不声称 CV 或 bundle 已就绪；缺失模型、报告、wheel 和许可证映射会明确列出。

真实严格 CV 完成后去掉 `--plan-only`。工具先验证同一 raw/meta 的选择报告，再从所有 `is_clean` 行去重原始 `normalized_smiles`，通过已验证的机械身份缓存取得官方 key 和规范中性质量，只保存三列生产控制表。它不读取折黑名单或验证真值文件，保留原候选控制中的低质量范围结构和不同原始 SMILES 表示。

默认 CV 路径是 `ROOT/stage3/oof/stage3_oof_results.json`，公式报告是 `ROOT/stage3/formula_cv/five_fold_formula_recall.json`，两个生产模型位于 `ROOT/stage3/models/production/{retriever,formula}`，wheelhouse 是 `ROOT/release/python313/wheels`。实际路径可用 CLI 参数覆盖。

工具复制与实际 CV SHA 完全相同的候选清单并设为只读；必须在附加生产嵌入前捕获原清单。Stage 2 配置来自已提交的全 OOF Class 1 生产拟合，移除说明性 wrapper 字段后保存，绝不平均五折 Stage 2 配置。Stage 3 融合权重则使用打包器规定的 Nested OOF 推导方法。

许可证映射按实际目录来源匹配、校验已捕获的 sidecar 文件或明确标记的 reviewed license record。训练集若只有 `reviewed_sources.json` 的私有比赛许可审查记录，报告会明确标为审查记录，不声称已捕获完整规则条文。此步骤只准备输入；最终模型、嵌入、证据、Python 3.13 wheel 和实际推理仍需由 `prepare_stage3_bundle.py` 等正式入口完整核验。

## NN 完成后自动提高 CF 并发

`run_stage3_formula_schedule.py` 是仅使用标准库的父调度器，默认排除独立阶段中的 `fold_0_formula`。每个子任务仍调用上述严格 CF 驱动，因此训练配方、来源验证、真实召回与清理条件都不改变。

```sh
python scripts/run_stage3_formula_schedule.py \
  --root /root/autodl-tmp/casmi26 \
  --plan /root/autodl-tmp/casmi26/stage3/plan/training_plan.json \
  --session-dir CURRENT_GUARDIAN_SESSION \
  --output-dir CURRENT_GUARDIAN_SESSION \
  --journal CURRENT_GUARDIAN_SESSION/formula_schedule.json \
  --exclude fold_0_formula
```

`CURRENT_GUARDIAN_SESSION` 必须替换为当前守护会话目录。默认监控 `retriever-shard0.pid.exit`、`retriever-shard1.pid.exit`、`retriever-tail-parallel.pid.exit`；也可重复传入 `--nn-phase ID` 或 `--nn-exit-file PATH`。三者尚未全部成功时最多 1 个 CF，全部为 0 后最多 3 个；第三个还要求数据盘空闲严格大于 32 GiB。任一 NN 非零即失败，空间下降只阻止新任务，不中止已有任务。

每个 CF 任务还要等自己的初始化 NN 权重和正式训练报告就绪，并核对权重 SHA 与排除折范围。子任务有独立日志、journal 和进程组；队列失败或取消时仅终止本调度器创建的组，经过有限宽限期后清理仍存活的准备工作进程，不会因为组主进程已经退出而漏掉后代。父日志只输出事件类别和路径，原始子日志保留在远端 `.log` 文件中供守护归档，不向父输出打印原始失败尾部。

评测清单的 `identity_cache` 直接来自规划器已有的 `--identity-cache` 参数，用于共享已验证的机械身份映射，不改变训练命令、训练计划签名或折排除规则；默认离线/生产推理不启用该 CV 适配器。
