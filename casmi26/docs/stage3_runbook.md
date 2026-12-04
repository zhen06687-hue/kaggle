# Stage 3 接续运行

当前交付是可测试的准备代码；完整生产构建、分子式训练和五折推理尚未完成，详见状态报告。AutoDL 的调用和结束后关机已获得用户持续授权。

控制面使用独立环境安装 `requirements_stage3_control.txt`。模型测试环境是 Python 3.12.14 / PyTorch 2.15.0+cpu / RDKit 2026.03.3；这不代表 Python 3.13 Kaggle 离线包已经通过验证。GPU 环境依赖由 `requirements_stage3_models.txt` 声明，必须在远端验证 CUDA/BF16。

先检查远端 cgroup 的 CPU/内存限额、持久化盘和真实 CUDA 状态。不得用宿主机 CPU 总数决定进程数。大文件、虚拟环境、缓存和权重都放在 `/root/autodl-tmp/`；设置 `PIP_CACHE_DIR`、`HF_HOME`、`TMPDIR`。学术加速只在适用站点使用；本轮发现 Kaggle 经过该代理明显变慢，默认网络的 API 检查成功。

```sh
python casmi26/scripts/fetch_stage3_sources.py --root /root/autodl-tmp/casmi26 --plan casmi26/configs/stage3_acquisition.json --official-manifest casmi26/artifacts_manifest.json
python casmi26/scripts/check_stage3_readiness.py --root /root/autodl-tmp/casmi26 --manifest casmi26/artifacts_manifest.json --output /root/autodl-tmp/casmi26/readiness.json
```

下载器从环境读取 `KAGGLE_API_TOKEN`；也支持权限 0600 的临时令牌文件并在结束时删除。来源采集清单有许可旁证、实际 SHA-256 和 complete/partial 状态。原始数据 SHA 必须与原 Stage 1 清单一致。只下载 raw 文件不会生成 32 个 processed/CV 文件；它们需要单独重建或恢复，并逐一核对。

候选构建前，解压 COCONUT 到 CSV，按实际字段为各输入生成 reviewed source manifest（包括路径、SHA、许可 URL、审查日期、训练及分发条件）。模板由 `candidate_db` 文档描述；不得只填一个“已批准”布尔值跳过许可审查。

```sh
cd casmi26
python -m src.retrieval.candidate_db --sources /root/autodl-tmp/casmi26/reviewed_sources.json --output /root/autodl-tmp/casmi26/candidate_db --workers 8
python scripts/train_stage3.py --help
```

`--workers 8` 仅是示例，须按真实内存和 CPU 预算调整。`--max-records` 永远记录为开发限制，不能据此宣称千万级。所有五折评测必须保留该折禁止候选键和原候选对照；各折分子编码器与预计算嵌入也必须独立，不能跨折复用监督模型。

对训练任务使用控制面的 `try/finally`：拉取并脱敏错误日志，执行所选远端的 `/usr/bin/shutdown -h now`，连续验证 SSH/Jupyter 不可用，再记录状态和推送 Git。任务结果报告必须区分命令执行、服务断开与平台电源/计费证据。不要对控制面本机调用 shutdown。不得自动向比赛提交。

可使用 `scripts/run_autodl_job.py --command-file YOUR_REMOTE_SCRIPT --output LOCAL_REPORT_DIR` 执行已准备的远端脚本。该控制器在成功、异常或 SIGTERM/SIGHUP 中均先尝试回传脱敏日志，再调用显式远程关机与连接核验；返回码同时要求任务成功和关机核验通过。

## 本轮中断后的恢复

`core-catalog-benchmark` 是作业计时脚本返回127，修复配方在 `scripts/jobs/benchmark_core_catalog.sh`。原会话日志保留失败，不应直接把失败记录抹掉。新会话只排入尚未完成的基准和训练smoke等阶段，先同步修复配方；无需重跑35项已核验的Stage1或两个缓存。只有持久化数据/代码哈希匹配时才复用。`--resume`用于接管有效活动任务，遇到已有失败阶段会拒绝隐式重启。

用户已持续授权调用AutoDL并结束后关机。当前SSH/Jupyter仅能控制运行中的实例；完全自动开机还需要平台管理API凭证及实例ID。连接断开与网关404只是服务观测，不可自动充当平台电源或计费证明。
