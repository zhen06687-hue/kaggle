# Stage 3 准备与资源阻塞报告

2026-12-04（Asia/Shanghai）。当前状态：`STAGE3_GPU_SMOKE_INTERRUPTED_SETUP_ERROR`。用户在本轮明确选择调整资源后再完整构建，并持续授权直接使用 AutoDL、结束后关机。本报告不包含新的模型 CV 或排行榜分数。

已通过配置的 Jupyter HTTPS/终端通道执行远端命令。直连 SSH 失败，CONNECT 后 SSH banner 读取失败；连接地址、口令及令牌不记录在本报告。远端确认 `/root/autodl-tmp/` 持久化盘存在，可用约 161 GB；初始无历史 Stage 1 数据，无 `/dev/nvidia*`，`nvidia-smi` 无执行权限，PyTorch `cuda.is_available()` 为 false。cgroup 实际限额为 **0.5 CPU 核、2 GiB 内存**，不能将 `os.cpu_count() == 208` 当作已分配的算力。因此本轮仅下载和校验输入、开发代码及运行 CPU 测试；未启动全量 Stage 1 重建、候选库规范化或 GPU 训练。

## 已实现并验证的准备工作

- 远程执行器支持 SSH、HTTP CONNECT、Jupyter 回退，分块文件传输、后台任务与监控。日志统一脱敏，Git 检查实际暂存 blob；包括配置的主机地址、Jupyter URL、SSH 口令和 Kaggle 令牌。
- 候选库采用 SQLite 磁盘去重及排序，再生成 mmap 数组；官方 RDKit 2026.03.3 `Canonicalize` 身份、合法元素、140–1200 Da、中性单组分、压缩 Morgan/MACCS 指纹、来源标志及 NP 分数。每折必须加载 Class 3 禁止键，支持原候选与扩展候选对照视图。未构建生产索引；没有宣称达到千万分子。
- 分子式枚举器有质量窗口、价态/RDBE 过滤及明确搜索预算；超预算会报错，不返回伪装成完整的候选集合。分子式排序网络已实现；全元素高质量枚举性能及完整分子式训练仍待完成。
- 谱图编码器、跨谱集合聚合、2D GINE 图与多尺度指纹编码器、同质量/分子式负例及多任务损失已实现。FP32 eval 的 batch 1/32 嵌入及指纹 logits 不变性测试通过，覆盖长短悬殊谱图和恶意 padding。
- 训练数据读取只缓存观测字段，折内训练排除验证分子官方身份别名及相同谱图。训练器提供 GPU BF16、两阶段域训练与 smoke 入口；CPU 测试不能证明 GPU 执行或训练质量。
- 独立就绪检查器逐一核对原清单 35 个文件，区分缺失与哈希不符。只有原始数据、Stage 1、完整候选库和实际千万行证据全部通过才允许标为 `STAGE3_DATA_READY_FOR_GPU`。

## 数据来源与缓存

来源许可、版本、下载地址及可验证校验和见 [数据源审计](../docs/stage3_source_audit.md)。采用 COCONUT CC0、LOTUS CC BY 4.0、NPAtlas **2024_03** CC BY 4.0、ChEBI CC BY 4.0，以及提供方声明 MIT 的固定 MassSpecGym 4M 检索池。HMDB 与新版 NPAtlas 的非商业限制不能视为无条件开放，默认排除。相关来源的重叠意味着下载行数不能证明千万级独立候选。

实际获取结果、SHA-256 和远端就绪状态将归档在 `reports/stage3-20261204-preparation/`。数据及临时文件位于远端 `/root/autodl-tmp/casmi26/`；私有训练结构和压缩包不进入 Git。此次采集不改变原 `artifacts_manifest.json`，也不把原始数据下载等同于 Stage 1 重建完成。

## 未完成的验收项

完整 Stage 1 哈希对齐、千万级合规候选构建、GPU 两分钟 smoke、完整分子式训练、五折检索训练与两组候选库评测、Nested OOF 融合、全库模型嵌入、Python 3.13 离线推理包及 400 分子断网测试均未完成。未生成模型权重或 OOF 分数，未调用 `kaggle competitions submit`。Stage 2 已验证基线仍为 **MRR@25 0.20375135975135975**。

后续算力满足条件后，应先使用 `scripts/check_stage3_readiness.py` 查看缺失项，重建并核验 Stage 1 与候选索引，然后补齐分子式训练/评测及正式离线推理集成。当前训练器的单折损失和权重不能直接视为完整 Stage 3 评测或部署交付。

## 本轮收尾证据

本轮完整回归 **390 passed，0 skipped**，含真实官方 v14 Notebook AST 一致性。另以固定版本 NPAtlas 的前 100 条真实记录做开发限额 smoke，得到 98 个通过过滤的唯一结构，索引哈希通过；这不是生产候选库。测试、来源缓存及远端关机证据归档在同目录运行记录。只在实际取得关机证据后更新 `autodl_shutdown_verified`；网络断开本身不能证明计费后台状态。

本轮实际获取完成：官方压缩包与五个外部结构快照合计 3,945,163,344 字节；官方三个 raw 文件哈希全部与原清单一致，六份来源许可/版本旁证齐备。完整 Stage 1 检查仅 3/35 文件存在，另外 32 个 processed/CV 文件缺失，候选生产索引未构建，因此仍为 `STAGE3_DATA_NOT_READY`。

北京时间 2026-12-04 07:51:53 发出 `/usr/bin/shutdown -h now` 后终端连接丢失；后续 15 轮探测中 SSH 不可达，Jupyter 显示 AutoDL 网关 404。严格核验器将 404 记为未知，不把它当作平台已关机或停费的证明。因此当前 `autodl_shutdown_verified: false`，不是停机验收通过；平台电源状态仍待确认。临时 Kaggle 令牌已删除。AutoDL [官方文档](https://www.autodl.com/docs/save_money/)支持使用完整路径 shutdown 作为任务后关机命令，但没有为此 404 提供电源状态保证。

用户随后报告已重新开机、连接信息未变。完整 Jupyter 链接、带随机参数的 `/api/status` 及文档中的 `/jupyter/api/status` 均返回同一 AutoDL 网关 404，SSH 两种通道也未恢复。当前接续状态为 `STAGE3_WAITING_FOR_REMOTE_RECONNECT`，未核实重启后的硬件，不把上一轮连接观测当作当前实例电源状态。


## GPU 接续实测与本轮中断

用户提供新的直连入口后，实测为 RTX PRO 6000 Blackwell 97,887 MiB、22 核与110GiB，PyTorch2.8.0+cu128。全量 Stage1 重建耗时约6.3分钟，35个文件全部与原SHA一致；观察缓存2,539,608谱图/201,328,932峰/11,053空谱，机械身份缓存277,566条且0无效结构，六个候选输入与私有分发范围准备完成。

实际GPU、FP32、6层512维编码器的batch1/32测试：嵌入最大绝对差1.1920928955078125e-7，指纹logits2.0265579223632812e-6，均低于1e-5。硬件BF16矩阵检查通过。分子式训练/评测与检索严格NestedOOF代码、身份缓存与加权采样优化均已补齐并通过CPU测试；这不代表已完成真实训练。

`core-catalog-benchmark` 因作业脚本误用未安装的 `/usr/bin/time` 返回127。这是控制脚本缺陷，现已改为不依赖外部程序的Bash内置 `time`，并将完整非秘密作业配方保存到 `scripts/jobs/`。控制器归档了所有活动任务日志后发出关机命令；同时运行的 `retriever-gpu-smoke` 因此中断，没有2分钟smoke通过记录、正式权重或CV成绩。全部准备数据留在持久化盘。关机服务连接已断，缺少平台API仍不能独立证明电源/计费状态，严格字段继续为false。完整控制器记录见 `stage3-20261204-gpu/session.json`。

当前来源名单去重前也不足约600万。已另审计了998,957个合规来源且关联生物测定的PubChem候选，以及15,303,594个广泛专利化学候选的查询；它们的规范化去重数量尚未测定。专利结构不能冒称天然产物/代谢物，也未自动混入核心库。详见来源扩展审计。千万级门槛未通过；当前不能标记STAGE3_COMPLETED。
