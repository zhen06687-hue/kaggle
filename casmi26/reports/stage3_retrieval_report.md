# Stage 3 远端调度与候选库开发检查点

日期：2026-12-04（Asia/Shanghai）。状态：`STAGE3_REMOTE_UNAVAILABLE`，未达到 Stage 3 数据就绪或训练完成验收。

## 实测阻塞及关机状态

配置中的 SSH 地址、端口、密码、Jupyter URL 和 Kaggle token 均存在；未输出其值。直连 SSH 连接被拒绝。HTTP CONNECT 返回 200 后，SSH 协议 banner 握手收到 EOF。Jupyter `/jupyter/lab` 跳转到登录页；建立会话 cookie 后，`/jupyter/api/status`、`/jupyter/api/contents`、`/jupyter/api/terminals` 仍返回 403。`/api/status` 的 200 是 HTML，不能视为有效 API 连接。

自动执行器实测全部通道失败，并以非零状态退出，见 [连接证据](stage3-20261204/remote_inspection.json)。当前无法判断 AutoDL 是无卡模式、有卡模式，还是连接信息已失效。**没有远程发送关机命令，`autodl_shutdown_verified=false`；连接失败不是停机或停费证据。** 用户需在环境设置更新连接信息。未在本地 CPU 容器启动深度学习训练。

## 已实现的检查点

- `runtime.py`：统一隐藏环境凭证、鉴权 URL、代理凭证及报错中的目标 IP；Git 发布前检查实际暂存 blob 的尺寸、数据/权重后缀和凭证值，防止工作区内容与暂存内容不一致时漏检。
- `autodl_remote.py`：SSH → CONNECT → 已验证 HTTPS 的 Jupyter 回退；SSH 已知密钥/显式指纹验证；API 基路径、会话 cookie/XSRF、终端命令封装、分块上传/流式下载与 SHA-256；后台任务日志和退出状态、进程失联与 PID 复用检查。底层网络异常仅保留安全错误分类。
- `stage3_readiness.py`：完整核验冻结清单中的 35 个文件，不接受不完整清单、重复目标、路径穿越或符号链接逃逸；硬件探测区分二进制缺失与驱动失败/超时。
- `candidate_db.py`：许可证据及输入 SHA-256、明确的来源与重新分发决定；中性母核、合法元素、140–1,200 Da 过滤；直接官方 Canonicalize 对最终序列化 SMILES 建键；有界多进程、磁盘去重和质量排序 mmap。存储 float64 质量、公式哈希、来源位掩码、float16 NP 评分与 533 字节 Morgan/MACCS 指纹。真实模型嵌入尚不存在。
- CV 原始/扩展两组均强制读取每折禁入表、原始候选与 Class 3 真值身份映射；重新计算官方身份，处理旧辅助键别名；原始组只允许原始字符串的官方身份。

## 数据和合规边界

[本地检查](stage3-20261204/local_readiness.json)实测：35 个必须文件全部缺失，哈希验证数为 0；冻结清单总量 3,275,896,407 字节，训练文件占 3,033,286,496 字节。没有远端文件观测，不能声称已经同步、恢复或校验成功。Stage 2 私有推理资产不包含原始/CV 真值，无法独立恢复原五折。

尚未下载真实外部结构 release，也未取得其实际许可证据；目前仅验证了构建器对作者选择的小型分子夹具的行为。来源位定义不等于许可审查通过。HMDB 在无兼容许可时拒绝接入；没有引入 NIST 数据。库的真实有效去重规模必须由构建后清单给出，不能从多个高度重叠数据集相加推断为一千万。

## 评测与验证

历史 Stage 2 真实 nested OOF MRR@25 为 **0.20375135975135975**，Class 1/2/3 为 **0.9122425103413697 / 0.017980672526127072 / 0.011928834489810098**，样本数为 263/495/492。这些是历史基线，不是 Stage 3 结果。

本次完整测试 **377 passed，0 failed，0 skipped**，结果以 [pytest.txt](stage3-20261204/pytest.txt) 为准。外部官方 metric-v14 Notebook 从 Kaggle 取回，SHA-256 为 `bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd`，与固定值一致；完整测试设置 `CASMI_OFFICIAL_METRIC_NOTEBOOK`，包含实际官方函数 AST 对照，无需执行 Notebook 安装代码。

未实现或运行公式网络、双塔 Transformer、padding 不变性、BF16 GPU smoke、五折模型评测、OOF 融合、400 分子 Stage 3 离线推理与部署打包，不能将基础设施单元测试通过当作这些任务通过。未新增 Kaggle 比赛提交。

## 恢复执行条件

在环境设置更新 SSH/Jupyter 可用鉴权并确认实例可执行命令后，重新运行检查工具；在启动任何重任务前实现并测试远端归档及 `finally` 关机守护。随后恢复/校验冻结数据，取得实际来源许可和下载证据，构建并测量全量候选库，再按真实硬件状态执行附件对应分支。源码、当前阻塞记录和操作说明可先归档，模型/数据始终不进入普通 Git。
