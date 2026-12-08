# Stage5 Kaggle 控制器 v3：Dataset v2 与首次 Notebook v1

`scripts/stage5_kaggle_code_control_v3.py` 是原 controller v2（`3ca5dd5c…04780`）的追加版本。它只在控制端使用，不上传 Dataset、不操作 AutoDL／浏览器／Git／电源。旧控制器、Notebook writer `cae7ffad…652cf7c`、独立输出验证器 `616f741d…6636b` 及旧工作目录保持原字节。

`DATASET_VERSION=2`、`DATASET_BASE_VERSION=1` 与 `DATASET_SOURCE=…/2` 贯穿输入检查、prepared 状态、Notebook metadata、原生 Save 请求、实时 READY／全文件清单、源码回读与公开摘要。**首次新 Stage5 Notebook 仍必须为 kernel version 1**；Save-and-run 的数值枚举仍为 1，没有全局把 1 改为 2。

控制器要求真实 `casmi26-stage5-private-dataset-ready-receipt-v2`、私有 Dataset v2、整数 `expected_base_version=1`，配合 `casmi26-stage5-stream-publisher-v2` inventory。所有正式包／叶路径／大小／SHA、当地完整 SHA、独立 GCS 大小／MD5 与最新平台清单验证继续严格执行。另须实际证明：

- `old_token_reuse_acceptance_proven_by_actual_version2_READY=true`；
- `delete_old_versions=false`；
- `original_v1_failure_and_journal_preserved=true`。

不固定复用或重传的资产个数，由 publisher 的真实交集决定。原 v1 provider READY 但解压后库存不匹配的结果，不能当作本控制器的 READY。未生成 prepared 状态的新工作目录若已有 Save／Submit 意图，控制器会先拒绝。

```text
python scripts/stage5_kaggle_code_control_v3.py plan
```

`plan` 与 `prepare` 默认不认证。Root 后续以实际新的 formal manifest／READY／inventory 原字节 SHA 参数调用 `prepare`，再向 `explicit_api_controller` 显式注入已认证 API；不在代码里填未来证明 SHA。实际新正式包仍用通用 `casmi26-stage5-loose-offline-v1` 契约，196 项科学源码保持实际 SHA 检查，Notebook writer 可以按原 347 文件 R8 inventory 单独绑定为包外控制端生成器，不能伪造为部署资产。

原生 API mutation、生成器和 at-most-once Save／CodeCompetitionSubmit 代码保持原 AST：歧义结果只读核对，不重复 Save 或 Submit；保护旧 Stage4 资源。未带版本的 GET 数据源只记录为平台投影，版本约束由实际 Save `/2` 请求、最新精确 v2 库存与运行时 formal manifest 证明共同确认。

公开三题双锁、隐藏全部真实测试分子完整推理、系统 CUDA Torch／不安装 CPU Torch wheel、GPU／断网参数、9 小时会话上限和 Python3.13 独立格式验证均保留。Public3 的 3 真推理＋397 格式保底不是隐藏 400 题实测；只作正式 CodeCompetitionSubmit，不上传保底 CSV 冒充完整预测。

测试使用小型 fixture 与 fake API。原生 SDK DTO 测试调用的也是 fake API，不产生真实平台资源。测试通过不是实际 READY、Notebook COMPLETE 或比赛成绩。
