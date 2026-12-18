# 实验记录与版本

## Final7 正式评测

每项任务 20 个新场景，分别为堆叠 89001–89020、双瓶 89021–89040、交接 89041–89060、按铃 89061–89080。所有场景均计入汇总。B1 是共享首稿，其他方法从同一首稿出发各有两次后续机会。

| 文件 | 统计单位与用途 |
|---|---|
| [report.md](final7/report.md) · [summary.json](final7/summary.json) | 原报告表格与机器可读汇总。删去本地逐场景 HTML 链接，精选末帧见[案例](../docs/cases.md) |
| [protocol.json](final7/protocol.json) | 原始运行协议、种子、模型别名、输入约束、技能卡片和源码哈希。端点仅保留摘要 |
| [records/](final7/records/) | 80 份 JSON，每个 trials 项包含完整用户消息、图片引用、原回复、程序或拒绝、可用的动作时间、诊断和差异。images 的 rgb 路径相对于 records，source 和 events 中的文件名用于关联原始轨迹。模型实际收到的 304 张不同 PNG 全部附上 |
| [attempts.csv](final7/attempts.csv) | 实际提交。每个场景的 initial 只计一次，方法名后缀 2、3 是两次后续机会 |
| [instances.csv](final7/instances.csv) | 每行一个场景和方法。first 是首稿成功标志，success 是最终成功标志 |
| [metrics.csv](final7/metrics.csv) · [pairs.csv](final7/pairs.csv) | 分任务、整体和置信区间，配对比较按任务与 seed 对齐 |
| [vision.csv](final7/vision.csv) · [first_edits.csv](final7/first_edits.csv) | 仅比较首次修复。没有可用动作图像时，视觉分支也可能传入 0 张图 |
| [patches.csv](final7/patches.csv) · [edit_types.csv](final7/edit_types.csv) · [edit_rates.csv](final7/edit_rates.csv) | 模型修改理由与程序差异。部分结构化单元格是 Python 字面量，读取时勿执行单元格内容 |
| [recovery_by_failure.csv](final7/recovery_by_failure.csv) · [transfer.csv](final7/transfer.csv) | 按首轮失败类型统计恢复，以及非堆叠任务的配对变化 |

原始记录使用 MPLib direct CLIK、等价角选择及三次平滑。引擎检查每次重置的三个初始相机图像哈希。相同 RGB 不保证所有隐状态和物理轨迹逐位相同。串行和并行阶段共享同一份结果台账。未发布原始网络日志、完整模拟器状态、模型权重、全部原图与视频。离线脚本可核验数字和文件间一致性，不能替代仿真。

## 历史结果

- [早期参数化技能四组对照](history/parameterized/metrics.csv) 使用另一批 80 个场景。
- [物体中心技能](history/object_skill/metrics.csv)、[P2](history/aware/metrics.csv)、[P3](history/p3/metrics.csv) 各使用 16 个开发场景。各目录同时提供 instances.csv 与 pairs.csv。
- 本目录顶层的 V9、V10、development 等表属于更早的探索。不同批次的种子、技能文档与执行器可能变化，不跨批合并计算配对提升。

## 发布版与原实验的差异

[原始冻结清单](manifests/) 逐字保留四个阶段的 frozen.json。发布版改用 CV_API_ENV 和 ROBOTWIN_PYTHON，移除了新增启动器中开发机的绝对路径。对应的四份发布清单仅更新各自 shell 启动器的 SHA-256。模型提示、评测 Python 源码、技能卡和种子不变。请勿将原实验输出目录直接用作新检出的续跑目录。

运行 `python3 repro/check_results.py` 可核对原协议、发布清单、提交明细和统计检验。安装脚本另在打过补丁的 RoboTwin 中验证依赖。开发辅助脚本 final7/audit.py、p3/replay.py、diagnose86003.py 依赖各自的本地历史输出，发布版未打包这些完整目录。

## 原始轨迹复核

公开包支持从模型回复重建程序、从台账重算统计、从存档程序重放仿真。另有两项维护操作需要原始完整轨迹，供保留了服务器原图的复核者使用。在已安装的 RoboTwin 根目录执行，下方 `release` 为本发布仓库的绝对路径，`raw` 为本批原始输出目录。

```bash
python -B "$release/repro/recheck_prompts.py" "$raw"
python -B "$release/repro/export_records.py" "$raw" ./records-audit
```

第一项从原多视角帧、执行事件和已有历史生成反馈并比较模型输入，不发起模型请求。第二项重新导出脱敏白名单字段和模型输入 PNG，输出目录必须尚不存在。JSON 中的 outcome 来自仿真器，仅用于事后核对。拒绝的程序没有仿真 outcome。历史版本的 run_param.sh、run_eval80.sh 和本地 Qwen3 服务仍含开发机默认路径，保留它们可核验冻结哈希。离线测试通过 ROBOTWIN_PYTHON 指定解释器，正式 Sol 评测不依赖这些路径。
