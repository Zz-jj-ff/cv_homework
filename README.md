# RoboTwin · 视觉反馈驱动的机器人代码自修复

机器人在一次执行结束后，能否从图像和日志判断哪里出了问题，再把诊断变成有效的程序修改？

在 RoboTwin 2.0 的四项任务、80 个独立场景中，首稿完成了 48 个。**P3 在最多两次修复中又完成了 22 个，最终成功 70/80（87.5%）。** 去除修复阶段的视觉反馈后为 60/80。两组差异全部来自堆叠任务。

[项目报告](REPORT.md) · [作业核对表](docs/assignment-check.md) · [贡献说明](CONTRIBUTIONS.md) · [统计表](evidence/final7/report.md) · [逐场景结果](evidence/final7/instances.csv) · [执行与补丁](evidence/final7/patches.csv) · [算法入口](cv_homework/final7/repair.py) · [复现实验](#复现实验)

## 两次修复后，绿块叠上了红块

| 首稿 · 放置红块时中止 | 第一次修复 · 堆叠失败 | 第二次修复 · 堆叠成功 |
|---|---|---|
| ![两块积木仍分居两侧](evidence/final7/frames/89020_initial.png) | ![双臂靠近放置区](evidence/final7/frames/89020_P3_2.png) | ![画面中央的绿块叠在红块上](evidence/final7/frames/89020_P3_3.png) |

三张图均为 [场景 89020](evidence/final7/records/stack_blocks_two_89020.json) 的头部相机原始末帧。第一次修复增加了双臂抬升和右手竖直撤离。程序执行完毕，堆叠仍未成功。

第二次复盘时，系统提示可能存在遮挡或颜色混淆，无法可靠判断绿块的位置。模型保留前面三个动作，让右手向侧方让开，同时调整左手放置绿块的接近高度。

```diff
  grasp left green & grasp right red
  lift left & lift right
  place_relative right red center clearance=0.1
- retreat right
- place left green red
+ retreat_relative right red distance=0.14 z=0.1
+ place_relative left green red clearance=0.1
```

这次修复同时改了两个动作，无法单独归因于其中一个。另见[只改撤离动作的成功与失败对照](docs/cases.md)。

## 自修复流程

1. **共用首稿**。模型读取任务、技能文档和初始头部、左腕 RGB。每个场景只生成和执行一次首稿，七组共享结果。
2. **定位失败**。[执行器](cv_homework/p3/runtime.py) 记录动作内部阶段。整轮失败后，[视觉检查](cv_homework/p3/evidence.py) 结合动作前后帧、物体颜色、相对运动与腕部光流，选出复盘位置。证据不足时保留未知状态。
3. **寻找可修改的上游动作**。[依赖图](cv_homework/aware/dependencies.py) 追踪持有、释放和支撑关系，同时检查另一只手是否可能占据操作区。异常出现的位置与需要修改的位置可以不同。
4. **编辑和重试**。模型直接改技能、参数或顺序。[参数转换](cv_homework/p3/semantic.py)、[AST 与依赖校验](cv_homework/aware/repair.py) 通过后，执行器在相同种子下重建场景，核对三个视角初始图哈希，并执行新程序。成功即停。无候选仿真搜索。

底层技能使用 RoboTwin 提供的对象绑定及规划接口。模型不接收仿真器内部位姿、关节、接触或成功判定实现。修复阶段模型最多接收两张头部图，腕部信息可通过视觉特征参与判断。

## 正式结果

固定模型名 `gpt-6.1-sol`，每项任务 20 个场景。B1 只计共享首稿，其余方法最多执行三轮。恢复率的分母为首轮未完成的 32 个场景。

| 方法 | 堆叠 | 双瓶 | 交接 | 按铃 | 成功率 | 恢复率 |
|---|---:|---:|---:|---:|---:|---:|
| B1 · 首稿 | 0 | 20 | 8 | 20 | 48/80 · 60.00% | — |
| B2 · 日志反馈 | 1 | 20 | 20 | 20 | 61/80 · 76.25% | 13/32 |
| B3 · 日志与末动作图像 | 3 | 20 | 19 | 20 | 62/80 · 77.50% | 14/32 |
| Resample · 无反馈重采样 | 0 | 20 | 9 | 20 | 49/80 · 61.25% | 1/32 |
| P2 · 上一版完整方法 | 3 | 20 | 20 | 20 | 63/80 · 78.75% | 15/32 |
| P3Blind · 修复阶段无视觉 | 0 | 20 | 20 | 20 | 60/80 · 75.00% | 12/32 |
| **P3 · 完整方法** | **10** | **20** | **20** | **20** | **70/80 · 87.50%** | **22/32** |

**视觉消融**。P3 对 P3Blind 为 10 胜、0 负、70 平。成功率差为 +12.5 个百分点，分层 bootstrap 95% 区间为 +7.5 至 +17.5 个百分点。双侧精确 McNemar 检验经同一范围六组比较 Holm 校正后 p = 0.0078125。P3 对 P2 的校正后 p = 0.0654。[全部配对结果](evidence/final7/pairs.csv)

**适用范围**。双瓶和按铃全部首轮成功，无法评估这两项的修复收益。两种 P3 在交接上均为 20/20。实验支持修复阶段整套视觉反馈在本批场景中的作用，不能单独归因于光流、某个相机或某条依赖规则。各组共享初始 RGB。Sol 未固定采样种子，重复请求可能获得不同程序。

## 不用 GPU 核对结果

在本仓库根目录运行，仅需 Python 标准库。

```bash
python3 repro/check_results.py
python3 repro/check_records.py
```

[逐次模型输入输出](evidence/final7/records/)包含全部 403 次请求的提示与回复、592 个图片引用和 1,744 条动作记录。脚本从 [403 次去重提交](evidence/final7/attempts.csv) 复核 560 个方法与场景组合、恢复率、30 个配对检验及汇总成本。[vision.csv](evidence/final7/vision.csv) 只比较**第一次修复**，最终成败请看 [instances.csv](evidence/final7/instances.csv)。原始实验共返回 403 次请求，计 575,041 个 token。分组计费统计含共享首稿，不能直接相加。

## 复现实验

本仓库提供 RoboTwin 的增量代码、补丁和精选实验记录。新跑实验另需仿真资产和获准使用的模型服务。核对已有结果不需要原始运行目录。

**1. 准备源码。** 从本仓库根目录执行。脚本使用已提交的 HEAD 导出代码，检出固定的 [RoboTwin 提交](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f)，应用 [环境补丁](repro/robotwin.patch)，校验五套源码清单。目标目录须为新目录，可用第二个参数指定已有 RoboTwin Git 仓库作为克隆源。

```bash
bash repro/setup.sh ../RoboTwin-cv
```

按照该提交的安装说明准备依赖与资产，参考 [开发环境版本](repro/constraints.txt) 和 [环境说明](LEGACY.md)。资产的原始修订号未记录。激活环境后，在发布仓库运行离线测试，无需付费请求。

```bash
bash repro/smoke_test.sh ../RoboTwin-cv
```

**离线复核存档程序。** 从发布仓库执行。前两条 Python 命令从逐次提交重算统计表和区间，再将全部存档回复重新编译并对比。后两条使用 GPU 和已安装的仿真资产重放成功与失败案例。均不请求模型。替换为可用 GPU 编号。

```bash
release="$PWD"
(
  cd ../RoboTwin-cv
  python -B "$release/repro/rebuild_metrics.py"
  python -B "$release/repro/rebuild_programs.py"
  CUDA_VISIBLE_DEVICES=0 python -B "$release/repro/replay_scene.py"
  CUDA_VISIBLE_DEVICES=0 python -B "$release/repro/replay_scene.py" --case stack_blocks_two_89007
)
```

**2. 配置模型。** 把 [配置模板](repro/api.env.example) 复制到仓库外的 `~/.config/cv-homework/api.env`，填写获准使用的 HTTPS 服务和密钥，权限设为 600。也可用 `CV_API_ENV` 指向其他可信的 shell 配置文件。切换到生成的 RoboTwin 目录。

```bash
cd ../RoboTwin-cv
export ROBOTWIN_PYTHON="$(command -v python)"
export SIM_GPU=0
./cv_homework/run_final7.sh check
./cv_homework/run_final7.sh plan
```

**3. 启动评测。** 以下命令会发送提示与选定图像，可能产生费用。请先确认服务、配额和可用仿真卡。完整批次最多 1,040 次请求。首次尝试可把 `--dev` 放在 `run` 之前，并追加 `--task stack_blocks_two --scenes 1` 使用独立开发场景。

```bash
./cv_homework/run_final7.sh run --interval 30
./cv_homework/run_final7.sh status
./cv_homework/run_final7.sh report
```

结果在 `cv_homework/outputs/final7_sol_test80/`，包括可浏览的逐动作轨迹。中断后重跑原命令可续跑。正式记录包含串行、双进程并行和串行续跑三个阶段。并行调度器曾在场景未完成时退出，推荐使用上述串行入口。耗时包含共享服务器资源竞争。[实验边界与调度说明](cv_homework/FINAL7.md)

## 代码与证据索引

- [正式评测](cv_homework/final7/) · [原始运行协议](evidence/final7/protocol.json) · [统计与发布说明](evidence/README.md)
- [物体中心技能](cv_homework/OBJECT_SKILLS.md) → [P2 执行感知](cv_homework/AWARE.md) → [P3 物理语义](cv_homework/P3.md)
- [从搜索到直接编辑的开发记录](docs/研究与证据.md) · [早期四组实验和本地 Qwen 配置](LEGACY.md)
- [RoboTwin 上游许可证](repro/RoboTwin-LICENSE)。[旧 Qwen3 服务脚本](repro/legacy/local_qwen3_vl_server.py)仅供冻结清单校验。安装脚本会将它放回历史路径，正式评测无需启动它。
