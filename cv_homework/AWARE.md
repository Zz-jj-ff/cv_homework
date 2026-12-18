# P2 轻量修复实验

在 RoboTwin 目录运行。默认使用 Sol，设置 OBJECT_MODEL=qwen 可切到本地服务。SIM_GPU 选择仿真卡。先检查空闲卡。

```bash
./cv_homework/run_aware.sh --dev plan
SIM_GPU=0 ./cv_homework/run_aware.sh --dev run --task stack_blocks_two --scenes 1
SIM_GPU=0 ./cv_homework/run_aware.sh --dev run --interval 30
./cv_homework/run_aware.sh --dev status
./cv_homework/run_aware.sh --dev report
```

开发集每任务 4 场景。重跑跳过完成项。去掉 --dev 进入独立的正式集，每任务 20 场景。冻结清单在 aware/frozen.json。开发结果保存在 outputs/aware_sol_dev。

五组共用首次程序、初始图像侧别提示、合法双臂顺序规范化、执行器与视觉效果检查。Contract 为本批对照，不能直接替代 P1 数值。Full 对比 NoArm、NoGuard、NoCause 分别测修复时的手臂提示与换臂工具、执行历史保护、依赖回溯。不能单独归因初始提示或指令规范化。

- 图像侧别只作提示。堆叠和按铃允许模型整体交换左右臂，坐标偏移不自动镜像。交接和双瓶保留原角色限制。
- ledger.json 记录 supported、ran、suspect、halt、unseen。视觉支持仅软提示。精确重复至历史运动失败位置的前缀会被拒绝并写入 blocked.json，占用一次尝试。允许改动上游。
- feedback.json 中的 upstream_hypotheses 是上游可能原因。核对 verified.json 与 execution.json 判断实际修改及结果。
- 仅对同一步并行左右臂做规范化。仍检查共享物体、目标冲突、依赖和代码一致性。

K=3，每个场景最多一次共享生成及五组各两次修复。历史轨迹回放只验证逻辑，不能计入真实恢复率。
