# 物体中心技能与视觉效果检查

所有命令从 RoboTwin 根目录执行。入口 run_object.sh 使用项目根目录 .object_tmp 存放运行时临时文件。Sol 复用个人目录内的 api.env，Qwen 使用当前节点的 8001 服务。先根据实际可用设备设置 SIM_GPU。开发和正式实验分开，不要根据正式结果继续调整同一版本。

## 顺序

```bash
cd /path/to/RoboTwin-cv
export SIM_GPU=6
./cv_homework/run_object.sh probe --seeds 81901 81902 81903 81904
./cv_homework/run_object.sh check
./cv_homework/run_object.sh --dev plan
./cv_homework/run_object.sh --dev run --task stack_blocks_two --scenes 1 --interval 30
./cv_homework/run_object.sh --dev run --interval 30
./cv_homework/run_object.sh --dev status
./cv_homework/run_object.sh --dev report
```

开发集每任务 4 个种子，共 16 场景，最多 176 次模型请求。单场景最多 11 次。Sol check 只核对本地配置，无计费请求。只看两个方法可加 --methods ObjectRGB Contract。需要过夜时从根目录执行下面命令，替换 GPU 编号。日志追加，重复运行同一批次会跳过已完成提交。

```bash
tmux new-session -d -s object_dev -c "$PWD" 'SIM_GPU=6 ./cv_homework/run_object.sh --dev run --interval 30 >> cv_homework/object_dev.log 2>&1'
tail -f cv_homework/object_dev.log
```

开发通过后执行正式组。每种模型 80 个场景，400 个组次，首轮共享后请求上限 880。正式种子 83001–83080，旧 Sol 81001–81080 不参与。Qwen 需先启动与原实验相同的本机服务，默认无 GBNF，以 JSON 对象、关闭 thinking 和同预算运行。两模型的首次生成分别进行，不能将模型间差异解释为同一首稿上的因果效应。

```bash
./cv_homework/run_object.sh plan
./cv_homework/run_object.sh run --interval 30
./cv_homework/run_object.sh report
OBJECT_MODEL=qwen ./cv_homework/run_object.sh check
OBJECT_MODEL=qwen ./cv_homework/run_object.sh --dev run --interval 30
OBJECT_MODEL=qwen ./cv_homework/run_object.sh run --interval 30
```

分别输出到 cv_homework/outputs/object_{sol,qwen}_{dev,test80}。保留 eval80 的单写锁、断点、请求缓存、超时和异常退出处理。旧 sol_watchdog.py 只监控旧实验，不接管新批次。tmux 只保障终端断开后继续运行。发生错误时看对应 worker.log，排除故障后重跑原命令。不要删除请求锁或旧输出。

## 独立执行器探针

object_skill/probe.py 不调用模型，不读取测试程序，只比较固定局部抓取、抬升、放置的可执行性。四个独立种子乘左右臂乘七种设置，共 56 次仿真，重复时跳过已有 probe.json。direct 为旧放置，rrt 使用原生 MPLib RRT 优先、失败仍可能回退 direct CLIK。staged 为保留抓取姿态的分段放置，yaw_plus 和 yaw_minus 相对 staged 各改变 0.25 rad，split_release 将松手独立成步，local_grasp 测试接触点局部偏移。看 outputs/object_probes/summary.csv 的 reset_consistent、planner_stop 与 returned，结合三路图像检查。返回 true 无法证明抓取或释放成功。该局部探针不作为 Agent 的策略示例或正式成功率。

## 五组与预算

| 方法 | 失败后允许的技能 | 执行后视觉 |
| --- | --- | --- |
| BaseBlind | 旧库 | 关闭 |
| BaseRGB | 旧库 | 原 Gate |
| ObjectBlind | 新旧库 | 关闭 |
| ObjectRGB | 新旧库 | 原 Gate |
| Contract | 新旧库 | 原 Gate 与效果检查 |

所有方法同一旧库首稿、相同初始观测、K=3、单轮一次模型请求，最多两图、6000 字符、512 输出 token、9 条指令。首稿被拒仍消耗预算。程序运行结束后才复盘。每次重置同 seed，检查三路初始图像哈希。一次宏动作可有多个原生动作，比较的是程序提交预算，不是完全等长的物理轨迹。不存在候选搜索或候选试运行。正式执行沿用 direct CLIK 和 V3 三次插值。静态检查覆盖参数、资源、支撑、依赖、重复程序、目标与补丁 AST 的一致性，无法保证真实持有或无碰撞。

## 运动接口

- grasp_relative ARM OBJ 用原生抓取规划。xyz 为物体朝向坐标系的偏移，分别限制 ±0.025 m，entry_x、entry_y 仅作用于预抓取点，限制 ±0.04 m。pre、depth、pos 继承旧值。
- hover、transport_relative、place_relative 均使用 ARM OBJ TARGET。参考物体水平朝向定义 XY，世界 Z 向上。堆叠以支撑物中心加两块半高为基准，原生 create_box 的 extents 已是半尺寸。命名目标通过原公开适配器约定解析。双瓶沿用功能点 0。目标 xyz 在参考系内各 ±0.05 m。yaw 是持物姿态绕世界 Z 的增量，±0.79 rad。clearance 高度 0–0.16 m，默认 0.07，hover 必须为正。slope 为局部 X 进场偏移与高度的比值，范围 ±1。
- 刚性抓取近似下，末端目标为 p_goal + Rz(yaw) (p_ee − p_anchor)，预放置点再增加 R_ref [slope·clearance, 0, clearance]。锚点是被操作物体中心或功能点。hover 只到预放置点且不满足终态。transport_relative 到位保持闭合，place_relative 到位追加打开。需要独立控制释放时使用 transport_relative 加 open_gripper。该变换不估计真实夹持力或滑动。
- retreat_relative ARM OBJ 沿末端远离物体的水平投影移动 0.02–0.18 m，可叠加上移 0–0.15 m。投影近零时沿本侧横轴向外。退避前要求空手。
- 无自动换手、无预设任务序列。尚未开放任意容器 inside 或完整 6D 抓取搜索。物体句柄、位姿与功能点由执行器内部使用，不发给模型。

## 视觉效果和复核

effects.py 在失败后按序检查头部 RGB 的颜色候选、相对夹指、上升、投影对齐、支撑物与释放前后移动。腕部光流和原有风险分量继续由 course7.review 计算。颜色、暗色夹指候选均为启发式代理；看不清时使用低置信或未知，不声称测量物理距离、接触或稳定性。Contract 选择原告警与更早效果异常的窗口，未告警保留末步。按铃只提供图像变化和动作预期。遇到动作返回 false 时所有组收到首个停止索引，之后的返回不作为有效动作。无视觉组不含执行后图像或视觉派生量。

输出中的 input_scope.json、feedback.json、effects.json、verified.json、execution.json 可按轮复核。报告含 Wilson 比例区间和配对 McNemar 检验，六项对比按范围 Holm 校正。recovery_by_failure.csv 区分静态拒绝、动作未完成、执行完未达目标等情况。edit_rates.csv 以相邻两轮均通过检查为分母，结构一致且参数改变算纯数值编辑。transfer.csv 的退步率分母是非堆叠配对中原方法成功的场景。五组只检验失败后修复，不检验首稿生成收益。代码与协议由 object_skill/frozen.json 记录，建议任何后续版本采用新目录与新留出集。
