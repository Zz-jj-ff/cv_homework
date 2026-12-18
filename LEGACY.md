# 早期四组实验及环境说明

本页保留早期四组实验的环境、入口与回放说明。[返回七组正式评测](README.md) · [四组 Sol 结果](evidence/history/parameterized/metrics.csv) · [研究沿革](docs/研究与证据.md)

主实验比较四种修复方法。固定首轮程序和仿真初态后，交叉比较直接编辑与候选搜索、有无执行后图像。每个场景最多执行三次，使用 RoboTwin 原生判定。

[实验设计与参数](cv_homework/PARAMETERIZED.md) · [冻结协议](cv_homework/param/frozen.json) · [执行入口](cv_homework/param/run.py) · [评测引擎](cv_homework/eval80/engine.py)

| 任务 | 冻结的评测种子 |
|---|---|
| stack_blocks_two | 81001–81020 |
| pick_dual_bottles | 81021–81040 |
| handover_block | 81041–81060 |
| click_bell | 81061–81080 |

## 1. 准备源码

在本仓库根目录运行。脚本将 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) 检出到新目录，应用 [仿真补丁](repro/robotwin.patch)，从本仓库 HEAD 导出课程文件，核对 53 个冻结文件的 SHA-256。目标路径必须尚不存在。已有本地 RoboTwin Git 仓库时，可把其路径作为第二个参数，避免网络克隆。

```bash
bash repro/setup.sh ../RoboTwin-cv
cd ../RoboTwin-cv
```

以下命令均在新生成的 RoboTwin-cv 根目录运行。发布包仅包含三条精选仿真回放与开发摘要，不含完整资产、模型、环境、录像或原始输出目录。请按该版本 RoboTwin 的安装说明配置独立环境和资产，参考 scripts/requirements.txt、scripts/_install.sh 和 scripts/_download_assets.sh。可复用已经配置的兼容环境及资产。安装时从 repro/legacy/ 恢复 dagger_takeover/local_qwen3_vl_server.py 以校验旧版冻结哈希，本实验无需启动该服务。

开发机记录为 Python 3.10.20、PyTorch 2.4.1+cu118、torchvision 0.19.1+cu118、SAPIEN 3.0.0b1、MPLib 0.2.1、NumPy 1.26.4、OpenCV 4.10.0.84、SciPy 1.15.3、Pillow 11.3.0、OpenAI Python 3.5.0。上游 requirements 中的 SciPy 版本有差异。冻结脚本保留原路径默认值，请显式指定当前解释器。

[核心依赖参考版本](repro/constraints.txt) 记录开发机实测版本，未锁定全部传递依赖。仿真资产来自 TianxingChen/RoboTwin2.0 数据集，现有资产缺少可追溯的 revision。请记录实际下载版本。Qwen 权重来自 ggml-org/Qwen4-35B-A3B-GGUF，revision 为 `3491e7cd686ae33d406931faf76db98fc6cb9c06`。[校验表](repro/qwen.sha256) 采用 Hugging Face 缓存 LFS 对象名，在权重目录运行 `sha256sum -c /绝对路径/repro/qwen.sha256`。

## 2. 无模型检查

在**发布仓库根目录**激活已配置的环境，可一键检查新建目录。脚本报告版本偏差与工具可见性，执行下列单测、计划检查和三例四组无卡回放。不会验证 GPU 驱动实际可用性。

```bash
bash repro/smoke_test.sh ../RoboTwin-cv
```

后续命令切回 **RoboTwin-cv 根目录**。

激活 RoboTwin 环境后执行。plan 校验冻结配置并列出任务，单测使用模拟响应。

```bash
export ROBOTWIN_PYTHON="$(command -v python)"
./cv_homework/run_param.sh plan
./cv_homework/run_eval80.sh plan
python -B -m cv_homework.v10_dev status
python -B -m unittest cv_homework.param.test_skills cv_homework.param.test_legacy \
  cv_homework.eval80.test_batch cv_homework.test_v9 cv_homework.test_v10 cv_homework.test_course8
```

## 3. 本地多模态服务

评测需要同机的 llama-server，支持图片和 GBNF。使用已准备好的 Qwen4-35B-A3B Q4_K_M GGUF 及对应视觉投影文件。参考环境的 llama.cpp 提交为 aa16847d7c49c1094d076dc8e1cdd2413b485a98。可复用符合配置的服务。新启动时，先将 QWEN4_MODEL、QWEN4_MMPROJ 设置为本地文件路径，QWEN4_GPUS 设置为已分配的两张模型卡编号。模型卡与仿真卡分开。

```bash
CUDA_VISIBLE_DEVICES="${QWEN4_GPUS:?set GPU indices}" llama-server \
  -m "${QWEN4_MODEL:?set GGUF path}" --mmproj "${QWEN4_MMPROJ:?set projector path}" \
  --alias qwen4-35b-a3b-q4km --jinja --ctx-size 131072 --parallel 1 \
  --n-gpu-layers 999 --split-mode layer --tensor-split 1,1 \
  --host 127.0.0.1 --port 8001
```

## 4. 执行与复核

在评测终端激活同一环境。将 SIM_GPU 设置为已分配的独立仿真卡编号。check 仅检查本机服务。用 --dev 运行独立开发场景，正式评测支持中断后重跑同一命令。

```bash
export ROBOTWIN_PYTHON="$(command -v python)"
export SIM_GPU="${SIM_GPU:?set simulation GPU index}"
./cv_homework/run_param.sh check
./cv_homework/run_param.sh --dev run
```

### 正式评测（单独启动）

四任务各 20 个场景，共 320 组次，最多 720 次模型请求。仅在确认资源和课程模型额度后运行。沿用上一节环境变量。

```bash
./cv_homework/run_param.sh run --interval 30
./cv_homework/run_param.sh status
./cv_homework/run_param.sh report
python -B -m cv_homework.param_breakdown
```

开发输出在 cv_homework/outputs/param_dev，正式输出在 cv_homework/outputs/param_test80。历史 V9、V10 和七方法 eval80 的入口分别为 run_v9.sh、v10_dev.py 和 run_eval80.sh。离线审计脚本依赖相应的开发实验输出，需先生成记录。模型、图像和仿真运行条件可能影响数值结果。

上游代码许可见 [RoboTwin-LICENSE](repro/RoboTwin-LICENSE)。

## 5. 可选的无卡 Sol 回放

在生成的 RoboTwin-cv 中运行。内置 V9 开发集交接首败 601–603 的动作、精简日志和三视角仿真帧。预检只组装反馈，不读取密钥或调用服务。

```bash
unset CV_API_ENV
./cv_homework/run_sol_replay.sh --dry-run --seeds 601 602 603 --methods V9-no-vision V9 Direct-no-vision Direct
```

实际请求会将提示和所选帧发送给指定外部服务，可能收费。将发布仓库的 [配置模板](repro/api.env.example) 复制到仓库外的 ~/.config/cv-homework/api.env，填写获准的 HTTPS 接口和密钥，设置权限 600。仅加载自己信任的 shell 文件。以下命令最多请求一次。

```bash
export CV_API_ENV="$HOME/.config/cv-homework/api.env"
./cv_homework/run_sol_replay.sh --seeds 601 --methods Direct
```

结果位于 cv_homework/outputs/param_sol_replay。每例每方法仅生成一次修复并进行静态验证，不执行新仿真。Sol 使用 JSON 模式，没有本地 GBNF 和采样 seed，不计入正式 Qwen 对照。
