# 贡献和来源

| 来源 | 使用范围 |
|---|---|
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) | 复用任务场景、相机、双臂 API、原生成功判定和 `code_gen/gpt_agent.py` 的请求入口。上游许可见 [RoboTwin-LICENSE](repro/RoboTwin-LICENSE) |
| [上游接口适配](repro/robotwin.patch) | 在固定提交上应用环境、规划器和机器人接口的本地差异。补丁含历史兼容代码，正式方法不做专家接管 |
| 第三方依赖 | SAPIEN 提供物理与渲染，MPLib 提供运动学求解，OpenCV 提供颜色连通域与光流，OpenAI Python SDK 连接配置的模型服务。版本见 [constraints.txt](repro/constraints.txt) |
| 项目方法 | 受限技能语言及 AST 校验、动作效果与依赖分析、按视觉证据选帧、有符号参数、联合动作阶段追踪、关节等价角处理、试次间代码修复 |
| 项目实验与工程 | 同一首稿配对、独立重置、请求台账、失败计数、断点续跑、统计检验、案例回放与发布核验 |
| 生成模型 | 实验中由服务别名 `gpt-6.1-sol` 对应的模型产生首稿和修复建议，执行结果由模拟器判定 |

## 思路来源

按课程材料列出的文献，Code as Policies 提供用代码组合操作的思路，CaP-X 提供交互式评测和视觉差异的参考，ASPIRE 和 Zero2Skill 是技能与经验研究背景。设计还参考了 OpenRUA、Fast-RUA、FlashRUA 的多视角观察和执行组织思路，以及部分序规划的前置条件与干扰分析。七组正式实验使用本仓库的实现，未在运行时调用上述研究系统、RoboMeter、专家程序或跨测试样本记忆。未复现这些论文的整套方法，不能把本项目得分当作与论文的横向比较。
