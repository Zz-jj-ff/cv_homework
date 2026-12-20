# 堆叠修复与位置偏移

两个场景首稿相同。第一次修复都加入右手竖直撤离，堆叠仍失败。第二次复盘时，画面无法确认支撑关系，模型根据双臂共用放置区的提示，只修改右手撤离动作。

| 场景 | 首稿 | 第一次修复 | 第二次修复 | 无视觉修复末轮 |
|---|---|---|---|---|
| 89009 | ![失败](../evidence/final7/frames/89009_initial.png) | ![失败](../evidence/final7/frames/89009_P3_2.png) | ![成功](../evidence/final7/frames/89009_P3_3.png) | ![失败](../evidence/final7/frames/89009_P3Blind_3.png) |
| 89007 | ![失败](../evidence/final7/frames/89007_initial.png) | ![失败](../evidence/final7/frames/89007_P3_2.png) | ![失败](../evidence/final7/frames/89007_P3_3.png) | ![失败](../evidence/final7/frames/89007_P3Blind_3.png) |

- [89009 · 成功](../evidence/final7/records/stack_blocks_two_89009.json)　首轮检测到绿块投影偏右。第二次修复保留相对放置，右手增加 0.18 m 侧向撤离。
- [89007 · 失败](../evidence/final7/records/stack_blocks_two_89007.json)　首轮存在遮挡或颜色歧义。第二次修复保留普通放置，同样增加 0.18 m 侧向撤离，仍未成功。

## 后续改进 · 撤离时保持红块居中

| 89009 放下红块 | 右手撤离后 | 绿块放下后 |
|---|---|---|
| ![红块居中](../evidence/final7/frames/89009_placed.png) | ![红块左移](../evidence/final7/frames/89009_retreated.png) | ![在左侧堆叠成功](../evidence/final7/frames/89009_P3_3.png) |

红块在撤离期间向左移动，画面无法确认是否发生碰撞。任务描述要求居中，RoboTwin 成功判定只检查两块的相对位置和双手是否打开。后续可在开发集对比先抬升再侧移的撤离方式，并单独报告底块相对桌面中心的偏差。现有成绩沿用官方判定。

[89020 首稿](../evidence/final7/frames/89020_initial.png) → [第一次修复](../evidence/final7/frames/89020_P3_2.png) → [第二次修复后居中堆叠](../evidence/final7/frames/89020_P3_3.png)
