# 同一首稿在两个堆叠场景中的修复

首表图片均为仿真头部相机原始末帧，成功与否取自 RoboTwin 判定。两个种子的首稿均为双手同时抓取，右手将红块放到中心，左手将绿块放到红块上。下表中的第二、三轮分别为第一次和第二次修复。

| 场景 | 首稿 | P3 第二轮 | P3 第三轮 | P3Blind 第三轮 |
|---|---|---|---|---|
| 89009 | ![失败](../evidence/final7/frames/89009_initial.png) | ![失败](../evidence/final7/frames/89009_P3_2.png) | ![成功](../evidence/final7/frames/89009_P3_3.png) | ![失败](../evidence/final7/frames/89009_P3Blind_3.png) |
| 89007 | ![失败](../evidence/final7/frames/89007_initial.png) | ![失败](../evidence/final7/frames/89007_P3_2.png) | ![失败](../evidence/final7/frames/89007_P3_3.png) | ![失败](../evidence/final7/frames/89007_P3Blind_3.png) |

## 89009 · P3 第三轮成功

[完整输入、回复与动作记录](../evidence/final7/records/stack_blocks_two_89009.json)。下表是实际送给模型的头部图像，动作从 0 编号。

| 已执行动作 | 动作前 | 动作后 | 诊断与下一轮结果 |
|---|---|---|---|
| 首稿 2 放绿块 | ![initial/action_002_before_cam_head.png](../evidence/final7/records/rgb/0505730f5572691d4ab09e9a450bd80874f82437cfc1674543bad7b3331405af.png) | ![initial/action_002_after_cam_head.png](../evidence/final7/records/rgb/9c26a3e286065f8799b5c02acefc502ff49b5cc60849546555ee5953b62bb5da.png) | 绿块投影偏右，红块可能移动，中置信度。右手增加竖直撤离，左手改相对放置，仍失败。 |
| 第二轮 3 放绿块 | ![P3_2/action_003_before_cam_head.png](../evidence/final7/records/rgb/23a8d270b3df2b72b132cbc819f6af46f3203b43696f0fc02710c0620500726c.png) | ![P3_2/action_003_after_cam_head.png](../evidence/final7/records/rgb/c69bf5e56eb8bbd08dac0d08a8c238b439282c3b6a27a3f59d6ff87a228798af.png) | 支撑关系未知，低置信度。依赖分析提示右手仅竖直撤离。改为相对撤离后成功。 |

第二轮已经引入相对放置，第三轮保留该操作，只修改右手的撤离动作。模型给出的理由是避免右手妨碍绿块落到红块上。这个改动与模型的解释一致，图像不能证明一定发生了碰撞。

```diff
  grasp left green & grasp right red
  place right red center
- retreat right z=0.12
+ retreat_relative right red distance=0.18 z=0.12
  place_relative left green red clearance=0.1
```

## 89007 · 两次修复仍失败

[完整输入、回复与动作记录](../evidence/final7/records/stack_blocks_two_89007.json)。下表是实际送给模型的头部图像，动作从 0 编号。

| 已执行动作 | 动作前 | 动作后 | 诊断与下一轮结果 |
|---|---|---|---|
| 首稿 2 放绿块 | ![initial/action_002_before_cam_head.png](../evidence/final7/records/rgb/291a5bae612f04b77f7217418b7d065e358adbdb377f2cd04b3d0edbd313ae4d.png) | ![initial/action_002_after_cam_head.png](../evidence/final7/records/rgb/4e9d03d78e1959c243ea63f7c307b8272212966ac1d1b9018914aaadee5fc3c4.png) | 遮挡或颜色歧义，低置信度。增加竖直撤离，保留普通放置，仍失败。 |
| 第二轮 3 放绿块 | ![P3_2/action_003_before_cam_head.png](../evidence/final7/records/rgb/95f95ed724d58a1c21032cf13d7ec70cbb336cfd869d08eda7d4663df82a7c5f.png) | ![P3_2/action_003_after_cam_head.png](../evidence/final7/records/rgb/40229ed77a608facbda73f6b8bb5ce176fb25fcfdb8047894fcb0a63ba646732.png) | 支撑关系未知，低置信度。改为相对撤离，仍失败。 |

第二轮同样先引入竖直撤离，第三轮改成相对撤离，但最终仍然失败。该程序保留普通放置。两个场景的初态和程序都有差别，无法凭这两个样例认定相对放置是成功的必要条件。

```diff
  grasp left green & grasp right red
  place right red center
- retreat right z=0.15
+ retreat_relative right red distance=0.18 z=0.15
  place left green red
```

在 [attempts.csv](../evidence/final7/attempts.csv) 按 seed 和 folder 查找各轮完整指令，在 [patches.csv](../evidence/final7/patches.csv) 查找模型理由、实际补丁和执行阶段。示例经事后挑选，用于解释机制。总体效果以 [全部 80 个场景](../evidence/final7/instances.csv) 为准。
