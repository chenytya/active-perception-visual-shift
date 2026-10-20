# 项目路线图收尾（2026-10-12）

用户明确要求完成项目路线图，并确认第三阶段 INSPECT_FEATURE 指关键结构可见性。
采用 subagent-driven-development 的实现/独立复核路径。单次有限实验，RSI 仍关闭。

## 阶段一、二：冻结模型的完整鲁棒性评估

- 来源：issue3_bc_oof_v2_20261008/oof_bank，保留 BC round1_cost0，
  PPO ppo_bc_pilot_20261011/selection.json 中 seed 11/23/37 的 best。
- 保留骨干、类别/实例划分、视角、四观察预算、0.7000000000000001 门槛、
  平均概率融合、位姿/距离定义和已有检查点，不用测试结果调整任何参数。
- 新补 BC vanilla/uncertainty/history 各三种子：与保留 full BC 使用同一份
  entropy-cost0 示范、mean/std、hidden128、1 epoch/27 更新。避免拿旧 cost0.05
  示范的消融模型与新 full 混比。full 直接复用已有三种子。
- 评估 FRONT-only、random(3)、coverage、oracle、四种 BC(12)、PPO(3)：
  21 个方法/种子组合；val 120×21=2520，test 360×21=7560，共10080次。
- 测试的正常、低光、遮挡各120场景，12个训练未见实例；三条件的起点、相机、
  物体姿态逐项配对。此测试库以前已评估，称重复基准，不称首次独立验收。
- 指标：准确率/F1、观察数、Success@1/2/4、米/归一化成本、utility(.02)、
  熵下降、ECE/NLL、未解决率、错误置信停止/主动STOP/预算、oracle一致率/regret，
  按类别/实例/种子、条件配对掉点、训练样本和时间。oracle有未来特权。
- 保存选择冻结凭据在第一次 test 回放前。所有输入/代码/配置/模型都有SHA。

## 阶段三：关键结构检查的全实例、小规模对照

- 类别目标固定：mug=把手；bottle=瓶口/瓶盖所在口部区域；can=罐顶/顶盖面；
  bowl=碗口与内侧开口；camera=镜头；laptop=键盘。
- 从原数据每个模型选 start_index=0。train36组、val12组正常；test12模型×3条件
  为36组。共84组、504候选RGB图，仍保留6/2/2实例划分。不是新增物体或新图片。
- 真实图片人工视觉复核二值标签：1=目标结构在该图中可辨认；0=隐藏、遮住或
  对比度/像素不足以清楚辨认。标签表保存原图SHA、目标、观察者、理由和审核图。
  不按 FRONT/TOP 名称推定可见性，也不以类别置信度当可见性真值。
- 全部6图都无可见特征的场景仍保留，报告可达成功上限和不可达条件。
- IDENTIFY 成功=终止识别正确；INSPECT_FEATURE 成功=至少一张已观察图的
  目标结构标签为1。INSPECT 不用类别置信度自动结束，也不以真值自动结束；
  由策略STOP或四图预算终止。IDENTIFY 保留原自动门槛。
- 输入仍为525 observed state；task-conditioned增加已知任务one-hot2，宽度527。
  task-agnostic同容量但任务两位始终零。两者均不输入实际类别、GT可见性、
  未来图或奖励。目标类型仅用于标签/奖励/报告，不作为策略真实类别输入。
- 两版本均从同seed已选PPO actor复制前525列，任务新增列初值零；critic初值零。
  同50updates×256完整回合，train组和两任务均匀采样，.02成本奖励，沿用PPO参数。
  GT仅用于训练终止奖励/评估，val选择每5update、iteration0可选；test冻结后评估。
- 三种子两版本6次训练。评估共同策略基线与两个任务策略、两任务、三条件，
  主指标按任务报告成功、成本、utility和终止，不能把分类准确率混为特征检查成功。
- 本阶段是504候选图、每模型一个起点的全实例pilot，不能声称全7200图都有特征标注。
  同验证反复用于开发、可见性为单观察者标签的限制要公开。报告负结果，不强行晋升。

## 交付和可视化

- evaluation/robustness.py、scripts/run_robustness_evaluation.py：同目标BC消融和完整评估。
- evaluation/roadmap_reports.py：条件/消融/失败图及相机真实路径（STOP不生成假位置）。
- data/feature_visibility_pilot.json：图像级可见性标注与来源。
- policy/task_views.py、policy/train_task_views.py、scripts/run_task_view_pilot.py：第三阶段。
- 对应行为/来源/配对/标签/无泄漏测试；独立复核、真实运行、复用与原文件不变。
- docs/project_roadmap_zh.md：按已验收证据更新路线图；旧报告保留历史，不把未来项划勾。
- 输出分别为 YCB_Camera_Demo/outputs/robustness_20261012 与 task_views_20261012，
  检查报告写相邻 checks。保留启动文件、日志、模型、指标、源数据索引与图。
- 在线 Isaac 控制作为独立集成项核验现有适配器和示例；若只能离线回放，报告明确。

## 执行记录

- 用户已确认全部核心阶段和关键结构目标，缺标签通过实际图像复核补齐。
- [x] Phase1/2冻结模型与公平消融的完整鲁棒性评估：9新BC、10,080回放。
- [x] 504图标签、源哈希、审核预览和有效性核验：84组、60实例、6不可达场景保留。
- [x] Task-agnostic/conditioned代码、训练与匹配评估：6训练、76,800训练回合、408val/1,224test。
- [x] 在线识别集成smoke：18场景、27新RGB，11识别正确；不是正式在线性能/结构评估。
- [x] 可视化、文档一致性、源代码/模型/日志交付：完整测试387通过、独立结果复核通过。
- 分支push与精确提交CI的最终凭据保存于 `roadmap_20261012_checks/delivery.json`，不以本计划作为远程测试证据。
