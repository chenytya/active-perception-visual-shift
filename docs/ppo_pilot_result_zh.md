# PPO 首轮结果（2026-10-11）

本次单次 PPO 训练和评估已完成，三个固定种子均运行 50 update。
按训练前预注册的验证 utility/准确率/F1/类别门槛，**PPO 通过，保留为开发候选**。
没有将其部署到线上，也没有恢复用户已关闭的 RSI 自动循环。

## 实际训练

Actor 从对应 seed 的保留 BC 完整复制 525→128→6，Critic 共享 128 隐层输出一个值。
冻结 ResNet、embedding mean/std、类别/实例划分、六视角图库、融合、自动置信阈值、
FRONT 初始观察和四张预算。GT 只进入训练终止奖励和指标；五个 observed 输入进入网络。
初始三个 actor 在 787 个验证决策状态的 logits 与 BC 逐值相同，Critic 为零。

奖励为 `最终预测正确(1或0) - 0.02 × 归一化移动成本`，完整回合采样、terminal GAE、
masked clipped PPO；实现依据 [PPO 原论文](https://arxiv.org/abs/1707.06347)。

| 种子 | 实际 update | 训练回合 | 选中 update | 验证识别率 | 验证 utility |
|---|---:|---:|---:|---:|---:|
| 11 | 50 | 12800 | 50 | 90.00% | 0.889935 |
| 23 | 50 | 12800 | 5 | 91.67% | 0.901844 |
| 37 | 50 | 12800 | 40 | 90.83% | 0.897393 |

训练总计 38400 个回合，均为 train。零动作的初始自动停止回合分别为
7570 / 7579 / 7439，记录真实收益但没有补造 PPO transition。
共 3960 次验证回放用于检查点选择，最终匹配对照另有 1320 次。
种子 23 的检查点较早，继续训练后的验证波动可见 comparison.png。
这些回合是现有场景的重复使用，不是新增独立物体。

## 全部 120 个验证场景的同条件对照

准确率、F1、观察数、成本和 utility 为种子均值；FRONT/coverage 是确定性一次。
随机基线沿用仅从合法移动中均匀抽样、共同门槛自动停止的定义，三种子 11/23/37。

| 方法 | 识别率 | macro F1 | 平均观察数 | 归一化成本 | utility | 错误主动 STOP 合计 |
|---|---:|---:|---:|---:|---:|---:|
| FRONT 后停止 | 80.83% | 80.31% | 1.000 | 0.000 | 0.808333 | 21 |
| coverage | 86.67% | 86.04% | 1.833 | 1.510 | 0.836458 | 0 |
| random（三种子） | 89.17% | 88.85% | 1.781 | 1.050 | 0.870660 | 0 |
| BC（三种子） | 89.72% | 89.41% | 1.650 | 0.725 | 0.882724 | 9 |
| PPO（三种子） | **90.83%** | **90.55%** | **1.564** | **0.597** | **0.896391** | 8 |

PPO 相比 BC：识别率 +1.11 个百分点，相当于相同场景的三种子 360 次回放中
多正确 4 次；平均少看 0.086 张，归一化移动成本下降约 17.6%，utility +0.013667。
三个种子的 utility 都提高，平均准确率/F1 不降低；各类准确率变化为
mug +3.33、bottle +1.67、can +1.67 个百分点，另外三类为零，全部晋升条件通过。

错误主动 STOP 总数从 9 降到 8，但 seed 11 从 3 增到 6；不能声称每个种子的
停止错误都减少。示例仍显示蓝色 mug 与 can 的混淆、透明 bottle 的错误识别。

## 质量核验和结论范围

- 本地完整 pytest **345 passed**；定向手算 GAE/clipping、动作屏蔽、零动作、
  初值 BC、精确恢复及损坏/来源变更拒绝均覆盖。
- 三种子全部 train 回合的 split、reward 总和、预算、视角不重复和 update 计数通过。
- 训练后的整批策略 KL 最大值为 0.00552 / 0.00550 / 0.00678，有限且低于 0.02。
- 完整入口再次执行只复用完成结果，40 个输出文件的哈希和修改时间未变。
- 12 个已记录旧来源文件的哈希与修改时间保持不变。RSI 为 PAUSED，用户 PAUSE 保留。
- 三个 best 均来自训练后 update，iteration 0 的 BC 初始化也参与了同规则选择。

这是反复使用验证集的开发结果，120 场景来自 12 个物体，36 个初始决策场景来自
5 个物体。本次没有测试集评估，未证明独立实例泛化或真实 Isaac 在线控制性能。
保留当前 PPO 作为后续开发起点；下一步应冻结本批配置/检查点，再设计独立实例的
验收或进入已明确授权的后续实验，而不能用重复验证分数代替新的泛化证据。

## 文件与复现

源码与配置见 [设计和计划](ppo_pilot_plan.md)。

实际运行目录：`D:/robot_rl/YCB_Camera_Demo/outputs/ppo_bc_pilot_20261011`。

- `models/seed_11`、`seed_23`、`seed_37`：initial/best/last、optimizer/RNG断点、
  run_recipe、status、训练 CSV/log、训练和验证轨迹、summary。
- `pipeline_recipe.json`、`selection.json`、`complete.json`：来源、选择和完整文件校验。
- `validation_episodes.jsonl`、`validation_metrics.json`、`summary.json`：1320 次最终对照及指标。
- `comparison.png`、`episode_previews.png`、`report.md`：曲线、实际观察序列和结果。
- 相邻 `ppo_bc_pilot_20261011_checks`：真实初值复现、数据/复用核验及精确提交 CI。

启动目录 `D:/robot_rl/YCB_Camera_Demo` 保留 `RUN_PPO_PILOT.bat`、
`STATUS_PPO_PILOT.bat`、`run_ppo_pipeline.ps1`、`ppo_pipeline_console.log`。
同一配置且完成凭据通过的启动会复用，不再训练。改变配置需要新的输出目录。

仓库证据见 [final_evidence.json](results/ppo_pilot/final_evidence.json)。
