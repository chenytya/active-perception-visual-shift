# PPO 离线回放试验：设计与实施计划

用户于 2026-10-11 同意实现此前讨论的 BC 初始化 PPO、critic、识别与观察成本奖励，
并运行三个种子的完整训练/评估。执行路径采用 subagent-driven-development；
本文件固化实现选择，不新增自动循环。RSI 保持用户关闭状态。

## 目标与冻结输入

在已验证的六视角回放中训练 masked PPO，检查它是否比 BC 和随机更有效。
复用 `issue3_bc_oof_v2_20261008/oof_bank`，只使用 train/val。
BC 起点为 `rsi_bc_loop_recovered_20261009/candidates/round1_cost0` 的
seed 11/23/37 best.pt。所有旧实现、输入和结果保持哈希不变。
当前实例划分、ResNet、均值概率融合、512 维图像特征、525 维策略输入、
四观察预算、FRONT 初始观察、合法动作及自动熵门槛 0.7000000000000001 均冻结。
初始化和归一化必须逐张量复现对应 BC。

## 网络和环境合同

- `policy/ppo.py`：`ActorCritic.from_bc(path)`，复制 BC actor 的
  525→128→6 网络及固定 mean/std buffers，新增共享 128 隐层的线性 value head。
  value head 初值零；`forward(embedding, uncertainty, current_view, history_mask,
  legal_action_mask) -> (masked_logits[N,6], values[N])`，`state_tensors(states)`
  返回上述五个 batch tensors；`select(state)` 贪心执行相同 named Action。
- `simulation/offline_ppo_environment.py`：`PPOEpisode(bank,index,protocol,cost_weight)`，
  仅接受 train 或 val 单划分，`reset() -> (state_or_None,info)`，
  `step(Action) -> (state_or_None,reward,done,info)`。
  初始自动停止不产生策略动作；预算优先于置信停止，STOP 无新图。
  每次移动 reward=-0.02×distance/radius；终止时加 int(预测类别正确)。
  info 只用于指标/奖励，不能进入网络；策略输入只有已观察的 PolicyState。
  完整训练回合结束再做更新，不在回合中间截断。

## PPO 预算与选择（运行前冻结）

- seeds 11/23/37，CPU 4 threads，Adam lr=0.0001，50 个 update，
  每 update 从全部 720 个训练场景均匀有放回抽 256 个完整回合。
  自动停止回合计入采样统计，但不伪造无动作 transition。
- clipped surrogate epsilon=0.2，GAE gamma=1.0/lambda=0.95，
  4 优化 epoch，minibatch 128，value coefficient=0.5，entropy coefficient=0.01，
  max_grad_norm=0.5，target_kl=0.02（超出时停止该批进一步优化）。
- 训练使用新采样的 on-policy 行为 logprob/value，legal mask 保存在 transition。
  固定 rollout 后多次 minibatch 更新，优势只对该批合法动作状态标准化。
  不用老师动作作 PPO 监督，不让未观察概率、真值、奖励或实例 ID 进入 actor/critic。
- 每 5 update 在全部 120 个验证场景贪心评估。iteration 0 的 BC 初始化模型也是
  可选检查点。每种子按 `accuracy - 0.02*mean_normalized_cost` 最大选 best；
  同收益按准确率高、观察少、迭代早排序。选择时不看测试集。
- primary 为验证 utility，次要为准确率、F1、观察数、移动成本、错误 STOP、各类/实例。
  aggregate 晋升需要 utility 比 BC 平均至少高 0.005、至少两个种子 utility 提高、
  平均准确率与 macro F1 不退步、各类准确率下降不超过 5 个百分点。
  未通过则保留 BC，不临时修改系数/预算/门槛。
- 保存 best、last、optimizer/RNG/进度、CSV 日志、来源/配置哈希、轨迹与检查点。
  完成结果只在同 recipe 且全部文件校验通过时复用；半程从 durable last 恢复。

## 文件及任务

1. 网络/环境和 toy tests：`policy/ppo.py`、`simulation/offline_ppo_environment.py`、
   `tests/test_ppo.py`、`tests/test_ppo_environment.py`。验证初值 BC 一致、屏蔽动作、
   预算/置信先后、终止 reward/成本、测试划分拒绝、STOP 无图及零决策回合。
2. 训练器：`policy/train_ppo.py`、`tests/test_ppo_training.py`。
   API `train_ppo(train_bank,val_bank,bc_checkpoint,output_dir,*,seed,protocol,config,identity)`。
   覆盖 GAE 不跨回合、PPO clipping、正确 on-policy logprob、有限梯度、准确续跑与
   损坏/配置变化拒绝。完整回合 train-only；验证仅贪心用于选择，不更新参数。
3. 入口/交付：`scripts/run_ppo_pipeline.py`、`configs/ppo.yaml`、
   `runtime_bundle/run_ppo_pipeline.ps1` 与 `.bat`，`tests/test_ppo_pipeline.py`。
   核验源 bank/BC 的完成凭据与实例无泄漏。评估匹配 PPO/BC/random 三种子、
   FRONT-only 与 coverage，默认只 val。记录逐类/实例与错误终止，输出预览曲线。
4. 独立方法/代码复核，修复真实风险；完整 pytest 与真实三种子训练；验证
   actor 初值、文件完整、训练仅 train、全场景对照、断点/完成复用、旧输入未变。
   提交 feature/ppo-bc-pilot 并 push；核对精确提交 CI。

## 交付与解释限制

独立输出 `D:/robot_rl/YCB_Camera_Demo/outputs/ppo_bc_pilot_20261011`。
启动/状态文件留在 `D:/robot_rl/YCB_Camera_Demo`，校验报告写在相邻 checks 目录。
只做已授权的一次三种子试验，未启动自动化。完成报告按真实结果决定是否晋升。
同一验证集已反复用于开发，120 场景来自 12 物体；36 个初始决策场景来自 5 个物体。
50 update 为首轮预算，失败不等于 PPO 无效。BC 原先目标与 PPO 的 utility 不同，
所用 0.02 成本系数是本轮工程选择，不是从本轮测试或奖励搜索得到的最优值。
真正的物体泛化结论需独立新实例验证。

算法来源：[Schulman et al., PPO](https://arxiv.org/abs/1707.06347)。

## 执行记录

- Ruling: 用户已同意刚呈现的 PPO 方案，本次将奖励与预算等实现选择预注册后执行，
  不重复请求同一开工许可。旧 RSI 的关闭与 PPO 的单次授权分别保留。
- Ruling: 初始自动停止保留公平对照；零决策回合记录真实终止收益，绝不补造动作。
- [x] 网络/环境完成及独立复核。
- [x] PPO 训练器、精确恢复与独立复核。
- [x] 入口、来源/运行环境、配置、对照和质量校验；完整测试 345 项通过。
- [x] 三种子试验、结果汇总、模型晋升判定完成；见 [实际结果](ppo_pilot_result_zh.md)。
- [x] 实际源码、启动文件、日志、三种子模型和曲线已交付。
- Git/CI 以相邻 checks 目录 `github_ci.json` 记录的精确提交为准。
