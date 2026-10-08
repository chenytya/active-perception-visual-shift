# 我们现在的架构：先 BC，再 PPO

## 数据怎么流动

```mermaid
flowchart TD
    A[一组固定物体与场景的六视角图库] --> B[读取初始 FRONT 图像]
    B --> C[冻结的 ResNet18]
    C --> D[六类概率与 512 维图像特征]
    D --> E[平均融合已观察视角的概率，计算熵]
    E --> F[BC 策略：选择下一视角或 STOP]
    F --> G{结束识别？}
    G -->|仍需观察且未到四张| H[读取选中的未访问视角]
    H --> C
    G -->|高置信度、STOP 或已看四张| I[输出类别、置信度、轨迹与成本]
```

ResNet 回答“这是什么物体”，策略回答“下一步看哪里、何时停”。
物体六类是 mug、bottle、can、bowl、camera、laptop；六个策略动作是
LEFT、RIGHT、TOP、BACK、CLOSER、STOP。两个“六”含义不同。

每组图库保存六个候选视角，但一次识别最多观察四张，包含最初的 FRONT。
所以最多再移动三次。STOP 不产生图像。动作选的是该组预先确定的相机位置，
并不是从当前位置再相对转一个角度。

## BC 的网络和训练

完整输入：当前图像特征 512 + 融合概率的熵 1 + 当前视角 one-hot 6
+ 已访问视角掩码 6 = **525 维**。

网络：**525 → Linear(128) → ReLU → Linear(6)**。
输出后屏蔽已经访问的视角。其他三个输入消融版本省略熵和/或历史；
所有方法都使用同一份合法动作掩码和停止规则。

训练时，Oracle 可以查看下一步的候选视角。它比较：
“熵降低量 − 0.05 × 标准化移动距离”，给出专家动作；没有正收益则 STOP。
BC 用这些动作做监督训练。BC 推理时只能看到已观察信息，不能查看未来图片，
也不能读取真实类别。Oracle 优化的是熵与成本，不保证分类准确率最高。

## 代码放在哪里

源码：`D:\robot_rl\ycb-camera-pilot`。

- `vision/`：已经训练好的 ResNet、预处理、概率与不确定度。
- `policy/feature_bank.py`：冻结 ResNet 的概率和特征缓存。
- `policy/offline.py`：四视角回放、概率融合、Oracle、随机与覆盖策略、示范生成。
- `policy/behavioral_cloning.py`、`policy/train_bc.py`：BC 网络、训练与推理。
- `policy/pipeline.py`：先开发与选模型，冻结设置后再跑测试集。
- `evaluation/bc_report.py`：评估指标、条件配对、结果图和真实轨迹。
- `scripts/run_bc_pipeline.py`：运行入口；`configs/bc.yaml`：训练配置。

分支：`feature/nbv-behavioral-cloning`，依赖已经完成的 ResNet 分支。

## 本轮已经完成什么

已完成 4 个 BC 输入版本 × 3 个种子，共 12 次训练、12000 次评估。
完整 BC 的测试准确率：正常 91.94%、低光 79.17%、遮挡 77.78%；
对应平均观察 1.37、1.34、2.01 张。150 项本地测试通过。

目前是第一版基线。遮挡下随机策略为 80.83%，完整 BC 尚未全面超过它。
训练集有大量场景被 ResNet 在 FRONT 就判为高置信度，只留下 29 组、351 个
需要策略决策的状态，覆盖 12 个训练物体。这个训练信号不足的问题需要记录。
结果与失败案例见 [实验报告](nbv_bc_result.md)。

## 怎么运行和检查

运行 `D:\robot_rl\YCB_Camera_Demo\RUN_BC_PIPELINE.bat`。
它调用保留在源码目录中的实际脚本。相同配置会验证已有产物并复用。

产物：`D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1`。
查看 `status.json`、`console.log` 监控进度；查看 `reports/` 中的对比图、
学习曲线和真实识别轨迹；每个模型的权重与日志在 `models/`。

## 再往后才是 PPO

PPO 可以复用这套冻结视觉特征、四步环境、动作掩码和评估协议。
它增加策略训练与价值网络，通过环境奖励学习选动作。奖励如何权衡正确识别、
额外观察、移动成本和停止，仍需明确。当前没有启动 PPO。
先处理训练决策覆盖不足，再比较 PPO 与 BC，会更容易解释实验结果。
