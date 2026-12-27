# SO-101 单臂 VLA 实验室

用 LIBERO-Goal 的 open the middle drawer of the cabinet 任务验证双视角数据、连续动作预测和闭环评测。实机阶段使用一主一从 SO-101。

- [实验设计](docs/design.md)
- [实验记录](docs/experiments.md)
- [Windows 复现](docs/setup.md)

训练输出保存在 runs/<实验名>，包括 split.json、metrics.md、模型权重、闭环 CSV 和 MP4。训练数据、权重与视频只保存在本地。

## 第二轮 · 积分步数和时序融合

[实验结论与运行命令](docs/round2/README.md) · [筛选集](docs/round2/dev.md) · [确认集](docs/round2/confirm.md) · [更换噪声复测](docs/round2/repeat.md)

在 lab 根目录运行 D:/Programe_Env/vla4060/Scripts/python.exe demo.py 可启动优化版 LIBERO 仿真，默认积分 8 步、执行 10 步。传入 --preset fusion 可改为积分 8 步、执行 5 步并融合。原 rollout.py 基线保持不变。需要本地 8000 步权重。以下为第一轮结果，随机种子与本轮不同。

## SmolVLA 真正拉开抽屉了吗？

![SmolVLA 在 7 号初态拉开中间抽屉](docs/smol-success.jpg)

完成 10,000 步分段训练。按 16 个固定验证窗口的 MAE 选出第 8,000 步权重。图中为该策略一次成功的仿真操作。以下每格使用相同的 0 至 9 号初态，预测长度均为 10 步。

|模型|执行 2 步|执行 5 步|执行 10 步|
|---|---:|---:|---:|
|SmolVLA|0/10|2/10|5/10|
|ACT|6/10|2/10|4/10|
|双摄 BC|2/10|3/10|4/10|
|轻量条件流|0/10|1/10|2/10|

SmolVLA 在这组初态上执行完整动作块时成功次数最多。ACT 在更频繁重规划时表现较好。样本量小，结果只代表这个单任务开发集。详见[最终实验记录](docs/experiments.md)和[逐次结果](docs/results/README.md)。

## 第一轮结果

![单臂从接近到拉开中间抽屉](docs/drawer.jpg)

这组图来自双摄行为克隆策略在第 5 号初态的单独复跑。首批共 23 条轨迹，18 条训练、5 条验证。每次执行 5 步的开发集闭环结果为 BC 3/10、ACT 2/10、轻量条件流 1/10。所有任务都用同一条指令，当前实验只检验动作学习。

[逐次成功记录和区间](docs/results/README.md) · [数据划分](docs/results/split.json) · [BC / Flow 曲线数据](docs/results/metrics.md) · [ACT 曲线数据](docs/results/act.md)

## 代码导航

|入口|功能|
|---|---|
|dataset.py|按任务或清单下载 Parquet 轨迹|
|train.py|双摄 CNN、行为克隆和条件流匹配|
|act.py|LeRobot ACT 的 8 维状态和 7 维动作适配|
|smol.py|SmolVLA 专家微调和预测|
|rollout.py|Panda 的 MuJoCo 闭环、成功判定、视频|
|report.py|从完整 CSV 生成 Markdown 结果表|
|test_train.py、smoke.py|CPU 数据检查和 GPU 模型检查|
|vendor/|上游 LeRobot 源码快照，版本区别见复现说明|

四种策略的执行步长实验共 120 次，详见[完整结果](docs/results/README.md)。其中 ACT 每 2 步重规划时成功 6/10。单独的 [SmolVLA 微调记录](docs/results/smol.md) 使用固定 16 个窗口抽样验证，不能与全量验证集数值直接比较。

## 追加 20 对初态

在 [10 至 29 号初态](docs/results/paired.md) 上使用同一 ACT 权重，每 2 步重规划成功 13/20，每 5 步成功 7/20。差异集中在 8 对结果不一致的初态上，7 对偏向短窗口。样本有限，仍需扩大测试。[SmolVLA 第 500 步](docs/results/smol500.csv) 在首组 10 个初态均未成功。
