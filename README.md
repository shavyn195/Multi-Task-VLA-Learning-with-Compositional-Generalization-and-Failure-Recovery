# SO-101 单臂 VLA 实验室

用 LIBERO-Goal 的 open the middle drawer of the cabinet 任务验证双视角数据、连续动作预测和闭环评测。实机阶段使用一主一从 SO-101。

- [实验设计](docs/design.md)
- [实验记录](docs/experiments.md)
- [Windows 复现](docs/setup.md)

训练输出保存在 runs/<实验名>，包括 split.json、metrics.md、模型权重、闭环 CSV 和 MP4。训练数据、权重与视频只保存在本地。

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

执行步长实验共 90 次，详见[完整结果](docs/results/README.md)。其中 ACT 每 2 步重规划时成功 6/10。单独的 [SmolVLA 微调记录](docs/results/smol.md) 使用固定 16 个窗口抽样验证，不能与全量验证集数值直接比较。

## 追加 20 对初态

在 [10 至 29 号初态](docs/results/paired.md) 上使用同一 ACT 权重，每 2 步重规划成功 13/20，每 5 步成功 7/20。差异集中在 8 对结果不一致的初态上，7 对偏向短窗口。样本有限，仍需扩大测试。[SmolVLA 第 500 步](docs/results/smol500.csv) 在首组 10 个初态均未成功。
