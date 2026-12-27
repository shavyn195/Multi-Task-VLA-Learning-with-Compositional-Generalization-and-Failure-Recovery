# 第一课 · 从录像读到机械臂动作

在 lab 目录用 D:/Programe_Env/vla4060/Scripts/python.exe lesson.py 读取已下载的 405 号示范。无需连接设备。打开 runs/lesson.jpg，左列全局，右列腕部，三行是开头、中段、最后一个完整窗口的起点。

## 每次读一段

1. train.py 第 12 行 episode。138 帧截成 129 个长度 10 的窗口。x 最后一维 6 是两张 RGB，s 是 8 维状态，a 的末两维表示未来 10 个时刻各 7 个动作量。第 0 个窗口用第 0 帧预测动作 0–9，第 5 个用第 5 帧预测 5–14。示范标签重叠必然相等，独立模型预测没有这个保证。
2. train.py 第 67、75 行 loss 和 sample。先读 if not self.flow，直接回归未来动作并最小化平方误差。再看 z.lerp(a,t)，从随机动作 z 沿直线走向示范 a，教网络预测方向 a-z。采样从新噪声出发，每轮走预测向量的 1/n。一维例子，z=2，a=6，t=0.25，中间值 3，目标速度 4。网络只知道中间值、时间和观测。SmolVLA 源码的时间方向相反。
3. act.py 的 build 和 train。ACT 用 Transformer 预测整段动作，用条件变分自编码器在训练时描述不同示范风格。观察 chunk_size、n_action_steps 和 action_is_pad。这里从头训练小型 ACT，无语言输入。
4. smol.py 的 build、make、predictor。看两路图像、状态和任务文字如何组成 batch。当前只有一句固定文本，不能证明模型会听不同指令。实际运行版本在 D:/Programe_Env/vla4060/Lib/site-packages/lerobot/policies/smolvla/modeling_smolvla.py，查 sample_actions。vendor 是另一版快照。
5. sweep.py 的 run 和 plan。看 left 何时归零。H=10 是预测的动作数，K=5 是执行后重新观察的间隔，N=8 是一次预测内部的积分次数。执行前五步后，把旧块后五步与新块前五步对齐求均值，夹爪取新值。K=H 时没有重叠。
6. 对照 round2/README.md 和 repeat.md。自己回答为什么不能用不同 K 的两行证明融合有效。把每次推理耗时和每回合总耗时区分开。

## 到货第一天

看 [SO-101 标定](https://huggingface.co/docs/lerobot/v0.4.4/so101) 与 [遥操作和录制](https://huggingface.co/docs/lerobot/v0.4.4/il_robots)。本机版本 LeRobot 0.4.4，Feetech SDK 1.0.0。驱动导入通过，未接实物。若是已配置套件，先核对商家说明，不要直接重写电机 ID。

1. 固定两臂，清空从臂运动范围，理好腕部相机线，按标签核对电源。把断电开关留在可触及处。
2. 在虚拟环境 Scripts 目录找 lerobot-find-port.exe，按提示分别识别主从 USB，记下实际 COM 号。用 lerobot-find-cameras.exe opencv 查看两路相机。固定全局视角和曝光。
3. 按官方步骤用 lerobot-calibrate 分别标定 so101_follower 与 so101_leader，保留固定 ID。按提示逐步操作，遇卡阻先停机。
4. 让两臂姿态接近，使用 lerobot-teleoperate，小幅慢动确认关节方向和夹爪开合。退出遥操作后再用 lerobot-record 录制。设 dataset.push_to_hub=false，仅本地保存。
5. 先录三条，每条约 15–20 秒。检查双路画面、目标、抓取和放下，核实时间戳、六维关节顺序、目标命令与实际状态。第一天到这里即可。

当前训练脚本固定 LIBERO 的列名和 8/7 维接口，不能直接读取 SO-101 录像或下发动作。接入时按实际 features 新建训练入口，重新计算训练集归一化统计，部署输出反归一化。先离线验证形状、夹爪范围、关节限位和相邻指令变化，再低速监督测试，禁止直接发送仿真输出。

## 求职版收尾

单任务五个起点各十条。再用同一托盘和红蓝两块，相同布局分别给两条指令，各采 30–50 条，左右对调。用不同 task 文本明确记录目标。每次固定初始姿态，抓取、抬起、放入、松开、退回。记录抓错、抓空、滑落和超时。测试每组共 20 次，十个新布局乘两条指令。

固定同一真机权重，比较 N10/K10、N8/K10 和 N8/K5 无融合、有融合。先做两组，时间允许补齐四组。报告选对物体率、完整成功率、每回合耗时和失败分类。训练数据、测试布局、相机和超时保持一致。时间有限，先交付视频、数据说明、一个可信对照和失败案例。后续再考虑人工纠错。
