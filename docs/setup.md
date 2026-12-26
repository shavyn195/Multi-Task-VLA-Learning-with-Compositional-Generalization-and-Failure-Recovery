# 环境和复现

Windows 11 / Python 3.12 虚拟环境 D:/Programe_Env/vla4060，继承本机 Python 的 torch 2.12.0+cu126、torchvision 0.28.0+cpu、numpy 1.26.4 和 transformers 4.57.6。不是完全隔离的 lockfile。运行用 LeRobot 0.4.4，vendor 为新版源码阅读快照，不能把两版文件混用。

## 上游与备份

- https://github.com/huggingface/lerobot 9f4476652dc4371618fcbe1607620e2e3b9e46a2，vendor 内保留 ACT 和 SmolVLA 及原 LICENSE。
- https://github.com/Lifelong-Robot-Learning/LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01。
- 两个浅克隆在项目上级 upstream-lerobot 和 upstream-libero，git archive 快照为同级 lerobot.zip 和 libero.zip。大文件指针以完整克隆工作区为准。
- 将 upstream-libero/libero 递归复制至 D:/Programe_Env/vla4060/LIBERO/libero，解决 MuJoCo 中文路径加载失败。在新环境中执行 windows.ps1，将 mujoco.dll 复制到 robosuite/utils 并关闭强制 EGL，使用 Windows GLFW。不要修改原始克隆。
- 数据从 physical-intelligence/libero 获取，权重从 lerobot/smolvla_base 获取。processor.py 下载 SmolVLM2-500M-Video-Instruct 的处理器文件。下载中断时核验 JSON，若 tokenizer.json 不完整，移出目录后从 vocab.json 和 merges.txt 重建。

## 本机命令

在 lab 工作目录运行。每次训练用新名称。dataset.py 会补齐该任务，更多数据会改变划分，复现原始 23 条时用 docs/results/split.json 对照，只选对应文件。

```powershell
$py='D:/Programe_Env/vla4060/Scripts/python.exe'
& $py dataset.py
& $py train.py trial 10000
& $py act.py trial 5000
& $py rollout.py trial bc 10
& $py rollout.py trial flow 10
& $py rollout.py trial act 10
& $py processor.py
& $py fetch.py
& $py smoke.py
& $py smol.py trial 10000
& $py rollout.py trial smol 10
```

rollout.py 最后两个可选参数依次是执行步长与起始编号。默认 5 和 0。相同参数重复运行会替换对应 CSV。smoke.py 检测随机初始化网络的前向、反向、采样和输出形状。smol.py 单独加载预训练参数。下载脚本依赖 curl.exe。

复现实验时用下列命令锁定已有 23 条轨迹。版本清单见 environment.txt。处理器与模型需预先下载。smol.py 训练完成前请勿启动对应评测。

```powershell
& $py dataset.py docs/results/split.json
& $py train.py repeat 10000 docs/results/split.json
& $py -m unittest test_train
& $py report.py drawer22
```

ablate.ps1 运行 BC、Flow、ACT 的 2 和 10 步执行消融。overnight.ps1 等待模型完整落盘，随后运行 SmolVLA 训练及 5、2、10 步闭环。两者默认读取 drawer22。report.py 将完整十次结果汇总到 docs/results，跳过复跑片段和未完成 CSV。

## 本次恢复

在已保存第 500 步权重的本机运行目录内，resume.ps1 顺序执行恢复、评估、结果汇总。优先读取 resume.pt，若无完整断点仅支持本次 500 步历史。新实验从 smol.py 开始。paired.ps1 是本轮追加 ACT 测试的调度器，先等待 runs/smol500 下的测试结束。保持机器唤醒，避免训练和多个渲染进程并行。
