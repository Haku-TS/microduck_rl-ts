# QMini V11 九宫格摆头

训练入口为 `scripts/train_qmini_look_v11.py`。默认 4096 个环境、6500 轮、每轮 24 个控制步，随机初始化网络。每次运行使用新目录。仅在明确授权训练后运行。V10 检查点只用于离线评估。

## 姿态和控制

Yaw 向左为正，Pitch 向上为正。两个轴都从 −15°、0°、15° 中选取。按 Yaw 从负到正排列，每组内 Pitch 从负到正，编号 0 到 8，正中为 4。双踝参考间距 32 cm。沿用 V10 使用的固定脚位 IK 表。该表给出初始状态和姿态参考，固定关节指令无法维持平衡。

控制周期 15 ms。每帧 43 维，按时间从旧到新拼接三帧。规划器采用三次 Hermite 插值，常规切换起止速度为零，训练时长 1.3～1.7 秒。20% 的运动回合会中途反向，从当时的规划角度和角速度开始新轨迹。推扰期间规划继续。

| 每帧索引 | 内容 |
|---|---|
| 0 | 规划偏航与躯干相对双踝平均朝向的角度误差，折返后除以 15° |
| 1 | 规划抬头角与实测抬头角的误差除以 30°，沿用 V10 |
| 2–36 | 原 SDK 姿态、角速度、关节角偏移、关节速度和控制误差 |
| 37–38 | 规划 Yaw、Pitch 各除以 15° |
| 39–40 | 规划角速度各除以 15°/s |
| 41–42 | 最终目标各除以 15° |

导出的 ONNX 保留全部规划通道，输出前两项置零。原版走路 SDK 和 V10 导出器会提供错误的输入，V11 需要后续配套的 SDK 规划器。

## 课程

按累计控制步占预算的比例推进。前 15% 以静止为主，保留 2% 切换样本激活速度输入。之后 75% 的回合练习切换。35%、50%、70% 起，水平冲量除以质量的上限分别为 0.04、0.10、0.18 m/s。每次持续 4～20 个控制步，间隔 2～5 秒，30% 的回合不推。50% 起在推扰及其后 1.5 秒内放宽脚位约束并更新站立中心，保留脚底防滑与平行约束。最后 10% 加强非恢复期的平滑和平贴要求。地形按列分为 60% 平地、30% 轻微起伏、10% 局部 ±2° 坡面。

## 非训练检查

```sh
uv run --no-sync python -m unittest discover -s tests -p 'test_qmini*.py'
uv run --no-sync python scripts/check_qmini_v11_poses.py
model=logs/rsl_rl/qmini_birl_look_v10_mixed_seed42/model_2200.pt
uv run --no-sync python scripts/eval_qmini_look_v11.py "$model" --v10
uv run --no-sync python scripts/eval_qmini_look_v11.py "$model" --v10 --push 0.18
```

评估 V11 时替换检查点并移除 `--v10`。加 `--transitions` 评估 72 个有序切换，加 `--sideways` 改为横向推扰。默认平地、seed 42、每个姿态 3 秒。推扰从 0.75 秒开始，持续 0.15 秒。统计回合是否提前终止，并报告最后半秒的平均绝对误差。单一随机种子无法估计实机成功率。

## V11 正式运行与导出

正式训练使用 seed 42，完成 6500 轮。最终检查点为 `model_6499.pt`。训练仓库仅保存代码、测试与参考动作，以下命令需要本地检查点。

```sh
model=logs/rsl_rl/qmini_look_v11/model_6499.pt
uv run --no-sync python scripts/play_qmini_turn.py --v11 --model "$model"
uv run --no-sync python scripts/eval_qmini_look_v11.py "$model" --transitions
uv run --no-sync python scripts/export_qmini_look_sdk.py "$model" --v11
```

导出前将原走路模型放在 `policies/qmini_sdk_org_walk.onnx`，用于核对输入输出和 ONNX 版本。导出器会写入检查点目录下的 `sdk/policy.onnx`，并覆盖该路径的旧导出。训练目录根部的 `policy.onnx` 直接接收跟踪误差，不能代替 SDK 专用导出。

双模型版 RoboTamerSdk4QminiTS 在模式 4 读取 `bin/policies/policy_look.onnx`。控制器必须支持 V11 规划器，按 `task=qmini_look_v11_sdk` 识别该模型，提供每帧第 37～42 项。模型根据编码器和 IMU 重建相对朝向并计算跟踪误差。模式 3 仍使用 `bin/policies/policy_walk_org.onnx`。仅替换旧控制器的模型会导致观测不匹配。

| 文件 | SHA-256 |
|---|---|
| `model_6499.pt` | `21d903dd7db0114c5e57d58089219ba7f7949aec9902bee7b76a64ea6e3aa805` |
| `sdk/policy.onnx` | `861100966991b941f48c3dfd9f0dab0d406fda3942909f2be2cf03e2a7ccb774` |
