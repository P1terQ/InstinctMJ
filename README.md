# InstinctMJ

InstinctMJ 是基于 mjlab 的 G1 运动控制与 depth parkour 训练仓库。

GitHub：[P1terQ/InstinctMJ](https://github.com/P1terQ/InstinctMJ)

## 运行环境

- Linux
- Python 3.10+
- mjlab 1.4.0
- MuJoCo Warp
- GPU 驱动和 CUDA

## 当前任务

- G1 Parkour AMP
- G1 Parkour NoShoe
- G1 NoShoe Edge Curriculum
- G1 NoShoe Ablation
- G1 NoShoe Step Robustness
- G1 Hybrid Teacher/Student
- G1 Whole-Body Shadowing
- G1 Perceptive Shadowing

任务注册与配置位于 `src/instinct_mj/tasks/parkour/config/g1/` 和 `src/instinct_mj/tasks/shadowing/`。

## 训练、回放和导出

Parkour 训练、回放和 ONNX 导出入口：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Target-Amp-G1-v0
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 --checkpoint-file <checkpoint>
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 --checkpoint-file <checkpoint> --export-onnx
```

详细 task 参数和数据集配置见 `src/instinct_mj/tasks/parkour/README.md`。

## 已上传权重

```text
checkpoints/g1_parkour_no_shoe_edge_curriculum_model_52000.pt
```

该 checkpoint 是 G1 NoShoe Edge Curriculum policy，使用 Git LFS 管理。克隆后执行 `git lfs install` 和 `git lfs pull`。

官方 Parkour pretrained weights 见下方链接：

https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE?usp=drive_link

## 与部署仓库的关系

训练得到的 policy 通过 ONNX 导出后，可交给 [instinct_onboard](https://github.com/P1terQ/instinct_onboard) 使用 RealSense、ROS2 和 Unitree G1 进行部署。
