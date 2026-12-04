# G1 Parkour Task

整理版只保留 Unitree G1 Parkour 任务，不包含四足 Go2/A2、Depth-Belief-G1 或 Terrain-Scan-G1 任务。

## 保留任务

基础 G1 Parkour 任务：

- `Instinct-Parkour-Target-Amp-G1-v0`，训练
- `Instinct-Parkour-Target-Amp-G1-Play-v0`，回放
- `Instinct-Parkour-Target-Amp-G1-NoShoe-v0`
- `Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0`
- `Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0`
- `Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0`

仓库还保留 G1 hybrid teacher/student、blind teacher、shoe 和 motion-shadowing 相关配置。具体注册项以 `config/g1/__init__.py` 为准。

## 数据配置

在 `config/g1/g1_parkour_target_amp_cfg.py` 中设置 Parkour reference motion 数据集路径：

```python
path: str = os.path.expanduser("~/your/path/to/parkour_motion_reference")
filtered_motion_selection_filepath: str | None = os.path.join(
    path,
    "parkour_motion_without_run.yaml",
)
```

动作 `.npz` 和 selection `.yaml` 应对应同一个数据集根目录。

## 基本命令

训练基础 G1 Parkour：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Target-Amp-G1-v0
```

回放训练策略：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --load-run <run_name>
```

导出 ONNX：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --load-run <run_name> \
  --export-onnx
```

也可以使用绝对 checkpoint 路径：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --checkpoint-file /absolute/path/to/model.pt
```

## 说明

当前整理仓库不内置 checkpoint。官方 Parkour 权重请使用仓库根目录 README 中的上游下载链接。训练得到的 ONNX 文件可以交给独立的 `instinct_onboard` 仓库进行部署适配。
