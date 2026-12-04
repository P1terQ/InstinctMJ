# Parkour Task

## Basic Usage Guidelines

### Parkour Task

**Task IDs:**
- `Instinct-Parkour-Target-Amp-G1-v0` (train)
- `Instinct-Parkour-Target-Amp-G1-Play-v0` (play)

1. Go to `config/g1/g1_parkour_target_amp_cfg.py` and set the `path` and `filtered_motion_selection_filepath` in `AmassMotionCfg` to the reference motion you want to use.

   ```python
   path: str = os.path.expanduser("~/your/path/to/parkour_motion_reference")
   filtered_motion_selection_filepath: str | None = os.path.join(
       path,
       "parkour_motion_without_run.yaml",
   )
   ```

   Keep the selected motion `.npz` files and the selection `.yaml` aligned with the same dataset root unless you intentionally split them.

2. Train the policy:
```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Target-Amp-G1-v0
```

3. Play trained policy (`--load-run` selects a run name under the experiment log directory; use `--checkpoint-file` for an absolute checkpoint path, or use `--agent random` to visualize an untrained policy):

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name>
```

4. Export trained policy (`--load-run` selects a run name under the experiment log directory; use `--checkpoint-file` for an absolute checkpoint path):

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name> --export-onnx
```

5. Use the exported ONNX policy for play:

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name> --use-onnx
```

## Hybrid Student With Teacher Encoder Initialization

`Instinct-Parkour-Target-Amp-G1-Hybrid-Student-TeacherEncoder-v0` initializes its
CNN+MLP depth encoders from the depth teacher and its actor/critic MLPs and action
standard deviation from the aligned blind teacher. The first-layer visual input
weights start at a small nonzero scale (`1e-4`) so initial behavior stays close to
blind locomotion while gradients can reach the depth encoders.

Observation normalization uses fixed blind teacher statistics for proprioception
and fixed depth teacher statistics for depth. Both visual encoders and the
actor/critic are trained jointly. This task has no attention or GRU and disables
DAgger replay. It retains 25% teacher-controlled parkour episodes, action and
temporal distillation, student-only PPO updates, and the existing hybrid terrain
and recovery settings. No latent feature matching loss is added.

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Target-Amp-G1-Hybrid-Student-TeacherEncoder-v0 \
  --device cuda:0 --num-envs 2048 \
  --agent.run_name teacher-encoder-init --agent.max_iterations 80000
```

Play with the same task ID and `--checkpoint-file <checkpoint>`. Its checkpoints
are written under `logs/instinct_rl/g1_parkour_hybrid_student_teacher_encoder/`.
Teacher checkpoint paths remain relative to the repository root in
`config/g1/agents/instinct_rl_hybrid_cfg.py`. Start a new run for this architecture;
existing attention or recurrent student checkpoints have different encoders.

## Pose-Aligned Depth Belief Parkour

这一组任务验证的是一个与 actor 端到端耦合的时空 depth memory。它不直接堆叠最近几帧深度图，而是把每个有效深度帧对齐到机器人当前坐标系，再用 observation consistency 更新带置信度的局部空间记忆。

### Task IDs

| Robot | Train task | Play task | Log directory |
| --- | --- | --- | --- |
| Go2 | `Instinct-Parkour-Depth-Belief-Go2-v0` | 同 train task | `logs/instinct_rl/go2_pose_aligned_depth_parkour/` |
| A2 | `Instinct-Parkour-Depth-Belief-A2-v0` | 同 train task | `logs/instinct_rl/a2_pose_aligned_depth_parkour/` |
| G1 | `Instinct-Parkour-Depth-Belief-G1-v0` | `Instinct-Parkour-Depth-Belief-G1-Play-v0` | `logs/instinct_rl/g1_pose_aligned_depth_parkour/` |

G1 保留原 parkour task 的 AMP observations、motion reference 和 discriminator。原始的 `Instinct-Parkour-Target-Amp-G1-v0` 仍然是 frame-stack baseline，不受本实现影响。

### Algorithm Overview

一次 control step 的流程如下：

```text
10 Hz depth camera
        |
        v
delayed depth packet
[depth, fresh, capture->current pose, capture gravity, camera extrinsics]
        |
        +--------------------------+
        | fresh frame              | stale control step
        v                          v
Depth CNN                    warp old M and decay belief
        |
gravity-aligned BEV lifting
        |
warp capture BEV to current robot frame
        |
compare predicted observation with current observation
        |
per-cell agreement / belief
        |
proprio-conditioned spatial recurrent update
        |
        +------------> M_t, belief_t
                           |
              [M_t * belief_t, belief_t, proprio latent]
                           |
                         Actor
                           |
                         action
```

对应的简化表达为：

```text
F_t              = CNN(depth_t)
(O_t, V_t)       = LiftToBEV(F_t, depth_t, gravity_t, camera_pose_t)
(M^-_t, B^-_t)   = Warp(M_{t-1}, B_{t-1}, delta_pose_t)
(O'_t, V'_t)     = Warp(O_t, V_t, capture_to_current_t)
A_t              = exp(-|Predict(M^-_t) - O'_t| / temperature)
(M_t, B_t)       = SpatialUpdate(M^-_t, B^-_t, O'_t, A_t, proprio_t)
action_t         = Actor(M_t * B_t, B_t, proprio_t)
```

这里的 `M_t` 是机器人当前坐标系下的局部 spatial latent memory；`B_t` 是每个 BEV cell 的 belief，而不是整帧只有一个权重：

- 历史 memory 每个 control step 都使用 `dx, dy, dyaw` 做 SE(2) warp，因此机器人运动后，障碍物仍尽量落在正确的相对位置。
- 相机没有产生新帧时，不重复运行 depth CNN，也不重复融合旧图，只对 memory 做 warp，并衰减 belief。
- 新帧到达时，将采集时刻的深度、gravity 和相机外参一起 lifting，再从采集坐标系变换到当前坐标系。
- 当前 observation 与 memory 预测越一致，对应 cell 的 agreement 越大；冲突越明显，belief 越小。
- proprioception 同时进入 spatial update 和最终 actor，因此 depth encoder、memory 和 actor 通过 recurrent PPO 一起优化。
- episode reset 会清空对应环境的 recurrent memory；PPO update 使用按时间展开的 sequence，梯度能够穿过 memory update。

### Default Settings

| Parameter | Go2 / A2 | G1 |
| --- | --- | --- |
| Raw/cropped depth | `48 x 64` | raw `36 x 64`, crop `18 x 32` |
| Depth range | `[0, 2m]` | `[0, 2m]` |
| Camera rate | `10 Hz` | `10 Hz` |
| Control rate | `50 Hz` | `50 Hz` |
| Simulated depth latency | `4-7` control steps (`80-140 ms`) | same |
| Spatial memory | `8 x 20 x 26` | `8 x 20 x 26` |
| Memory forward range | `[-0.4, 2.1] m` | same |
| Memory lateral range | `[-1.0, 1.0] m` | same |
| Default train environments | `512` | `512` |
| Default play environments | `32` | task-specific |
| Default train iterations | `50000` | `30000` |

相机和 memory 的主要配置分别位于：

- `config/quadruped/quadruped_depth_parkour_cfg.py`
- `config/quadruped/agents/instinct_rl_belief_cfg.py`
- `config/g1/g1_depth_belief_cfg.py`
- `config/g1/agents/instinct_rl_belief_cfg.py`
- `../../rl/pose_aligned_belief.py`

### G1 Motion Prerequisite

训练或 play G1 前，需要在 `config/g1/g1_parkour_target_amp_cfg.py` 的 `AmassMotionCfg` 中设置正确的 motion dataset 路径和 selection YAML。depth-belief G1 继承同一套 motion reference manager。

```python
path: str = "/absolute/path/to/parkour_motion_reference"
filtered_motion_selection_filepath: str | None = os.path.join(
    path,
    "parkour_motion_without_run.yaml",
)
```

这里不能使用 train/play CLI 的 `--motion-file` 替代，因为 G1 parkour 使用的是 motion reference manager，而不是 tracking task 的单一 `motion` command。

### Route-v1 Goal Training

Route-v1 修复了旧四足任务可能通过“停在障碍前直到 timeout”获得稳定回报的问题。环境在障碍远端采样一个 goal，再生成 actor 可见的速度 command。当前四足 route task 只允许正向走，`vy=0`；policy 主要跟踪 `[vx, wz]`，其中 `wz` 由当前位置到目标点的 heading error 生成。goal 坐标不会直接输入 policy；depth-belief 仍需自己判断 gap、台阶和局部落脚位置。

| Robot | One-stage PPO | Privileged teacher | Distilled student |
| --- | --- | --- | --- |
| Go2 | `Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1` | `Instinct-Parkour-Route-Teacher-Go2-v1` | `Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1` |
| A2 | `Instinct-Parkour-Route-Depth-Belief-OneStage-A2-v1` | `Instinct-Parkour-Route-Teacher-A2-v1` | `Instinct-Parkour-Route-Depth-Belief-Student-A2-v1` |

新增的 segment-matching student 不替换旧 TPPO student。它使用已经训练好的 privileged teacher rollout 生成离线 segment database；student 训练时用 critic-only 的 privileged `height_scan + command + proprio/contact` 去匹配相似 teacher 成功片段，再用这一段片段里的动作作为时序监督。部署/play 时不需要 segment database，policy 仍然只使用 depth-belief observation。

| Robot | Segment-matching student | Log directory |
| --- | --- | --- |
| Go2 | `Instinct-Parkour-Route-Depth-Belief-SegmentMatching-Go2-v1` | `logs/instinct_rl/go2_route_depth_belief_segment_matching_student/` |
| A2 | `Instinct-Parkour-Route-Depth-Belief-SegmentMatching-A2-v1` | `logs/instinct_rl/a2_route_depth_belief_segment_matching_student/` |

Route-v1 使用向目标前进的 progress reward、非零 command 下的 stall penalty 和一次性成功奖励。terrain curriculum 只根据是否到达障碍远端升级；timeout、摔倒或非法碰撞且未成功会降级。训练日志按 terrain 类型输出：

当前实现保留 heightfield 版楼梯/step，不强制改成竖直侧面。为了训练转向能力，非 gap 移动地形的目标点横向范围为 `y in [-1.0, 1.0]`；`square_gaps` 单独收窄到 `y in [-0.3, 0.3]`，避免一开始大量斜向过 gap。普通 `pyramid_stairs` / `pyramid_stairs_inv` 的 `step_width` 调整为 `0.50m`，目标点改到前侧 landing 区域 `x in [3.55,3.75]`、`y in [-0.5,0.5]`，避免 goal 落在最后几级楼梯上；high stairs 保持原目标随机化。teacher/critic 的 `terrain_scan` 是 yaw-aligned 固定网格，当前整体向前偏移 `0.40m`，覆盖约 `x=[-0.4,1.2]m`，便于 gap 前缘附近看到对面落脚区域；`square_gaps` 的 gap curriculum 范围降低为 `gap_distance_range=(0.05,0.55)`。reset 初始 yaw 随机化为 `[-0.6, 0.6]`，`track_angular_velocity` 权重为 `1.0`。Go2 普通移动地形默认 `vx=[0.4,0.9]`，gap `vx=[0.5,0.9]`；A2 普通移动地形 `vx=[0.3,0.8]`，gap `vx=[0.4,0.8]`。另外加入并加大了 `foot_stumble=-1.0`，惩罚脚部主要以水平力撞到障碍侧面的情况；加入 `foot_edge=-0.2`，在脚接触时根据脚周围 `foot_height_scan` 小圆环的局部高度差惩罚踩在 gap/step 边缘附近；route reward 使用 `goal_progress=2.0`、`goal_success=8.0`。

```text
Episode_Monitor/parkour_<terrain>_success_rate
Episode_Monitor/parkour_<terrain>_forward_progress
Episode_Monitor/parkour_<terrain>_max_forward_progress
Episode_Monitor/parkour_<terrain>_stall_ratio
Episode_Monitor/parkour_<terrain>_time_to_success
Episode_Monitor/parkour_<terrain>_fall_rate
Episode_Monitor/parkour_<terrain>_illegal_contact_rate
Episode_Monitor/parkour_<terrain>_episode_count
```

一阶段 Go2/A2 baseline：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1 \
  --device cuda:0 --num-envs 512

python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-OneStage-A2-v1 \
  --device cuda:0 --num-envs 512
```

两阶段训练先单独训练 privileged teacher：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Teacher-Go2-v1 \
  --device cuda:0 --num-envs 512

python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Teacher-A2-v1 \
  --device cuda:0 --num-envs 512
```

然后新建 student distillation run。这里不是 resume teacher；`teacher_logdir` 指向包含 `model_*.pt` 和 `params/agent.yaml` 的完整 teacher run 目录：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1 \
  --device cuda:0 --num-envs 512 \
  --agent.algorithm.teacher_logdir \
  /absolute/path/to/logs/instinct_rl/go2_route_parkour_teacher/<run>

python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-Student-A2-v1 \
  --device cuda:0 --num-envs 512 \
  --agent.algorithm.teacher_logdir \
  /absolute/path/to/logs/instinct_rl/a2_route_parkour_teacher/<run>
```

student 蒸馏完成后，resume student 自己的 checkpoint，并开启 PPO 联合微调：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1 \
  --device cuda:0 --num-envs 512 \
  --agent.algorithm.teacher_logdir /absolute/path/to/teacher/run \
  --agent.algorithm.using_ppo true \
  --agent.algorithm.teacher_act_prob 0.1 \
  --agent.algorithm.distillation_loss_coef 0.2 \
  --agent.resume true \
  --agent.load_run /absolute/path/to/student/distillation/run \
  --agent.load_checkpoint 'model_.*.pt'
```

Segment-matching 蒸馏流程先训练同一个 privileged teacher，然后采集 teacher rollout segment database。第一版数据库保存的是连续 `segment_length` 步 teacher action sequence，matching feature 默认由 teacher/critic observation 中的 `height_scan`、`command`、`base_lin_vel`、`base_ang_vel`、`projected_gravity` 和 `foot_contact` 拼接得到：

```bash
python -m instinct_mj.scripts.instinct_rl.collect_route_segments \
  --task Instinct-Parkour-Route-Teacher-Go2-v1 \
  --checkpoint-file /absolute/path/to/logs/instinct_rl/go2_route_parkour_teacher/<run>/model_11500.pt \
  --output-file /absolute/path/to/logs/instinct_rl/segments/go2_teacher_segments.pt \
  --device cuda:0 \
  --num-envs 512 \
  --num-steps 20000 \
  --segment-length 24 \
  --segment-stride 1 \
  --max-segments 200000
```

然后训练 depth-belief segment-matching student：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-SegmentMatching-Go2-v1 \
  --device cuda:0 \
  --num-envs 512 \
  --agent.algorithm.database_path /absolute/path/to/logs/instinct_rl/segments/go2_teacher_segments.pt
```

常用调参项：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Route-Depth-Belief-SegmentMatching-Go2-v1 \
  --device cuda:0 \
  --num-envs 512 \
  --agent.algorithm.database_path /absolute/path/to/go2_teacher_segments.pt \
  --agent.algorithm.segment_act_prob linear \
  --agent.algorithm.segment_act_prob_scale 5000 \
  --agent.algorithm.distillation_loss_coef 1.0 \
  --agent.algorithm.distillation_loss_scale 10000 \
  --agent.algorithm.max_database_segments 200000
```

这里的 `segment_act_prob` 控制 rollout 时有多大概率执行 matched segment action，早期给 student 更强引导；`segment_distillation_loss` 始终在 PPO update 中监督 student actor。第一版实现先做 segment action supervision，后续可以在同一个数据库格式里继续加入 scan latent / foothold label。

Route-v1 play：


```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32

python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32

python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Depth-Belief-SegmentMatching-Go2-v1 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32
```

打开相机位置和 policy 输入 depth packet 的实时可视化。默认情况下，depth 窗口会跟随 native viewer 当前选中的 env；用 viewer 的切换 env 按键切换后，OpenCV depth 窗口也会显示对应 env 的 `depth_packet`：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1 \
  --checkpoint-file /home/ustc/robot/humanoid/InstinctMJ/logs/instinct_rl/go2_route_depth_belief_one_stage/2026-08-03_10-35-35/model_2500.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-camera-vis True \
  --debug-depth-image True
```

如果想固定观察某个 env，不跟随 viewer 切换，可以显式关闭跟随：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-camera-vis True \
  --debug-depth-image True \
  --debug-depth-follow-viewer False \
  --debug-depth-env-idx 5
```

teacher task 没有 camera sensor，因此不能打开 `--debug-camera-vis` 或 `--debug-depth-image`。teacher 可视化用：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Teacher-Go2-v1 \
  --checkpoint-file /home/ustc/robot/humanoid/InstinctMJ/logs/instinct_rl/go2_route_parkour_teacher/2026-08-03_10-35-28/model_4500.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32
```

teacher 输入里的 `height_scan` 来自 `terrain_scan`，可以在 native viewer 中显示当前选中 env 周围的 scan 命中点：

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Route-Teacher-Go2-v1 \
  --checkpoint-file /absolute/path/to/teacher/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-terrain-scan-vis True
```

如果还需要显示 ray 线段，可以额外加 `--debug-scan-rays True`。默认只显示命中点，避免 viewer 太乱。native viewer 默认只显示当前选中的 env；如果用 viewer 快捷键打开 show-all-envs，会同时显示多个 env 的 scan 点。

G1 parkour 常用 debug 开关。以下可视化都需要 `--viewer native`，并且 tyro 的布尔参数需要显式写 `True`：

```bash
# G1 depth parkour: 显示相机挂载 marker，并弹出 policy 实际输入的最新 depth frame。
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-camera-vis True \
  --debug-depth-image True

# 固定 depth 窗口和 viewer camera 到指定 env，方便对比某一个环境。
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-camera-vis True \
  --debug-depth-image True \
  --debug-depth-follow-viewer False \
  --debug-depth-env-idx 5 \
  --debug-lock-env-camera True

# G1 terrain-scan parkour: 显示输入 policy 的 height_scan 命中点。
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Terrain-Scan-G1-Play-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-terrain-scan-vis True

# 同时显示 scan rays，确认每个 scan 点的射线来源。
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Terrain-Scan-G1-Play-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-terrain-scan-vis True \
  --debug-scan-rays True

# 显示安全落足相关的 foot scan 点和 virtual terrain edge。
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-foot-scan-vis True \
  --debug-virtual-edge-vis True
```

常用 debug 选项含义：

- `--debug-camera-vis True`: 显示 camera sensor 的位置和朝向 marker。
- `--debug-depth-image True`: 弹出 OpenCV 窗口，显示 policy observation 中最新的 depth frame。
- `--debug-depth-follow-viewer False`: depth 窗口不跟随 native viewer 当前选中的 env。
- `--debug-depth-env-idx <id>`: 固定显示指定 env 的 depth。
- `--debug-lock-env-camera True`: native viewer camera 锁定当前/指定 env，便于观察同一个环境。
- `--debug-terrain-scan-vis True`: 显示 terrain-scan / height_scan 命中点。
- `--debug-foot-scan-vis True`: 显示左右脚下 height scanner 和 leg volume points。
- `--debug-virtual-edge-vis True`: 显示 virtual terrain edge，用于检查 `feet_near_edge` 的边缘来源。
- `--debug-scan-rays True`: 在 terrain/foot scan 可视化中额外显示 ray 线段。

PyTorch recurrent policy 在每个环境 done 后会单独清空 spatial memory 和 belief，避免新 episode 继承上一条路线的状态。

### Train Commands

以下命令均从仓库根目录运行。

基础训练：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-A2-v0
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-G1-v0
```

指定 GPU 和环境数量：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 \
  --device cuda:0 \
  --num-envs 512
```

提交长训练前的单 iteration smoke test：

```bash
WANDB_MODE=disabled python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Depth-Belief-Go2-v0 \
  --device cuda:0 \
  --num-envs 8 \
  --agent.max_iterations 1
```

设置实验后缀、随机种子、迭代数和 checkpoint 间隔：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-A2-v0 \
  --agent.run_name a2_belief_seed_1 \
  --agent.seed 1 \
  --agent.max_iterations 50000 \
  --agent.save_interval 500
```

从已有 run 恢复训练：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 \
  --agent.resume True \
  --agent.load_run 2026-07-31_16-21-54 \
  --agent.load_checkpoint 'model_5000.pt'
```

`--agent.load_run` 也可以是绝对 run 目录。`--agent.load_checkpoint` 支持正则表达式，例如 `'model_.*.pt'` 会选择匹配的最新 checkpoint。注意 `--agent.*` 和 `--env.*` 是配置字段 override，字段名使用下划线。

训练时录制视频：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 \
  --video True \
  --video-length 400 \
  --video-interval 2000
```

带 MuJoCo native viewer 训练，适合小环境数调试：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 \
  --num-envs 8 \
  --viewer native \
  --viewer-fps 60
```

多 GPU 训练：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 \
  --gpu-ids all

python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 \
  --gpu-ids '[0,1]' \
  --torchrunx-log-dir /tmp/instinctmj_torchrunx
```

查看脚本当前支持的全部顶层参数：

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Parkour-Depth-Belief-Go2-v0 --help
```

### Play Commands

默认情况下，play 会在相应 experiment log 目录中自动选择最新 run 的最新 checkpoint。Go2/A2 的同一个 task ID 会自动加载 play env config；G1 使用专门的 `-Play-v0` task。

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-A2-v0
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-G1-Play-v0
```

选择指定 run 的最新 checkpoint：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --load-run 2026-07-31_16-21-54
```

`--load-run` 在 play 中是相对于对应 experiment log 目录的 run-name 正则表达式，不是绝对路径。需要使用绝对路径时，直接传 checkpoint：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --checkpoint-file /absolute/path/to/model_5000.pt
```

同时指定 run 和 checkpoint 文件名/正则：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-A2-v0 \
  --load-run '2026-07-31_.*' \
  --checkpoint-pattern 'model_5000.pt'
```

指定 viewer、GPU 和环境数量：

```bash
# Local MuJoCo window
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --viewer native --device cuda:0 --num-envs 32

# Browser-based Viser viewer
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --viewer viser --device cuda:0 --num-envs 32
```

实时检查相机位置和输入 policy 的 depth packet。默认 depth 窗口跟随 native viewer 当前选中的 env：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --viewer native \
  --device cuda:0 \
  --num-envs 32 \
  --debug-camera-vis True \
  --debug-depth-image True
```

`--debug-camera-vis` 会打开 mjlab camera sensor 的 debug marker，用来确认相机挂载位置和朝向；`--debug-depth-image` 会弹出 OpenCV 窗口显示当前 policy observation 里的 `depth_packet` 第一帧。它显示的是 policy 实际收到的归一化/延迟后的深度输入，不是未处理的 MuJoCo raw depth。

无界面 rollout：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --viewer none \
  --max-steps 2000 \
  --device cuda:0 \
  --num-envs 64
```

录制 play 视频：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --viewer none \
  --video True \
  --video-length 1000 \
  --video-width 1280 \
  --video-height 720 \
  --video-dir /tmp/go2_depth_belief_video
```

不用 checkpoint 检查环境、传感器和动作接口：

```bash
# Zero-action policy
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 \
  --agent zero --viewer native

# Random-action policy
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-A2-v0 \
  --agent random --viewer native
```

调试时关闭可视化标记或 episode termination：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-G1-Play-v0 \
  --no-debug-vis True \
  --no-terminations True
```

查看全部 play 参数：

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Depth-Belief-Go2-v0 --help
```

### Current ONNX Limitation

当前 `--export-onnx` 只适用于 stateless actor/depth encoder，不能序列化 depth-belief policy 的 recurrent `M_t` 和 `B_t`。因此不要对以上 depth-belief tasks 使用 `--export-onnx`、`--use-onnx` 或 `--no-resume`。部署导出器需要先把 memory 和 belief 显式改为 ONNX 输入/输出，并在部署端保持 episode reset 状态。

## Onboard Joint Order

If you deploy the exported ONNX policy in `instinct_onboard`, make sure `instinct_onboard/instinct_onboard/robot_cfgs.py` uses the `InstinctMJ` MuJoCo joint order instead of the older InstinctLab-style shoulder-first order.

Current `instinct_onboard` `sim_joint_names` order is shoulder-first:

```python
[
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "waist_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]
```

`InstinctMJ` G1 MJCF order is:

```python
[
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
```

When switching `instinct_onboard` to the `InstinctMJ` order, update the following in `instinct_onboard/instinct_onboard/robot_cfgs.py` together:

1. Replace `sim_joint_names` with the `InstinctMJ` order above.
2. Recompute `joint_map` from `real_joint_names` using the same order:

```python
joint_map = [real_joint_names.index(name) for name in sim_joint_names]
```

3. Reorder every array that is documented as "in simulation order" to match the new `sim_joint_names`, especially `joint_signs`, `joint_limits_high`, `joint_limits_low`, and `torque_limits`.

You can safely generate those arrays by name instead of editing indices by hand:

```python
old_sim_joint_names = [
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "waist_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]

def reorder_from_old(values, sim_joint_names):
    by_name = {name: values[i] for i, name in enumerate(old_sim_joint_names)}
    return [by_name[name] for name in sim_joint_names]
```

This matters because `instinct_onboard/instinct_onboard/agents/base.py` and `instinct_onboard/instinct_onboard/agents/parkour_agent.py` both parse observation and action tensors by iterating `sim_joint_names`. If the onboard order stays on the old InstinctLab convention while the exported `InstinctMJ` config/ONNX uses MJ order, joint observations, action offsets, action scales, and zero-action masks will all be misaligned.

## Common Options

- `--num-envs`: Number of parallel environments (default varies by task)
- `--load-run`: Run name to load checkpoint from for playing
- `--video`: Record training/playback videos
- `--export-onnx`: Export the trained model to ONNX format for onboard deployment during playing
- `--use-onnx`: Use the ONNX model for inference during playing
