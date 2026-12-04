# Hybrid student 消融训练

本套主消融使用 **修正版 BlindScale**，不是历史 10-25 / model_34000.pt 的训练复现。历史评估结果不能作为这些组的 Full seed。

## 六组任务

任务前缀统一为 `Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-`，后缀为 `-v0`。

| variant | 任务名中间部分 | Blind actor/critic 迁移 | Depth actor/critic encoder 迁移 | Teacher episode | Temporal |
|---|---|---|---|---|---|
| full | Full | 是 | 是 | 25% | 0.1 |
| plain_dual | PlainDual | 否 | 否 | 25% | 0.1 |
| no_depth_transfer | NoDepthTransfer | 是 | 否 | 25% | 0.1 |
| no_blind_transfer | NoBlindTransfer | 否 | 是 | 25% | 0.1 |
| no_teacher_episodes | NoTeacherEpisodes | 是 | 是 | 0% | 0.1 |
| no_temporal | NoTemporal | 是 | 是 | 25% | 0 |

前四组是论文主实验的 2×2 迁移消融，各 3 个独立训练 seed，共 12 次训练。后两组是可选的训练机制分析，不纳入“初始化有效性”的主结论。关闭 teacher episode 时仍在 student 访问状态上查询 teacher，继续 action MSE。关闭 temporal 时保留逐帧 action MSE。

## 固定设置

- 相同 CNN+MLP encoder、actor/critic 结构和 observation/history。
- 相同 BlindScale 环境、rough/parkour 分布、recovery reset、termination、reward、command curriculum。
- 相同 blind proprio + depth teacher depth 的固定归一化统计，不因取消权重迁移而改成在线学习统计。
- 相同初始 exploration std（从 blind checkpoint 复制）及视觉输入列的小随机初始化（std=1e-4）。PlainDual 表示不迁移学习得到的 actor/critic/encoder 权重，**不表示去掉归一化先验或随机化探索尺度**。
- 各网络参数均继续参与训练，不冻结迁移的 encoder。
- student 采用 blind 物理动作尺度。Depth action/history 经目标关节角等价换算，所有组使用相同 action MSE 单位。
- PPO 只使用 student 执行样本；teacher/student 执行样本均使用对应 action MSE。Replay 关闭。
- 默认每轮 24 steps/env、5 epoch、4 minibatch、2048 env、20k iterations；种子42/43/44。所有 teacher 执行交互也计入环境步数预算。预算可调整，但同一比较必须一致。

权重路径固定在 `instinct_rl_hybrid_ablation_cfg.py`，均为仓库相对路径：

- Blind：`logs/instinct_rl/g1_parkour_aligned_blind_teacher/2026-10-09_19-15-44_10-9-aligned_blind/model_35000.pt`
- Depth：`logs/instinct_rl/g1_parkour_no_shoe_edge_curriculum/2026-10-28_14-05-59_10-28-no-step-stair-curriculum/model_28000.pt`

## 运行

单独训练一组（使用当前激活的 instinctMJ 环境）：

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-Full-v0 \
  --device cuda:0 --num-envs 2048 \
  --agent.seed 42 --agent.run_name full_seed42 \
  --agent.max_iterations 20000
```

先只生成默认 12 组命令与计划，不启动训练：

```bash
python -m instinct_mj.scripts.instinct_rl.train_hybrid_ablations \
  --manifest outputs/hybrid_ablation_plan.json
```

顺序执行默认 12 组主消融（耗时较长，建议按 GPU 手动拆分任务）：

```bash
python -m instinct_mj.scripts.instinct_rl.train_hybrid_ablations \
  --device cuda:0 --num-envs 2048 --execute
```

只执行可选组的一个 seed：

```bash
python -m instinct_mj.scripts.instinct_rl.train_hybrid_ablations \
  --variants no_teacher_episodes no_temporal --seeds 42 --execute
```

训练名分开写入 `logs/instinct_rl/g1_parkour_hybrid_ablation_<variant>/`。启动器遇到失败会停止；重复执行不会自动跳过已训练的任务，续训应使用标准 train 入口的 resume 参数。不要把 smoke 验证计为独立训练结果。

## 统一评估

所有组预先固定 checkpoint 选择规则。例如统一评估 iteration 2k/4k/6k/8k/10k/12k/16k/20k，以20k作为最终表格；学习曲线使用相同中间 checkpoints。不得各任务挑最优 checkpoint。

```bash
python -m instinct_mj.scripts.instinct_rl.benchmark_hybrid \
  --task Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-Full-v0 \
  --checkpoint logs/instinct_rl/g1_parkour_hybrid_ablation_full/<run>/model_20000.pt \
  --output outputs/ablation_full_seed42/parkour \
  --policy student --mode parkour --seeds 42 43 44 --repeats 8
```

对每组重复 `parkour`、`rough`、`push`、`recovery` 四个 mode，并匹配 task 名。`--seeds` 是评估 reset seeds，不能替代多次训练。原生 teacher 的推理、归一化和物理动作单位由 benchmark 正确恢复；没有 teacher 接管。最终表按三个训练 seed 的指标均值±样本标准差报告，并保留每个训练 seed 的原始回合记录。

## 已做验证

- CPU synthetic-teacher 回归：四种迁移组合、随机初始化一致性、固定归一化、探索噪声、encoder梯度和保存/恢复。
- 动作尺度、动作历史换算及 PPO teacher-sample mask 回归。
- PlainDual 实际 CUDA 环境8 env、2 rollout steps、1个iteration的完整采样与优化 smoke；仅验证代码路径，不代表收敛或性能。
- 未启动12/18次完整训练。

## 论文实验3：现有run与学习曲线

2026-11-03检查了本地28个hybrid训练目录：没有四组匹配的完整初始化消融。旧teacherencoder、recurrent、attention、newteacher、fullVel等不能当作本实验的随机种子。唯一具名ablation是PlainDual的1轮smoke。远端未同步的run不在这次审计范围内。

建议先运行seed42的四组检查训练能否稳定，然后在**相同预算**下补seed43/44。只运行一个seed的对比可作为预实验，不能填三seed均值±标准差。

```bash
# 四个主配置，一个seed；顺序执行。
python -m instinct_mj.scripts.instinct_rl.train_hybrid_ablations \
  --variants full plain_dual no_depth_transfer no_blind_transfer \
  --seeds 42 --num-envs 2048 --device cuda:0 --execute

# 再补另外两个seed（不要重复执行seed42）。
python -m instinct_mj.scripts.instinct_rl.train_hybrid_ablations \
  --seeds 43 44 --num-envs 2048 --device cuda:0 --execute
```

默认20k iterations。若改成10k预算，所有组和训练seed必须统一。训练曲线评估默认checkpoint为2k/4k/6k/8k/10k/12k/16k/20k；缺失checkpoint会记入missing，不猜测结果。前四组以外的两个task仍保留代码，但当前论文初始化实验不要求运行它们。

填写run清单JSON，例如：

```json
{"runs":[
  {"variant":"full", "seed":42,
   "run_dir":"logs/instinct_rl/g1_parkour_hybrid_ablation_full/<实际run目录>"}
]}
```

12个run的模板已保存到材料目录 `data/sim_comparison_teacherencoder34000_20261028/paper_experiments_20261103/ablation_runs.template.json`。复制模板并填写实际目录。

```bash
# 默认只生成计划并汇总已有评估，不启动新评估。
python -m instinct_mj.scripts.instinct_rl.evaluate_hybrid_ablation_curves \
  --runs /path/to/ablation_runs.json --output outputs/initialization_curves

# 启动固定测试集评估；只有student执行。
python -m instinct_mj.scripts.instinct_rl.evaluate_hybrid_ablation_curves \
  --runs /path/to/ablation_runs.json --output outputs/initialization_curves \
  --modes parkour recovery --execute

# 最终表：相同最终checkpoint，补齐四类能力。
python -m instinct_mj.scripts.instinct_rl.evaluate_hybrid_ablation_curves \
  --runs /path/to/ablation_runs.json --output outputs/initialization_final \
  --iterations 20000 --modes parkour recovery rough push --execute
```

输出每个training seed的CSV、三seed均值/样本SD JSON、PDF/PNG曲线。缺少第三个训练seed时，只保留已有单seed记录，不生成三seed曲线。不能把评估reset seeds42/43/44当作三个训练seed。

工具检查固定teacher、优化器设置、normalizer配置、网络和完整环境配置在组间匹配，允许seed和两个迁移开关不同；校验缓存协议及checkpoint hash。横轴按标准runner从头训练的保存时序统计总环境交互，含teacher动作：周期性`model_k`在第k+1次更新后保存，最终`model_max_iterations`在计数递增后保存。为避免错误推断，当前工具不支持直接从resume文件名推算总步数；续训run需另附准确的累计交互记录后扩展工具。

已有实验1/2的数据与tex已按“能力整合”和“视觉验证”重新组织，初始yaw、地形seed敏感性不作为正文主实验。新Full收敛后仍需用其重新执行实验1/2。

预算更新（2026-11-03）：全部消融task与启动器默认均为20k；10k是共同中间检查点。快速10k预实验可加 `--max-iterations 10000`，但四组/所有seed必须统一，最终评估改用`--iterations 10000`。20k结果用于有限预算下的学习效率比较，不预先认定四组均已收敛。原有command curriculum保持不变（10k开始、20k结束），因此不能将20k结果解释为最终全速度范围的充分训练表现。
