# Native AMP shoe student: sim-to-real review, 2026-11-16

Scope: static review of the aligned-terrain run, InstinctMJ, instinct_onboard,
and locally available parkour repositories. These local repositories may include
modifications; this is evidence about the inspected code, not a claim about every
setting in the published papers. No hardware latency measurements were available.

## Findings

1. The saved student camera observation samples eight images at five control-step
   intervals, with a 0–1-step extra delay (nominally 0–20 ms). Camera pose and pixel
   noise are randomized, but there is no explicit low-frequency capture/hold or
   frame-drop process in this configuration. A 0.7-second history is not itself
   0.7 seconds of latency: the newest frame remains current or one step old.
2. Onboard reads shared memory before inference. There is no demonstrated fixed
   extra policy-step delay. However, capture timestamps are not propagated, host
   shared-memory timestamps are not consumed, and history sampling counts control
   callbacks instead of elapsed capture time. The real frame ages are unknown.
3. Onboard nearest-neighbor resize and inpainting of depth below 0.2 m precede
   Gaussian blur. Simulation has pixel artifacts and blur but not the same
   inpainting. Real camera intrinsics are not used to remap pixels into the
   simulated camera model. Edge fidelity/calibration must be checked separately
   from timing.
4. NativeAmp-Shoe changes the collision model to shoes, but retains the base
   hybrid's no-shoe reward/sensor geometry. Foot-plane offset is 0.035 instead of
   0.058 m; edge points use z=-0.04 instead of -0.058 m; volume sampling also
   retains the no-shoe grid. The shoe depth teacher uses x_min=-0.06 and z bounds
   [-0.063, -0.023]. This is a concrete alignment omission, not proof of the
   hardware failure's root cause. XY edge distance is only indirectly affected
   by the z offset through foot orientation/edge filtering.
5. Actuator delay is already configured: 0–2 physics steps, nominally 0–10 ms.
   It must not be confused with the separate visual delay. Saved events include
   material randomization, camera offsets and pushes, but no mass/COM or motor
   strength/PD-gain randomization. Such dynamics variation should be calibrated
   before widening it.
6. The previous paired benchmark used nominal dynamics, no external pushes and
   no proprioceptive noise. Its high success rates establish basic traversal,
   not robustness to the above timing, geometry and sensing discrepancies.

## Code comparisons

- Robot Parkour Go2 distillation:
  `/home/ustc/robot/code/parkour/legged_gym/legged_gym/envs/go2/go2_distill_config.py:74`
  sets camera latency to 80–142 ms and refresh period to 100 ms. The implementation
  in `envs/base/legged_robot_noisy.py` holds a delayed frame between refreshes.
  Its camera configuration also randomizes FOV. These values are examples of
  explicit timing modeling, not recommended measurements for this G1.
- Extreme Parkour:
  `/home/ustc/robot/code/IROS2025_Parkour/extreme-parkour/legged_gym/legged_gym/envs/base/legged_robot_config.py:90`
  sets update_interval=5, buffer_len=2 and 58x87 image input. `legged_robot.py:159`
  passes `depth_buffer[:, -2]` to the student. The runner uses a recurrent depth
  backbone and teacher action supervision; its latent matching call is commented
  out in the inspected training loop. Thus successful distillation does not
  establish that an additional latent loss is necessary here.
- PHP local WBT port:
  `/home/ustc/robot/humanoid/php_parkour/wbt_training/config_values/depth_distillation.py:131`
  configures latency_frame=(3,4), image size 58x87, holes enabled, and a separate
  noise-free teacher observation group. The timestep semantics of that external
  sensor implementation were not established, so no millisecond conversion is
  claimed.

## Minimal next experiment

First correct only the shoe sensor/reward geometry; retain reward weights,
architecture, command curriculum and the 25% teacher-episode setting.

Independently evaluate the frozen existing policy under controlled visual lag
(0,20,40,60,80,100 ms), capture/hold rates (50,30,15 Hz), and small camera-pitch
offsets. Use identical stair geometries, initial states and fixed 0.5 m/s commands.
Measure stair-wall contacts, landing edge distance and failures in addition to
goal success. These are sensitivity tests, not measured real-world noise ranges.

Add onboard timing/depth diagnostics as previously planned. Use their measured
frame ages, duplication and preprocessing differences to select a modest visual
randomization range for a separate student fine-tuning run. Delay and hold apply
to the whole depth history consistently, preserving the trained 100 ms spacing.
Increase the sensor history capacity if the maximum sampled lag requires it.

The current depth teacher sees the same raw depth terms extracted from student
observations. For substantial student-only lag/corruption, preserve a separate
teacher observation path at the teacher's validated timing/noise distribution;
otherwise delayed teacher errors can become distillation targets. Preserve the
existing action-scale conversion and teacher observation normalization.

Do not change the network again unless sensitivity and visual ablation evidence
identify insufficient perception capacity. Larger images/recurrent processing
would invalidate some encoder transfer assumptions and deserve a separate study.
