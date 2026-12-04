# 11-20 NoShoe stair contact and edge run

Run: `logs/instinct_rl/g1_parkour_no_shoe_edge_curriculum/2026-11-20_11-25-52_11-20-noshoe-stair-contact-edge`

The run has checkpoints through `model_26000.pt`. Its saved configuration contains the dedicated `stair_foot_contacts` sensor, the per-contact riser stumble check, and support-tread edge scoring. The training curve averages are from the last 1,000 iterations before each checkpoint.

| Iteration | Episode steps | XY velocity error | Near target ratio | Foot slide | Stumble reward | Edge reward | Penetration reward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12k | 982.8 | 0.2266 | 0.4681 | -2.293 | -0.0857 | -0.0175 | -0.4564 |
| 18k | 986.7 | 0.2096 | 0.4893 | -2.073 | -0.0553 | -0.0222 | -0.3998 |
| 22k | 983.1 | 0.2093 | 0.4824 | -2.164 | -0.0529 | -0.0230 | -0.4410 |
| 26k | 986.2 | 0.2028 | 0.4831 | -2.028 | -0.0458 | -0.0205 | -0.3581 |

The global training metrics are stable after 18k. Velocity tracking and foot slide improve through 26k. The dedicated stumble reward remains more negative than the old aggregate metric because it now catches short riser contacts that the old force reduction could miss. That value is therefore a detection signal and is not directly comparable to the 11-16 reward curve.

## Same-scene replay

The 26k checkpoint and the 11-16 `model_22000.pt` baseline were replayed in the same current environment with seed 42. Each terrain direction used 3 environments, 500 control steps, and a forward target. The evaluator recorded physical tread contacts, alternating adjacent-height landings, edge distance at contact, riser contact frames, and stumble frames.

| Stair geometry | Direction | Alternating adjacent landings | Edge distance <=3cm | Riser contact frames | Stumble frames, overlap with riser |
| --- | --- | ---: | ---: | ---: | ---: |
| 28 x 14 cm | baseline 11-16, down | 15/15 | 7/18 | 29 | 1, 1 |
| 28 x 14 cm | baseline 11-16, up | 15/15 | 10/18 | 38 | 1, 0 |
| 28 x 14 cm | contact-edge 26k, down | 15/15 | 1/18 | 1 | 1, 1 |
| 28 x 14 cm | contact-edge 26k, up | 15/15 | 7/18 | 1 | 1, 1 |
| 28 x 18 cm | contact-edge 26k, down | 15/16 | 3/19 | 4 | 5, 4 |
| 28 x 18 cm | contact-edge 26k, up | 15/15 | 7/18 | 0 | 3, 0 |
| 33 x 20 cm | contact-edge 26k, down | 10/13 | 1/16 | 4 | 4, 4 |
| 33 x 20 cm | contact-edge 26k, up | 12/12 | 0/15 | 0 | 0, 0 |

The 28 x 14 cm result is the most relevant to the school stairs. It preserves the baseline's one-step gait while reducing edge-near landings from 17/36 to 8/36 and riser contact frames from 67 to 2 in this small fixed-seed test. The 28 x 18 cm and 33 x 20 cm cases show that higher steps still produce occasional riser contacts or two feet on one descending tread.

The replay data is in `contactedge26k_28x14.json`, `contactedge26k_28x18.json`, and `contactedge26k_33x20.json`. The result is a small fixed-seed simulation check, not a success rate over random terrain and seeds.
