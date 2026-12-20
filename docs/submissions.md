# Submissions

All 33, in order. The same tables as CSV: [stage 1](../results/submissions_stage1.csv),
[stage 2](../results/submissions_stage2.csv). Dates are in 2026.

## Stage 1: MolmoSpaces, 320 episodes

| Date | Submission | What changed | Score | Pick (116) | Pick and place (144) | Open (30) | Close (30) |
|---|---|---|---|---|---|---|---|
| 10-28 | `117e12c3e85e80d5` | MolmoAct2-DROID as published, 5 sampling steps | 96 | 35 | 37 | 3 | 21 |
| 10-28 | `49f8b46a3dc390ff` | π0.5-DROID as published | 56 | 30 | 10 | 3 | 13 |
| 11-02 | `2f0b57d1136377fb` | MolmoAct2, 20 steps, all 15 actions of a chunk | 66 | 19 | 25 | 1 | 21 |
| 11-03 | `6c0ccae633e856c1` | MolmoAct2 fine-tuned on our own successes (A) | error | – | – | – | – |
| 11-05 | `1b6292deb7bfd1c1` | MolmoAct2 fine-tuned on our own successes (B), 10 steps | 83 | 27 | 34 | 2 | 20 |
| 11-05 | `125bc4dcb094e78f` | MolmoBot-DROID for everything, 8 actions per call | 139 | 61 | 65 | 2 | 11 |
| 11-06 | `7e79ef295ad9577f` | Router: open and close to MolmoAct2, the rest to MolmoBot | 144 | 65 | 57 | 2 | 20 |
| 11-06 | `42ef88e478df1b05` | MolmoBot plays 16 actions per call; "next to" to MolmoAct2 | 162 | 64 | 76 | 3 | 19 |
| 11-06 | `3eeee1a3f5c44a6e` | MolmoBot action head compiled (907 to 511 ms per call) | 176 | 76 | 77 | 3 | 20 |
| 11-06 | `519735169327ff08` | MolmoAct2 route with 5 steps and compiled | 183 | 69 | 90 | 2 | 22 |
| 11-07 | `197c7e634720187d` | MolmoBot with 5 sampling steps, not 10 | 179 | 76 | 79 | 1 | 23 |
| 11-07 | `25399ec5875a69ad` | MolmoBot motion played 1.5 times faster | 186 | 78 | 85 | 2 | 21 |
| 11-07 | `18255016c4ae8ce2` | MolmoBot motion played 1.75 times faster | 198 | 83 | 89 | 4 | 22 |
| 11-07 | `643b2cb04e9ba566` | Same image again | 193 | 79 | 89 | 4 | 21 |
| 11-07 | `54f13a3cbf5b3eef` | Same image again | 193 | 72 | 96 | 2 | 23 |
| 11-08 | `6a767cedf7446e51` | Same image again | 198 | 82 | 93 | 3 | 20 |
| 11-08 | `52b47bf8fe119d6c` | Same image again | 194 | 75 | 94 | 3 | 22 |
| 11-08 | `1303176176ffa9` | Same image again | 189 | 81 | 82 | 6 | 20 |
| 11-08 | `36b00b4e21293710` | Same image again | 191 | 84 | 86 | 2 | 19 |
| 11-08 | `37e3ff016cf9811a` | Same image again | 191 | 86 | 84 | 2 | 19 |
| 11-09 | `c59445129f18c1c` | FLUX 3 Action for everything (a check, not an entry) | 69 | 28 | 16 | 3 | 22 |
| 11-09 | `4b9d93dee4a5aad9` | Open also to MolmoBot, at normal speed | 203 | 83 | 95 | 4 | 21 |
| 11-09 | `4dc43b093e781c1b` | Same image again | 189 | 78 | 87 | 3 | 21 |
| 11-09 | `78ac47ac57001077` | The same with a LoRA on MolmoBot's action head | 180 | 72 | 82 | 5 | 21 |
| 11-09 | `1a4fd5c36bdac751` | First image with MolmoBot and FLUX: close and "next to" to FLUX | 196 | 83 | 90 | 3 | 20 |
| 11-10 | `301a93dd724d265` | Nudge the arm when it stalls | 205 | 78 | 99 | 5 | 23 |
| 11-11 | `6848718936bde60b` | Find the left shoulder camera | 207 | 82 | 100 | 3 | 22 |
| 11-13 | `4278e5e9ae991c3d` | The same, with more logging | 207 | – | – | – | – |
| 11-14 | `396c69327b262cc4` | The two-simulator image with holds and input guard | 199 | – | – | – | – |

**How much luck is in a score?** We sent one image eight times on 7 and 8 November: 198, 193, 193, 198, 194, 189, 191 and
191. The mean is 193.4. Its first run, 198, looked like a gain of 12 over the version before. Most of that was luck.

## Stage 2: MolmoSpaces and RoboLab, 210 tasks

Each simulator has 50 standard tasks and 55 tasks in scenes that look like the organisers' lab.

| Date | Submission | What changed | MolmoSpaces, standard | MolmoSpaces, lab | RoboLab, standard | RoboLab, lab | Total |
|---|---|---|---|---|---|---|---|
| 11-25 | `34be66586973f6c0` | A stage-1 image; the platform had an internal error | error | – | – | – | – |
| 11-26 | `4cf929fc7663b4b6` | A stage-1 image: MolmoBot and MolmoAct2, no FLUX | 0.520 | 0.182 | 0.235 | 0.218 | 0.284 |
| 11-27 | `7cda0c4346aa7708` | MolmoBot and FLUX: RoboLab to FLUX | 0.580 | 0.218 | 0.631 | 0.400 | 0.450 |
| 11-28 | `7f09ee7c3b0367ab` | The lab task families of MolmoSpaces also to FLUX (final entry) | 0.620 | 0.327 | 0.577 | 0.436 | 0.485 |

The second and third rows are the clearest comparison that we have. With FLUX on RoboLab, its two parts went from 0.235 and
0.218 to 0.631 and 0.400.

The Total is the mean of the two simulators, and each simulator is the mean over its 105 tasks. A failed standard RoboLab
task counts for the share that the robot completed.

We sent nothing after 28 November. We had no change that we could show to be better than noise, and the last scored
submission is the final entry, even when it is worse.
