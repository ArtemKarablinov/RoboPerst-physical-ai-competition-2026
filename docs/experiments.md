# Experiments

Every idea we tested, with its numbers. Read them with the noise in mind:

- **HB50** is our local set of 50 hard MolmoSpaces episodes. Two runs of the same image change 6 or 7 of the 50.
- **Board, stage 1** has 320 episodes. Eight runs of one image scored from 189 to 198.
- **Board, stage 2** has 210 tasks. Between two runs, 24 % of the tasks change on paths that we did not touch. One run has a
  standard deviation of about 0.024 in Total.

"Pairs" counts episodes that only the new version won, against episodes that only the old one won.

## What helped

| Idea | Evidence | Kept |
|---|---|---|
| Use a model trained in the simulator at hand | Board: MolmoBot 139 of 320, against 96 for MolmoAct2 | Yes |
| Use FLUX for RoboLab | Board: 0.63 and 0.40 on its two parts, against 0.24 and 0.22 for our image without FLUX | Yes |
| Send the lab-like tasks of MolmoSpaces to FLUX | Board: 18 of 55, against 12. On the 41 tasks that moved: 10, against 3 | Yes |
| Let MolmoBot play 16 actions per call, not 8 | Board: 162, against 144. Local: 24 of 82, against 17 | Yes |
| Compile MolmoBot's action head | 511 ms per call, against 907. Board: 176, against 162 | Yes |
| Play MolmoBot's motion 1.75 times faster | HB50: 28, against 25. Episodes that succeed are 23 % shorter | Yes |
| Nudge the arm when it stalls | 12 stall-prone episodes: 1 stall and 5 successes, where 5.3 and 2.1 were expected. HB50: 31, against 28 | Yes |
| Encode instructions outside the GPU queue | The slowest call fell from 14.9 s to 11.3 s under a heavier load | Yes |

## What changed nothing we could measure

| Idea | Evidence | Kept |
|---|---|---|
| Find the left shoulder camera | Board: 207, against 205. The finder itself is right in 99.6 % of the cases | Yes, it costs nothing |
| 5 sampling steps for MolmoBot, not 10 | Board: 179, against 183. HB50: 25, against 26 | Yes, it is faster |
| Start from zero noise | HB50: 28, against 28 | No |
| Faster playback for pick tasks only (2.0 times) | 52 of 100, against 51 | No |
| Store the MolmoAct2 weights in fp8 | Same answers, 0.4 GB of GPU memory saved, 18 % slower with 12 episodes | No |
| Serve several FLUX requests as one batch | The time per request stays the same on an L4: 0.44 s. With 12 episodes the slowest 1 % took 7.2 s, against 5.4 s | No |

## What made it worse

| Idea | Evidence | Why, as far as we know |
|---|---|---|
| Fine-tune MolmoAct2 on 36 of its own successes | Local: 19 of 94, against 13. Board: **83 of 320, against 96** | The local set did not look like the board. The two board runs also used different step counts |
| Fine-tune MolmoBot's action head (LoRA) | HB50: 24, against 28. Board: **180, against 203 and 189** | Not studied further |
| Fine-tune MolmoBot to open things | 3 of 60, against 6. Played 1.5 times faster: 5 | It copied the slow planner that made the demonstrations: first grasp after 12.1 s, not 3.8 s |
| Fine-tune MolmoBot to close things | 23 of 60, against **42 for FLUX as published** | The same slow approach |
| Use FLUX for all of MolmoSpaces | Board: 69 of 320, against 203 | It matches the other models only on closing: 22 of 30 |
| Plan the next chunk while the arm still moves (real-time chunking), in three versions | First: 950 jumps of more than 0.3 rad in 35 episodes, against 23. New plan tied to the old one: a tie over 35 episodes, and the arm travels 2.5 times as far. Asking earlier: HB50 21, against 25 | The arm swings between two plans at every chunk |
| Play everything 2.0 times faster | HB50: 26, against 28 for 1.75 | The faster it plays, the less closely the arm follows |
| Send JPEG images to MolmoBot | HB50: 30, against 37. Pairs: 2 won, 9 lost | Suggestive only. For FLUX the same test showed no loss |
| 4 sampling steps for FLUX beside MolmoBot | 1.8 s per call, against 0.5. Under full load: 853 holds in 59 episodes | The queue grows faster than it drains |

## What we did not test

- **The larger FLUX versions on tasks.** On the same images their motions differ from those of the one-step version by about
  0.11 rad, where a whole chunk moves 0.2 rad. We do not know which is better. The uncompressed versions need about 32 GB.
- **Fine-tuning FLUX.** Other finalists did. See the [write-up](../WRITEUP.md#3-what-happened-on-the-real-robot).
- **Our local tests on the real robot.** Every number on this page is from simulation.
