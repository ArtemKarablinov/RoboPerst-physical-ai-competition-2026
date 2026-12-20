# The real robot

The finale ran from 14 to 18 December 2026 on Franka arms in Positronic's lab. An episode is a success when the arm
finishes the task within two minutes. Our image solved **132 of 180 episodes, 73 %**: the highest rate of the 14
finalists, though not by a margin that the test can confirm.

All numbers come from the public replays on [competition.phail.ai](https://competition.phail.ai). The tables are in
[`results/finale.csv`](../results/finale.csv) and [`results/robot_by_task.csv`](../results/robot_by_task.csv).

## Our episodes by task

"Others" are the four teams that were tied with us: JL_W, LSD, Mario Gemoll and t.

| Task | RoboPerst | Others |
|---|---|---|
| Put the bowl in the open drawer | 12 / 15 | 46 / 59 (78 %) |
| Place the fork in the cup | 7 / 14 | 31 / 55 (56 %) |
| Put the orange cup inside the blue cup and then put the yellow cup inside the orange cup | 12 / 14 | 40 / 58 (69 %) |
| Remove the pen from the cup and put it on the storage box | 13 / 14 | 38 / 55 (69 %) |
| Put the spoon in the bowl | 5 / 13 | 37 / 50 (74 %) |
| Remove the pen from the storage box and put it on the table | 10 / 11 | 41 / 44 (93 %) |
| Pick up the spoon from the basket and put it on the table | 7 / 11 | 33 / 44 (75 %) |
| Pick up the marker from the book and put it in the box | 1 / 11 | 5 / 47 (11 %) |
| Put the spoon in the basket | 7 / 11 | 26 / 44 (59 %) |
| Put the marker in the bowl | 9 / 10 | 31 / 40 (78 %) |
| Remove the spoon from the drawer | 8 / 9 | 33 / 45 (73 %) |
| 16 more tasks with 1 to 5 episodes each | 41 / 47 | 142 / 186 (76 %) |
| **All** | **132 / 180 (73 %)** | **503 / 727 (69 %)** |

- **Better than the others:** taking the pen out of the cup, and putting cups inside each other.
- **Worse:** putting the spoon in the bowl. We have not watched these episodes closely enough to say why.
- **Hard for everyone:** taking the marker from the book and putting it in the box.

With 9 to 15 episodes per task, chance alone moves one row by two or three successes.

## How episodes ended

| | Success | Failed | Out of time | Stopped for safety | Median time of a success |
|---|---|---|---|---|---|
| **RoboPerst** (180) | 73.3 % | 22.8 % | 2.8 % | 1.1 % | 20.2 s |
| JL_W (183) | 69.4 % | 24.0 % | 5.5 % | 1.1 % | 20.1 s |
| LSD (184) | 69.0 % | 21.2 % | 7.1 % | 2.7 % | 19.7 s |
| Mario Gemoll (180) | 69.4 % | 26.1 % | 3.9 % | 0.6 % | 19.6 s |
| t (180) | 68.9 % | 20.6 % | 9.4 % | 1.1 % | 19.8 s |

## What we can say, and what we cannot

**Supported by the data:**

- We were in the leading group. Our rate is 4.1 points above the other four teams taken together (95 % confidence interval
  −3.1 to 11.4, p = 0.28). If all five teams were equally good, the best one would lead the second by as much as we did,
  3.9 points, about one time in seven. To detect a gap of 4 points reliably, each team would need about 2,000 episodes.
- The public simulation score did not predict the robot. Over the 14 finalists the rank correlation is −0.16 with the
  public Total, −0.21 with its RoboLab half, and −0.36 with the final simulation run.

**Likely, but not proven:**

- An unmodified general model was a good choice. The finalists that have published a fine-tuned or a different model did
  worse (see the [write-up](../WRITEUP.md#why-did-it-do-so-well)), but they are only four teams, and they
  differ in more than the model.

**Not known:**

- Which model answered each finale episode. We have no logs from the finale. Our code sends the robot to FLUX, and a
  [test on 20 December](reproducing.md#what-we-measured) confirms it for requests that look like the robot's.
- Whether JPEG images would have been faster. The organisers advised them, because raw images can take seconds on the
  robot's network. We kept raw images after a local test (see [experiments](experiments.md)). Our successes took as long
  as the other teams'.
