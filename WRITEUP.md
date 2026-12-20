# The best robot result came from the model we did not touch

Team RoboPerst · Nebius × Positronic Physical AI Competition 2026 · Final entry `7f09ee7c3b0367ab`

**In one minute**

- Our image holds two public models and a router. MolmoBot-DROID takes the pick, put and open tasks in the MolmoSpaces
  simulator. FLUX 3 Action takes everything else, and everything on the real robot. We fine-tuned neither.
- It came 22nd on the public simulation board, with a Total of 0.485. In the finale it had the highest real-robot
  success rate of the 14 finalists: **132 of 180 episodes, 73 %**.
- The next four teams had 69 %. That gap is within the noise, so the organisers counted the five teams as tied. The
  final simulation score broke the tie, and we placed 4th.
- We think one decision mattered most, and it was cheap: **the real robot gets the general model, unmodified, at normal
  speed.** All our tuning was for one simulator, and it stayed out of the robot's way.
- Most of what we tried after that did not help. Section 5 lists it with numbers.

![Simulation score and real-robot success of the 14 finalists](docs/sim_vs_robot.svg)

## 1. The problem

One Docker image must serve two simulators, MolmoSpaces and RoboLab, and then a real Franka arm. It gets three camera
images, the arm state and an instruction, and returns arm motions. Four rules shaped our design:

- **Thinking time counts.** The episode clock runs while the model computes.
- **One answer later than 15 seconds ends the whole submission.**
- **24 GB of GPU memory**, shared by up to 12 episodes at once.
- **The finale uses new tasks**, and the same image. There is no separate robot version.

## 2. How it works

```text
 3 camera images + arm state + instruction
                    │
                    ▼
      Where does this request come from?            (decided once per episode)
        │                        │
   MolmoSpaces             RoboLab, or
        │                  the real robot  ──────────────────┐
        ▼                                                    │
  What does the task ask for?                                │
        │                        │                           │
  pick, put in or on, open    close, move, take out,         │
        │                     next to, stack, drawer, lid    │
        ▼                        ▼                           ▼
  MolmoBot-DROID              FLUX 3 Action DROID, as published
  played 1.75× faster,        normal speed, both shoulder cameras
  but "open" at 1×
```

**Finding the environment** ([`suite.py`](src/roboperst/molmobot/suite.py)). In our November runs, each request carried a
descriptor that named the simulator. A descriptor that names neither means the real robot. Without a descriptor, the
image size decides: RoboLab and the robot both send 640 × 360 images, and MolmoSpaces sends 624 × 352. So either rule
takes the real robot to FLUX.

The second rule turned out to matter. In early December the descriptor became empty, as
[two](https://github.com/adithyab94/nullspace-phail) [teams](https://github.com/namgau/phail-open) report, and one of
them saw its router break. Our image was already final, and it needed no change.

**Choosing by task** ([`lab_rule.py`](src/roboperst/molmobot/lab_rule.py)). MolmoBot was trained in MolmoSpaces and is
far better there at picking and placing. It is weak at other requests. The rule is a short list of word patterns by
task family: "take … out", "move … to the left", "next to", "then", "lid". Anything the list does not claim stays with
MolmoBot.

**Two models on one GPU.** FLUX's one-step fp8 version and MolmoBot in bf16 take about 22.3 GB together. This works
because FLUX's text encoder stays on the CPU.

**Keeping every answer under 15 seconds.** With two models in one container, the risk is the queue, not the model:

- **New instructions are encoded ahead.** FLUX needs about 3.75 s on the CPU to encode an instruction that it has not
  seen. Four new ones at the same moment took us to 14.9 s. Now the encoding starts with the first request of an
  episode, before that request waits for the GPU, and 184 known instructions are encoded at start-up.
- **MolmoBot goes first in the queue** ([`gpulock.py`](src/roboperst/molmobot/gpulock.py)).
- **If the encoding is late, the arm holds still.** The server returns a short "stay here" answer before the limit.
  A pause costs a little time. A late answer would cost the submission.
- **A bad input never stops the server** ([`guard.py`](src/roboperst/molmobot/guard.py)). A missing camera or a grey image gives
  a fallback or a hold, not an error.

On the board's GPU a FLUX call took 0.32 s at the median, and the submitted run had no hold and no error in the logs we
could read.

## 3. What happened on the real robot

All five teams of the last rounds ran about 180 episodes over 27 tasks.

| Team | Robot | Final simulation Total | Place |
|---|---|---|---|
| JL_W | 127 / 183 (69 %) | 0.551 | 1 |
| LSD | 127 / 184 (69 %) | 0.527 | 2 |
| Mario Gemoll | 125 / 180 (69 %) | 0.505 | 3 |
| **RoboPerst** | **132 / 180 (73 %)** | 0.492 | 4 |
| t | 124 / 180 (69 %) | 0.489 | 5 |

If all five were equally good, the best of them would lead by five episodes or more about a third of the time. So we
claim a place in the leading group, not the first place in it.

**The largest differences from the other four, and the hardest task** (all tasks are in
[`results/robot_by_task.csv`](results/robot_by_task.csv)):

| Task | RoboPerst | Other four |
|---|---|---|
| Take the pen out of the cup, put it on the box | 13 / 14 | 38 / 55 (69 %) |
| Put one cup in another, then a third in that | 12 / 14 | 40 / 58 (69 %) |
| Put the spoon in the bowl | **5 / 13** | 37 / 50 (74 %) |
| Take the marker from the book, put it in the box | 1 / 11 | 5 / 47 (11 %) |

**Simulation did not predict the robot.** Over the 14 finalists, the rank correlation between the public board Total and
the robot success rate is −0.16. With 14 teams that is the same as no relation.

**Finalists who have published their models:**

| Team | Model on the robot | Robot |
|---|---|---|
| RoboPerst | FLUX, as published | 132 / 180 (73 %) |
| [Sim XR](https://github.com/filmxr/simxr-physical-ai-competition-2026) | FLUX fine-tuned in simulation, plus scripted controllers | 45 / 76 (59 %) |
| [IComeForFood](https://github.com/namgau/phail-open) | π0.5 with a fine-tuned adapter | 31 / 53 (58 %) |
| [Chans](https://github.com/goodboychan/phail-two-policies) | π0.5, a mix of two public checkpoints | 29 / 53 (55 %) |
| [jlamperez](https://github.com/jlamperez/phail-2026) | The same FLUX version, fine-tuned on 23,000 demonstrations | 0 / 12 |

jlamperez had seen the likely cause of the last row in their own robot runs: the gripper did not close fully. They think
that some of the training data recorded the measured gripper position, not the command.

**How far this evidence goes.** The pattern fits "leave the general model alone", but it is not proof. There are five
teams, they differ in more than the model, and the teams that left early ran fewer episodes. We have not found
what the top three ran. Also, we have not seen our own finale logs. That FLUX served every robot episode follows from our
code, not from a log.

## 4. What helped in simulation

Stage 1 was MolmoSpaces only, with 320 episodes per submission:

| Change | Score of 320 |
|---|---|
| MolmoAct2-DROID as published | 96 |
| MolmoBot-DROID, trained in this simulator | 139 |
| Router: open and close go to the other model | 144 |
| Play 16 actions per call, not 8; "next to" goes to the other model | 162 |
| Compile the action head (907 → 511 ms per call) | 176 |
| Fewer sampling steps, and play MolmoBot's motion 1.75× faster | 198, and 193 on average over eight runs |
| Nudge the arm when it stalls | 205 |
| Find the left shoulder camera, because the board swaps the two at random | 207 |

The large steps are the right model and less waiting. The last rows are inside the noise: **eight runs of one image scored
from 189 to 198.** [All submissions](docs/submissions.md) are listed with their scores.

In stage 2, RoboLab and lab-like scenes joined. On RoboLab, our image without FLUX scored 0.24 on the standard tasks and 0.22
on the lab tasks. With FLUX it scored 0.63 and 0.40. Sending the lab task families of MolmoSpaces to FLUX as well raised that
part from 12 to 18 of 55.

## 5. What did not help

The main ones. [All experiments](docs/experiments.md) are on a page of their own.

| Idea | Result | What we take from it |
|---|---|---|
| Fine-tune MolmoBot's action head (LoRA) | 180 of 320, against 203 and 189 without it | Our local test had already said no: 24 of 50 against 28 |
| Fine-tune MolmoBot for opening | 5 of 60 at best, against 6 of 60 without it | It copied the slow pace of the planner's demonstrations: first grasp after 12 s, not 4 s |
| Fine-tune MolmoBot for closing | 23 of 60, against 42 of 60 for FLUX as published | Try the other public model before you train one |
| Use FLUX for every MolmoSpaces task | 69 of 320, against 203 with the router | No single model was good at both |
| Send JPEG images, not raw ones | 30 of 50, against 37 (2 episodes won, 9 lost) | Suggestive only, so we kept raw images. The organisers advised JPEG for the robot. Our successful episodes there took as long as other teams' (20 s at the median) |
| FLUX with 4 sampling steps, next to MolmoBot | Under full load, 853 holds in 59 episodes | The better version of a model is no use if it blocks the queue |

## 6. What you can reuse

1. **Decide on purpose what the real robot gets, and test it.** Our stage-1 images would have given it MolmoBot at 1.75×
   speed. Our first two-simulator version gave it FLUX, but only because its images happen to have RoboLab's size. The
   organisers' early robot checks favoured FLUX, so on 10 November we made it a rule of its own, with tests. The
   scoreboard could not have shown us a mistake here.
2. **Never rely on one field.** We had a second way to tell the environments apart before we needed it.
3. **Keep tuning local.** Our speed-up, camera finder and stall fix apply only to MolmoBot in MolmoSpaces.
4. **Measure the noise before you believe a gain.** Between two runs on the same settings, 24 % of our stage-2 tasks
   changed result. One run has a standard deviation of about ±0.024 in Total. Most of our ideas were worth less.
5. **Check what your demonstrations teach besides the task.** Ours taught slowness.
6. **In a shared container, look for work done inside the lock.** Moving the text encoding out of it removed our worst
   delays. [`gpulock.py`](src/roboperst/molmobot/gpulock.py) and
   [`flux_client.py`](src/roboperst/molmobot/flux_client.py) have few ties to the rest.

We also stopped early. Our final entry is from 28 November, two weeks before the close. We had no change that we could
show to be better than noise, so we sent nothing more.

## 7. Reproduce it

The [README](README.md) has the steps: accept the FLUX licence, then run `HF_TOKEN=... ./run.sh`. Every source is
pinned, and the build checks our code and all weights against the submitted image. We rebuilt it on 20 December, started
it on an NVIDIA L4, and compared both models with outputs that we had recorded in November. The README has the results,
and says what we have not tested.

## Data and training

No policy was trained for this image. The only part that we trained is the small network that finds the left shoulder camera
([`camside.py`](src/roboperst/camside.py), about 90,000 parameters). It learned from frames of our own local simulator
runs, and it is used only for MolmoBot.

The finale numbers are from [competition.phail.ai](https://competition.phail.ai), read on 18 December 2026. The
organisers' blog counts a few episodes differently (130 of 177 for us); the order on the robot is close to the same,
and we lead in both. Other teams' models are from their own write-ups.

The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).
