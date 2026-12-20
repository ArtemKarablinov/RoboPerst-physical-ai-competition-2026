# From recommender systems to a real robot

*How two public models, a router and no fine-tuning got the highest success rate on the real robot*

Team RoboPerst · [Nebius × Positronic Physical AI Competition 2026](https://competition.phail.ai/) · Final entry `7f09ee7c3b0367ab`

In the competition finals, my robot had to put an orange cup inside a blue one, then a yellow cup inside the orange one. It
got that right 12 times out of 14.

Picking up a marker from a book and putting it in a box? Once in 11 tries.

A few weeks earlier, I’d been sitting at my Mac, trying to pick up a frying pan with a keyboard.

[![The robot puts yellow inside orange and lifts both cups into blue.](media/roboperst/cups.gif)](media/roboperst/cups.mp4)

*Watch the order. The robot put yellow inside orange first, then lifted both into blue. The attempt still counted as a success.*

[Watch the cups](media/roboperst/cups.mp4) · 2× preview · MP4 at normal speed

## In one minute

- My submission holds two public models and a router. MolmoBot handles picking, placing and opening in the MolmoSpaces
  simulator. FLUX.3 Action handles everything else, including the real robot. I fine-tuned neither.
- It came 22nd on the public simulation leaderboard. In the finals it had the highest success rate of the 14 finalists on the
  real robot: **132 of 180 attempts, 73%**.
- The next four teams had 69%. That gap is within normal variation, so the organizers counted the five of us as tied. Scores
  on new simulation tasks decided the order, and I finished **fourth out of 142 teams**.
- I think one cheap decision mattered most: **the real robot gets the general model, unmodified, at normal speed.** All my
  tuning was for one simulator, and it stayed out of the robot’s way.

![Simulation score and real-robot success of the 14 finalists](docs/sim_vs_robot.svg)

**Contents:** [Why I entered](#why-i-entered) · [The task](#the-task) ·
[The wrong problem](#i-spent-my-first-week-solving-the-wrong-problem) · [The model I’d overlooked](#the-model-id-overlooked) ·
[The clock](#the-clock-kept-running) · [Two simulators, one GPU](#two-simulators-one-gpu) · [How it works](#how-it-works) ·
[The real robot](#the-real-robot) · [What did not help](#what-did-not-help) · [What you can reuse](#what-you-can-reuse) ·
[What I took home](#what-i-took-home) · [Reproduce it](#reproduce-it)

## Why I entered

I’d been meaning to get into robotics for a while when I stumbled across this competition. Here was a chance to learn the
basics by solving a real problem. I signed up on my own under the name RoboPerst.

I’m an ML engineer, and I’ve spent years working on search and recommender systems. Part of what drew me to that work was
being able to open the app, type a query or scroll through my feed and see what had changed for users. Physical AI took that
one step further. I could watch a model move something on a table.

I got hooked. I started exploring different robot simulators and learning how people train vision-language-action (VLA)
models to turn camera images and instructions into movements. Before long, I was replaying the same few seconds of video,
trying to figure out why the gripper kept missing a spoon.

## The task

My job was to get a Franka robot arm to follow a short instruction like “Open the drawer” or “Put the spoon in the bowl”
before time ran out.

**Input.** My program received the instruction, images from two external cameras and a wrist camera, the angles of the arm’s
seven joints and how far the gripper was open. It had to locate the objects from the images.

**Output.** The program sent a short sequence of commands to move the arm and open or close the gripper. It then used fresh
images and joint readings to adjust the next move.

The [competition](https://competition.phail.ai/rules) had two stages in simulation and a final on a real robot.

**Stage 1.** We started in MolmoSpaces, a simulator from Allen AI where the robot worked in virtual homes. My score was the
percentage of 320 tasks it completed in time.

**Stage 2.** The organizers added NVIDIA’s RoboLab, a second simulator with its own scenes and tasks. Each submission ran in
both simulators, and each counted for half the score.

**The final.** The organizers used new tasks in both simulators to select the finalists. They then ran each finalist’s
submission unchanged on a real Franka arm.

Four rules shaped everything I built:

- **Thinking time counts.** The clock keeps running while the model plans.
- **One answer later than 15 seconds ends the whole submission.**
- **24 GB of GPU memory**, shared by up to 12 attempts at once.
- **One Docker image for everything.** There is no separate version for the real robot.

## I spent my first week solving the wrong problem

My first priority was building an offline test I could trust. That part felt familiar from working on classical ML. I
ran experiments locally. The standard limit was one submission a day. For the first two weeks the organizers raised it to
five, so I could check my results against the leaderboard often enough to improve the test itself.

I started with the public baseline, MolmoAct2. It solved 30.6% of the tasks. I tried changing how long it spent planning and
how often the arm paused for a new plan. My first submission scored 30%.

That looked like a difference of just two tasks. Then I compared the runs episode by episode. My robot solved 26 tasks the
baseline missed and failed 28 the baseline solved.

After each submission, I’d watch replays of failed attempts, especially on tasks other teams had solved. Did the arm reach
for the wrong object? Did the gripper close on air? Did time run out halfway through a move? I’d count how often each problem
came up to estimate how many more tasks I might solve if I fixed it. That’s how I chose what to test next.

Next I tried fine-tuning on 334 demonstrations from
[MolmoBot-Data](https://huggingface.co/datasets/allenai/molmobot-data). They showed a robot picking things up and moving them
around. The training loss went down. The gripper kept closing on thin air.

I didn’t have much data. My robot had managed just 3 of the 30 opening tasks, and my training sample had no examples of
opening a drawer.

I installed MolmoSpaces on my Mac and took over with the keyboard. In six recordings, I tried to lift a frying pan three
times, pick up a spatula, open a drawer and close it again. I tried adding those cases to my offline tests. The recordings
never made it into training.

[![My keyboard-controlled approach to the frying pan, from the side and the wrist.](media/roboperst/pan.jpg)](media/roboperst/pan.mp4)

*My first recording in MolmoSpaces. I was steering the gripper with the keyboard, trying to line it up with the edge of the pan.*

[Watch my first try](media/roboperst/pan.mp4) · MP4

I also tried training on 36 of the model’s own successful attempts. On 94 local tasks, successes went from 13 to 19. On the
leaderboard, that version scored **25.9%**.

After five submissions, I still hadn’t beaten the baseline.

### Could I trust my own tests?

For one set of pickups, I’d given the arm 20 seconds locally. The competition gave it 30. A group of pick-and-place tasks
worth about a sixth of the score was missing from my tests entirely.

I adjusted the task mix, instructions and time limits. On a subset of 49 tasks, the baseline now solved 10 locally and 10 on
the leaderboard. More importantly, the two runs agreed on the outcome of 45 of those 49 tasks.

With that sorted out, I had a more basic question. Why was I using MolmoAct2 in the first place?

## The model I’d overlooked

MolmoAct2 had learned from real robots. I’d spent a week trying to adapt it to MolmoSpaces.

The team behind MolmoSpaces had already released [MolmoBot](https://huggingface.co/allenai/MolmoBot-DROID), trained in that
very simulator. I’d been using some of its training data to teach another model.

My first run with MolmoBot scored **43.4%**.

That gave me a question for the rest of the competition. **How far could I get with off-the-shelf models, without
fine-tuning them?**

[![Two wrist views of the same apple in MolmoSpaces, with MolmoAct2 on the left and MolmoBot on the right.](media/roboperst/apple.gif)](media/roboperst/apple.mp4)

*Same apple, same starting position. My first submission missed it. A later one using MolmoBot picked it up in just under 12 seconds.*

[Compare the two runs](media/roboperst/apple.mp4) · 2× preview · MP4 at normal speed

### Why I kept both models

MolmoBot was much better at picking things up. But it solved just 11 of the 30 closing tasks. MolmoAct2 had solved 22.

I let the instruction decide which model took control. MolmoBot handled picking and moving objects. MolmoAct2 took over for
opening and closing. On the next run, the robot solved 20 closing tasks. Opening was still a struggle.

### Left camera or right?

When I saw the gripper close on empty air, I wondered how well the robot could see the object. I started digging into the
model’s input data. Did MolmoAct2 need both external cameras? I replaced the right feed with a copy of the left and kept the
wrist view. The robot still solved 3 out of 10 tasks, the same as with all three views.

![A brown potato seen by the left, right and wrist cameras at the same instant.](media/roboperst/cameras.jpg)

*“Pick up the brown potato.” All three cameras at the same instant, five seconds into the task.*

MolmoBot used just one external view. On the same 50 local tasks, it solved 28 with the left camera and 24 with the right.
The competition sometimes swapped the two feeds, so **I trained a small classifier to tell them apart**.

Across 21 leaderboard replays, the gap shrank to about 1.5 extra successes per 100 attempts for the left camera. That was
within the usual variation. I kept the left view for consistency.

## The clock kept running

One group of failures stood out. On a run with MolmoBot, the arm managed just 12 of 57 pickups with a 20-second limit. The
clock kept running while the model planned each move. If I could cut that wait, would the robot have time for another try
after a missed grasp?

I sped up the part of MolmoBot that planned the movements, from 907 to 511 milliseconds per call. On the next run, the robot
solved 25 of those same 57 tasks. I also tried playing back the movements faster and settled on 1.75× speed for picking and
moving objects.

Sometimes the arm just froze. MolmoBot normally saw both the current camera images and an earlier set. When the arm stopped
moving, I briefly showed it only the current images. In a local test, that got it moving again in five of six cases. It went
on to finish three of them.

![The gripper reaches for a bottle in a sink, then stays over it until the task times out.](media/roboperst/stall.jpg)

*The bottle was supposed to end up on the white bowl. Nearly 30 seconds passed between the last two frames.*

Here is the whole of stage 1 in one table:

| Change | Score of 320 |
|---|---|
| MolmoAct2 | 96 |
| MolmoBot, trained in this simulator | 139 |
| Router: MolmoAct2 opens and closes | 144 |
| MolmoBot plays 16 actions per plan, not 8 | 162 |
| Faster planning | 176 |
| Fewer sampling steps, and movements played 1.75× faster | 198 |
| Get the arm moving again when it freezes | 205 |
| Always use the left camera | 207 |

The big steps came from the right model and less waiting. The last rows are luck as much as progress. I sent the 198 version
eight times in all, and it scored anywhere **from 189 to 198**.

My best first-stage score was **207 out of 320, or 64.7%**. I got that exact score twice. Between those runs, 28 tasks went
from failure to success and 28 went the other way.

## Two simulators, one GPU

My biggest breakthrough in stage 1 had come from finding a model trained in MolmoSpaces. Now half my score depended on how
well the arm worked in RoboLab. Would the same model know what to do at a different table, with different objects and camera
angles?

In the organizers’ RoboLab tests, FLUX.3 Action scored more than twice as high as MolmoAct2. I replaced MolmoAct2 with FLUX
and kept MolmoBot for most of the familiar MolmoSpaces tasks. I also used FLUX for many of the new lab tasks and chose it for
the real robot.

The leaderboard agreed. On the two parts of RoboLab, my last image without FLUX scored 0.24 and 0.22. With FLUX it scored
**0.63 and 0.40**.

[![FLUX.3 Action carries a yellow block to a blue cup in RoboLab.](media/roboperst/block.jpg)](media/roboperst/block.mp4)

*“Put the yellow block in the blue cup.” The wrist camera shows the moment the block clears the rim.*

[Watch the block drop](media/roboperst/block.mp4) · MP4

MolmoBot and FLUX had to share 24 GB of GPU memory and handle up to 12 sessions at once. I used the one-step FP8 version of
FLUX that Black Forest Labs had already released. It stores most of the transformer’s weights in 8 bits instead of 16. That
brought the transformer down from about 14 GB to 7 GB.

I kept the FLUX text encoder on the CPU. The instruction stayed the same throughout a task, so I could process it once and
reuse the result for every move. With both models running, GPU memory usage held steady at about 22 GiB.

I also tried sending the three camera images as JPEGs. That cut the data per request from about 2 MB to 87 KB, but encoding
and decoding took about 8 milliseconds per request, and response times barely changed. In one local test MolmoBot also solved
30 of 50 tasks with JPEGs, against 37 without. I kept the original, uncompressed images.

I didn’t fine-tune either model in the final submission.

## How it works

```text
 3 camera images + arm state + instruction
                    │
                    ▼
      Where does this request come from?            (decided once per attempt)
        │                        │
   MolmoSpaces             RoboLab, or
        │                  the real robot  ──────────────────┐
        ▼                                                    │
  What does the instruction ask for?                         │
        │                        │                           │
  pick, put in or on, open    close, move, take out,         │
        │                     next to, stack, drawer, lid    │
        ▼                        ▼                           ▼
  MolmoBot                    FLUX.3 Action, as published
  played 1.75× faster,        normal speed, both external cameras
  but "open" at 1×
```

**Where does the request come from?** ([`suite.py`](src/roboperst/molmobot/suite.py)) In November, each request named its
simulator. Any other name meant the real robot. As a second check I used the image size: RoboLab and the robot both send
640 × 360 images, and MolmoSpaces sends 624 × 352. Either way, the real robot gets FLUX.

That second check turned out to matter. In early December the name became empty, as
[two](https://github.com/adithyab94/nullspace-phail) [teams](https://github.com/namgau/phail-open) report, and one of them saw
its router break. My final submission was already in, and it needed no change.

**What does the instruction ask for?** ([`lab_rule.py`](src/roboperst/molmobot/lab_rule.py)) A short list of word patterns
sends whole families of tasks to FLUX: “take … out”, “move … to the left”, “next to”, “then”, “lid”. Everything else stays with
MolmoBot. On the lab-like tasks in MolmoSpaces, this raised my score from 12 to 18 of 55.

**How do 12 attempts share one GPU without a late answer?** The danger was the queue, not the models. FLUX needs almost four
seconds on the CPU to read an instruction it hasn’t seen. At first the server did this while it held the GPU. In a local test,
four new instructions arrived together, and one answer took 14.9 seconds. On the leaderboard, a fifth could have ended the
submission. So:

- The server reads a new instruction as soon as an attempt starts, outside the GPU queue. It reads 184 known ones before it
  opens.
- MolmoBot goes first in the queue ([`gpulock.py`](src/roboperst/molmobot/gpulock.py)).
- If FLUX still can’t answer in time, the server tells the arm to stay where it is. A pause costs a little time. A late answer
  costs everything.
- A broken image or a missing camera gets a fallback or a pause, never an error
  ([`guard.py`](src/roboperst/molmobot/guard.py)).

In a four-hour local test with 29,202 requests, no answer took longer than 11.3 seconds.
[How a request is served](docs/how-a-request-is-served.md) has the details.

## The real robot

Of the 142 teams that entered, 14 made the final. RoboPerst was one of them.

I could finally [watch my code control a real Franka arm](https://app.positronic.ro/v/xmrGW0YxGsbmVIabDsIRRg/). The same
robot that could nest three cups so reliably got a spoon into a bowl just 5 times out of 13.

[![The gripper reaches for a blue brush in one run and takes the marker from the book in another.](media/roboperst/marker.gif)](media/roboperst/marker.mp4)

*The same instruction with two different setups. On the left, the gripper goes for the blue brush. On the right, it picks up the marker in my only successful run.*

[Compare the marker attempts](media/roboperst/marker.mp4) · 2× preview · MP4 at normal speed

RoboPerst succeeded in **132 of 180 attempts** on the [final leaderboard](https://competition.phail.ai/#leaderboard). At
73.3%, that was the highest success rate on the real robot. The
[organizers counted the top five as tied](https://positronic.ro/physical-ai-competition-winners) because the gaps were within
normal variation between runs. Scores on new simulation tasks decided the order. I finished **fourth out of 142 teams**.

| Team | Real robot | Final simulation score | Place |
|---|---|---|---|
| JL_W | 127 / 183 (69%) | 0.551 | 1 |
| LSD | 127 / 184 (69%) | 0.527 | 2 |
| Mario Gemoll | 125 / 180 (69%) | 0.505 | 3 |
| **RoboPerst** | **132 / 180 (73%)** | 0.492 | 4 |
| t | 124 / 180 (69%) | 0.489 | 5 |

Was I really the best on the robot? The data leans that way, but it can’t prove it. I was four points ahead of the other four
teams taken together, and the 95% confidence interval runs from −3 to +11 points. If all five of us were equally good, the top
one would still lead by this much about one time in seven. I can claim a place in the leading group, not the first place in it.

Here is where my robot stood out, for better and worse:

| Task | RoboPerst | The other four |
|---|---|---|
| Take the pen out of the cup, put it on the box | 13 / 14 | 38 / 55 (69%) |
| Put one cup in another, then a third in that | 12 / 14 | 40 / 58 (69%) |
| Put the spoon in the bowl | **5 / 13** | 37 / 50 (74%) |
| Take the marker from the book, put it in the box | 1 / 11 | 5 / 47 (11%) |

So the spoon was my problem. The marker was everyone’s. [The real robot](docs/real-robot.md) has the full list of tasks.

### Why did it do so well?

I hadn’t changed anything for two weeks when the finals began. Two things stand out.

**Simulation didn’t predict the robot.** The team that led the public leaderboard with 87% got 59% on the robot. I was 22nd
with 49% and got 73%. Over all 14 finalists the rank correlation is −0.16, which is the same as no relation.

**An untouched model did better than tuned ones.** These are the finalists whose models I know, because they published them:

| Team | Model on the robot | Real robot |
|---|---|---|
| RoboPerst | FLUX, as published | 132 / 180 (73%) |
| [Sim XR](https://github.com/filmxr/simxr-physical-ai-competition-2026) | FLUX fine-tuned in simulation, plus scripted controllers | 45 / 76 (59%) |
| [IComeForFood](https://github.com/namgau/phail-open) | π0.5 with a fine-tuned adapter | 31 / 53 (58%) |
| [Chans](https://github.com/goodboychan/phail-two-policies) | π0.5, a mix of two public checkpoints | 29 / 53 (55%) |
| [jlamperez](https://github.com/jlamperez/phail-2026) | The same FLUX version, fine-tuned on 23,000 demonstrations | 0 / 12 |

jlamperez had seen the likely cause of that last row in their own robot runs: the gripper didn’t close fully. They think some
of the training data recorded the measured gripper position, not the command.

That sounded familiar. My first fine-tuning broke the gripper too, only the other way around. MolmoAct2 sometimes closes the
gripper partway. My 334 demonstrations only ever opened it or closed it all the way. After training, the robot closed the
gripper in every one of 10 test tasks, about five seconds in, and in nine of them it ended up fully closed on nothing. It
solved none, against 3 before. The gripper data can’t be the whole story, though. I also trained a version that left the
gripper out, and it solved none either.

This is a pattern, not proof. It’s five teams, they differ in more than the model, and the teams that left early ran fewer
attempts. I haven’t found out what the top three ran. I also haven’t seen my own logs from the finals. That FLUX answered
every request there follows from my code and from a test with robot-like requests, not from a log.

## What did not help

I kept asking how far I could get without fine-tuning. I also broke my own rule twice: once for picking and placing, once for
opening and closing. Both times a model as published did better.

| Idea | Result | What I take from it |
|---|---|---|
| Fine-tune MolmoBot’s action head | 180 of 320, against 203 and 189 without it | My local test had already said no: 24 of 50, against 28 |
| Fine-tune MolmoBot for opening | 5 of 60 at best, against 6 without it | It copied the slow pace of the demonstrations: first grasp after 12 seconds, not 4 |
| Fine-tune MolmoBot for closing | 23 of 60, against 42 for FLUX as published | Try the other public model before you train one |
| Use FLUX for every MolmoSpaces task | 69 of 320, against 203 with the router | No single model was good at both |
| Plan the next move while the arm still runs the last one | 21 of 50, against 25 | The arm swung back and forth between two plans |
| A slower, four-step FLUX next to MolmoBot | Under full load, 853 pauses in 59 attempts | A better model is no use if it blocks the queue |

[Experiments](docs/experiments.md) lists everything I tried, and [submissions](docs/submissions.md) has all 33 scores.

## What you can reuse

1. **Decide which model drives the real robot, and test that choice.** The leaderboard only runs simulators, so it can’t tell
   you if the robot would get the wrong model. Mine almost did. In stage 1, my server would have used MolmoBot, sped up 1.75×,
   for nearly everything. Later the robot would have reached FLUX, but only by luck: its images are the same size as
   RoboLab’s. I replaced the luck with an explicit rule and a test.
2. **Never rely on one field.** I had a second way to tell the environments apart before I needed it.
3. **Keep tuning local.** My speed-up, camera classifier and fix for the frozen arm apply only to MolmoBot in MolmoSpaces.
4. **Measure the noise before you believe a gain.** Between two runs with the same settings, 24% of my stage 2 tasks changed
   their result. Most of my ideas were worth less than that noise.
5. **Make your local test agree with the leaderboard first.** Until it did, it sent me in the wrong direction.
6. **Check what your demonstrations teach besides the task.** Mine taught slowness. Look at the gripper first: compare how the
   data records it with how the model commands it. It went wrong for two of us, in opposite ways.
7. **In a shared server, look for slow work done while holding the GPU.** Moving it out removed my worst delays.

## What I took home

Other commitments needed my attention during stage 2, so I had very little time to work on my leaderboard score. My last
submission went in on November 28, two weeks before the close. Looking at what I had left to try, nothing was clearly better
than noise.

Looking back, I spent a surprising amount of time just figuring out how the simulators worked and what I could change without
fine-tuning a model. Even deciding how many moves the arm should make before looking again took a few experiments.

Robotics is moving incredibly fast. I was amazed at what an off-the-shelf model could already do. It could nest three cups on
a real table, yet that marker gave it trouble almost every time. I’m still wondering if I could have spotted the problem in
simulation.

I learned a lot, and there’s even more I want to explore. Most of all, I had fun. I came away inspired to keep working on
robots.

Thank you to everyone at Nebius and Positronic Robotics who made this competition possible. A few weeks after trying to pick
up a virtual frying pan with my keyboard, I got to watch my code move a real robot arm.

That was what I’d signed up for. Fourth place was a pretty nice bonus.

## Reproduce it

The [README](README.md) has the steps: accept the FLUX license, then run `HF_TOKEN=... ./run.sh`. Every source is pinned, and
the build checks my code and all model weights against the submitted image. I rebuilt it on December 20, started it on an
NVIDIA L4 and compared both models with outputs recorded in November.
[Reproducing the image](docs/reproducing.md) has the results and says what is not tested yet.

## Data, training and sources

- **Training.** Both models run as published. The only part I trained is the small classifier that finds the left camera
  ([`camside.py`](src/roboperst/camside.py), about 90,000 parameters). It learned from frames of my own local simulator runs, and
  only MolmoBot uses it.
- **Results.** The numbers from the finals are from [competition.phail.ai](https://competition.phail.ai), read on December 18,
  2026. The organizers’ blog counts a few attempts differently (130 of 177 for me). I lead on the robot in both.
- **Other teams.** Their models are from their own write-ups.
- **Videos.** The robot and leaderboard clips are from the public replays of my own submissions, recorded by Positronic
  Robotics.

The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).
