# How a request is served

One process answers on port 8000. It holds MolmoBot, and starts FLUX as a second process, because the two models need
different Python environments. Both stay in GPU memory all the time.

```text
 evaluator ──► router (Python 3.13) ──► MolmoBot-DROID, same process
   port 8000        │
                    ├── port 9000 ──► FLUX 3 Action (Python 3.12): actions
                    └── port 9101 ──► the same FLUX process: encode an instruction ahead of time
```

Code: [`src/roboperst/molmobot`](../src/roboperst/molmobot).

## 1. Choose a model, once per episode

The first request of an episode fixes the model for the whole episode.

**Where does it come from?** ([`suite.py`](../src/roboperst/molmobot/suite.py)) The rules apply in this order:

| Evidence | Reads as |
|---|---|
| The environment name contains `robolab` or `molmo_spaces` | That simulator |
| Another name, with 624 × 352 images | MolmoSpaces. This protects us from an unexpected spelling |
| Another name, with other images | The real robot |
| No name, 640 × 360 or 1280 × 720 images | RoboLab. The real robot also lands here |
| No name, 624 × 352 images | MolmoSpaces |
| No name, another size | One shoulder camera: RoboLab. Two: MolmoSpaces |

**RoboLab and the real robot always get FLUX.** In MolmoSpaces the instruction decides
([`lab_rule.py`](../src/roboperst/molmobot/lab_rule.py)). The first matching line wins:

| The instruction | Model |
|---|---|
| Close or shut something | FLUX |
| Open something | MolmoBot |
| Take out, remove, "from the …" | FLUX |
| "on the table" as the target | FLUX |
| Starts with move, push, slide | FLUX |
| Flip, turn, rotate, upright | FLUX |
| Next to, left of, behind, between | FLUX |
| "then", stack | FLUX |
| A drawer or a lid is involved | FLUX |
| Anything else: pick up, put in or on | MolmoBot |

## 2. Ask the model

| | MolmoBot-DROID | FLUX 3 Action DROID |
|---|---|---|
| Weights | bf16 | `variants/sd-fp8r`: fp8, one sampling step |
| Images | One shoulder camera and the wrist, now and 8 steps ago | Both shoulder cameras and the wrist, now |
| Sampling steps | 5 | 1 |
| Actions per call | 16 at 15 Hz | 32 at 15 Hz |
| Playback | 1.75 times faster, "open" at normal speed | Normal speed |
| Time per call on an L4 | about 0.4 s | about 0.5 s |

**Three helpers work for MolmoBot only:**

- **The left camera.** The evaluator swaps the two shoulder cameras at random, and MolmoBot knows only the left one. A
  small network ([`camside.py`](../src/roboperst/camside.py)) finds it on the first image. When it is not sure, it changes
  nothing.
- **Faster playback.** The chunk is replayed along the same path in fewer ticks. No joint moves more than 0.145 rad in one
  tick.
- **The nudge.** Sometimes the arm stops and the model keeps answering "stay here". After three such calls, we ask again
  without the older image ([`stall.py`](../src/roboperst/molmobot/stall.py)). In 583 recorded episodes the detector found 40 of
  40 stalls and raised no false alarm in 297 successes.

## 3. Stay inside 15 seconds

One answer after 15 s ends the whole submission. Up to 12 episodes share the GPU, so the danger is waiting, not computing.

**What nearly went wrong.** FLUX needs about 3.75 s on the CPU to encode an instruction that it has not seen. Our first
two-model server did this while it held the GPU. Four new instructions arrived together, and one answer took 14.9 s.

**What we changed:**

| Change | Effect |
|---|---|
| Encode outside the GPU queue, starting with the first request of an episode | Other episodes no longer wait for it |
| Encode 184 known instructions at start-up | Most episodes do not wait at all |
| MolmoBot calls go first ([`gpulock.py`](../src/roboperst/molmobot/gpulock.py)) | A MolmoBot call waits for at most one running call |
| Give up after 11.5 s and answer "stay here" | A late answer turns into a short pause |
| Drop the least recently used instruction from the cache | Upstream clears the whole cache when it is full, and every running episode waits again |

**How it held up** on an L4, with more load than the competition gave us: 4 hours, 1,035 episodes and 29,202 calls. No
call took more than 11.3 s, and there were no errors. FLUX answered "stay here" 15 times.

## 4. When something is wrong

An error ends the submission, so the server answers whenever it can
([`guard.py`](../src/roboperst/molmobot/guard.py)):

| Problem | Answer |
|---|---|
| An image with an alpha channel or in greyscale | Converted, then as usual |
| One shoulder image is missing | The other one is used in its place |
| A broken image, or joint values that are missing or not numbers | "Stay here" |
| The model returns values that are not numbers | "Stay here" |
| The FLUX process dies | "Stay here" while it restarts, once |
| FLUX does not answer in time | "Stay here", and the next call tries again |

"Stay here" repeats the joint angles and the gripper state, so an arm that holds an object keeps holding it.
