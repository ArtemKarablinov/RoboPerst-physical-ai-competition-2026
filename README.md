# RoboPerst: two public robot models behind one router

Our entry for the [Nebius × Positronic Physical AI Competition 2026](https://competition.phail.ai). One Docker image
takes three camera images and a sentence such as "put the marker in the cup", and drives a Franka arm. It holds two
public models, picks one for each task, and uses both exactly as published: **no fine-tuning**.

**Result:** 4th of 142 teams. 22nd on the public simulation board, and the highest success rate of the 14 finalists on
the real robot: **132 of 180 episodes, 73 %**. The lead over the next four teams is within the noise of the test.

**[Read the write-up](WRITEUP.md)**: how it works, what helped, and what did not.

![Simulation score and real-robot success of the 14 finalists](docs/sim_vs_robot.svg)

## Run it

You need:

- an amd64 Linux machine with Docker and about 160 GB of free disk;
- 32 GB of RAM and an NVIDIA GPU with 24 GB of memory, of the Ada, Hopper or Blackwell generation: L4, RTX 4090, H100
  or RTX PRO 6000, for example. Older ones, such as A10 and A100, cannot run FLUX's fp8 version. Also the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (only to run, not to build);
- a free Hugging Face account.

**1. Get access to the FLUX weights (once).** Open
[flux-3-action-droid](https://huggingface.co/black-forest-labs/flux-3-action-droid), accept the licence (non-commercial
use), and create a [read token](https://huggingface.co/settings/tokens).

**2. Build and start.**

```bash
git clone https://github.com/ArtemKarablinov/RoboPerst-physical-ai-competition-2026.git
cd RoboPerst-physical-ai-competition-2026
HF_TOKEN=hf_your_token ./run.sh
```

That is all. The first run builds the image (about 60 GB of downloads, 35 minutes on our machine), then starts the
server and waits for it. Loading and warming up takes about 12 minutes on an NVIDIA L4. When it prints `Ready`, the
policy answers on `http://localhost:8000`. Later runs need only `./run.sh`.

Stop it with `./run.sh stop`.

**3. Check the build (optional).** This compares our code, the patches and all model weights in your image with the
ones in the submitted image:

```bash
./verify.sh
```

**4. Try it in simulation (optional).** With [Positronic](https://github.com/Positronic-Robotics/positronic) installed
from GitHub, this runs 20 public practice episodes against your server:

```bash
positronic eval run --eval=molmo.franka_pick_mini_strict --policy=.remote \
  --policy.address.host=localhost --policy.address.port=8000 --output_dir=~/evals/roboperst
```

We have not tested this step with the newest Positronic release.

**To get a score on the competition's eval,** push your image to a *private* registry (it contains the FLUX weights)
and submit it with `positronic eval run`, as the
[competition guide](https://github.com/Positronic-Robotics/positronic/blob/main/docs/nebius-competition.md) describes.
Expect a Total near 0.485. One run moves by about ±0.024 (one standard deviation) with no change at all.

### If something goes wrong

| You see | Do this |
|---|---|
| `This token cannot read the FLUX weights` | Accept the licence on the model page with the same account as the token |
| `no space left on device` | Free up disk, or run `docker builder prune`, which deletes Docker's build cache |
| `could not select device driver` | Install the NVIDIA Container Toolkit, then restart Docker |
| The server stops or runs out of GPU memory | Nothing else may use the GPU: the two models take about 22.3 GB |
| Port 8000 is busy | `PORT=8001 ./run.sh` |

## What this builds

The image of submission **`7f09ee7c3b0367ab`** (`sha256:6d23e73c837440d3b81f009205ac73ca6646c488dee74fe2ca8cbada6efec442`),
which is our final entry.

| Part | Source, pinned in the [Dockerfile](Dockerfile) | Job |
|---|---|---|
| [MolmoBot-DROID](https://huggingface.co/allenai/MolmoBot-DROID) | weights `cbe6ec35`, code `33c0ca77`, cast to bf16 | Pick, put and open tasks in MolmoSpaces |
| [FLUX 3 Action DROID](https://huggingface.co/black-forest-labs/flux-3-action-droid) | `3d0887bd`, `variants/sd-fp8r`: one step, fp8 | Everything else, the real robot included |
| [Positronic](https://github.com/Positronic-Robotics/positronic) | `e625d514` | The policy server on port 8000 |
| Our router | [`src/roboperst`](src/roboperst) | Picks the model, shares the GPU, keeps every answer inside the time limit |

**How close is it to the submitted image?** The digest differs, because we assembled the submitted image layer by
layer, and this Dockerfile builds the same contents in one go. We compared the parts with the submitted image:

| Part | Compared with the submitted image |
|---|---|
| Router code, FLUX patches, tokenizer, both sets of weights | Same SHA-256. The build stops if one differs |
| Positronic source | All 1,013 files identical to commit `e625d514` |
| MolmoBot source | Identical to commit `33c0ca77` |
| FLUX environment, text encoder and video VAE | Copied from the same public image, `positro/flux3-action@sha256:80bf1945…` |
| Environment variables and start command | Identical |

**What we tested, on 20 December 2026.** We ran this Dockerfile from start to end on an amd64 Linux machine, and started
the result on one NVIDIA L4:

| Check | Result |
|---|---|
| Build | 35 minutes, every checksum matched |
| Unit tests inside the image | 496 run, 3 skipped, no failure |
| Start | Ready after 12 minutes, with 22 GB of GPU memory in use |
| Requests as MolmoSpaces, as RoboLab and as the real robot | 6 of 6 answered, each by the right model: MolmoBot in 0.4 s, FLUX in 0.5 s (3 s for a new instruction) |
| MolmoBot against our GPU outputs from November, same inputs and seeds | 0.0006 rad apart on average. Another random seed changes it by 0.03 |
| FLUX against our GPU outputs from November, same inputs and seeds | 0.017 rad apart. Changing the image by 1 of 255 levels changes it by 0.07 |

That machine does not allow containers, so each step ran through [PRoot](https://proot-me.github.io) and not through Docker
itself: `build.sh` and `run.sh` have not yet run as a whole. If something fails for you, please open an issue.

## Files

| Path | What it is |
|---|---|
| `run.sh`, `build.sh`, `verify.sh` | Start, build, check |
| `Dockerfile` | The whole recipe, in four steps |
| `src/roboperst/molmobot/router.py` | The server: routing, queueing, fallbacks |
| `src/roboperst/molmobot/suite.py` | Tells the two simulators and the real robot apart |
| `src/roboperst/molmobot/lab_rule.py` | Picks a model from the wording of the task |
| `src/roboperst/molmobot/flux_backend.py`, `flux_client.py` | FLUX as a second process: captions encoded ahead, time limits |
| `src/roboperst/molmobot/gpulock.py` | One GPU call at a time, MolmoBot first |
| `src/roboperst/molmobot/camside.py` | Finds the left shoulder camera for MolmoBot |
| `patches/` | [Four small changes](patches/README.md) to FLUX's serving code |
| `checksums/` | What the build and `verify.sh` compare with |
| `tests/` | 496 unit tests, no GPU needed |
| `results/` | The finale in numbers: all finalists, and our episodes by task |

The code is byte for byte what ran in the competition, so its comments keep our working notes: names such as `fork-1`
or `coordinator` are our internal work streams, and paths under `docs/` or `runs/` that they mention are not in this
repository.

**Run the tests** in the built image:

```bash
docker run --rm -v "$PWD:/repo" -w /repo -e PYTHONPATH=src:tests:/positronic:/positronic/client:/positronic/wire:/positronic/model_server:/positronic/vocabulary:/positronic/evals \
  --entrypoint /positronic/.venv/bin/python roboperst-r6 -m unittest discover -s tests
```

## Licence

Our code is under the [Apache License 2.0](LICENSE). The models and libraries keep their own licences: see
[NOTICE](NOTICE). The FLUX weights are for **non-commercial use** and are not in this repository. An image that you
build contains them, so keep it private.

## Thanks

To Nebius and Positronic Robotics for the competition, to the Allen Institute for AI for MolmoBot, and to Black Forest
Labs for FLUX 3 Action. The robot evaluations in this work ran on the Positronic Robotics platform
(https://positronic.ro).
