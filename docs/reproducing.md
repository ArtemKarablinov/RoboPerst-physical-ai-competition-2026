# Reproducing the image

The short way is in the [README](../README.md#run-it): one command builds the image and starts it. This page explains what
happens, how we know that the result is right, and what to do without Docker.

## What the build does

The [Dockerfile](../Dockerfile) has four stages. Every source is pinned by digest, commit or SHA-256.

| Stage | Takes | Does | Check |
|---|---|---|---|
| `positronic` | Positronic at `e625d514`, on the `uv` image with Python 3.13 | Installs the policy server from its lock file | The lock file |
| `molmobot` | MolmoBot's code and weights, and the Qwen3 tokenizer | Casts the weights from 20 GB of fp32 to 10 GB of bf16 | SHA-256 before and after |
| `flux` | Positronic's public FLUX image, and the one-step fp8 weights from Hugging Face | Swaps the weights and applies [our patches](../patches/README.md) | SHA-256 |
| `final` | The three stages above and [`src/roboperst`](../src/roboperst) | Puts them together | SHA-256 of every file of ours |

Your Hugging Face token is a build secret. It is used for one download and enters no layer.

**Why does the digest differ from the submitted image?** We assembled that one layer by layer with `crane`, over several weeks.
The Dockerfile makes the same files in one go, so the layers are different.

## What we measured

On 20 December 2026 we built the image with this Dockerfile and started it on one NVIDIA L4.

| Check | Result |
|---|---|
| Build time | 35 minutes |
| Checksums of code, patches, tokenizer and weights | All equal to the submitted image |
| Unit tests inside the image | 496 run, 3 skipped, no failure |
| Time until ready | 12 minutes at the first start, 6.5 minutes at the second |
| GPU memory | 21.8 GB when ready, 22.2 GB after a few requests |

**Same answers as in November?** We had recorded inputs, random seeds and outputs of both models on an L4 in November. We
asked the rebuilt image the same things:

| Model | Inputs | Average difference | For comparison |
|---|---|---|---|
| MolmoBot | 24 | 0.0006 rad | 0.032 rad between two random seeds |
| FLUX | 48 | 0.017 rad | 0.073 rad when every pixel moves by at most 1 of 255 levels |

MolmoBot's answers are equal for any practical purpose. FLUX's are not bit-equal. We decoded the test frames from video again,
and FLUX reacts strongly to tiny changes in its images, so we think that this explains the rest.

**Not tested:** the build with Docker itself, and `run.sh` from start to end. Our machine does not allow containers, so we ran
the Dockerfile's steps with the tool below.

## Without Docker

Some GPU machines, such as hosted notebooks, do not let you run Docker. This tool reads the same Dockerfile and runs its steps
through [PRoot](https://proot-me.github.io), without special rights. It needs amd64 Linux, Python 3.10 or later and about
60 GB of disk.

```bash
curl -fsSL -o proot https://github.com/proot-me/proot/releases/download/v5.4.1/proot && chmod +x proot
python3 tools/build_without_docker.py build --work ~/roboperst-image --proot ./proot --token-file ~/.hf_token
python3 tools/build_without_docker.py run --work ~/roboperst-image --proot ./proot
```

The last command starts the server on port 8000 and stays in the foreground. Check it from another terminal:

```bash
python3 tools/build_without_docker.py run --work ~/roboperst-image --proot ./proot \
  --bind "$PWD/tools:/tools" -- /positronic/.venv/bin/python /tools/ask_server.py
```

## Check a running server

[`tools/ask_server.py`](../tools/ask_server.py) sends one kind of request for each route. This is its output on our L4:

```text
ok   MolmoSpaces, pick                 MolmoBot  10 actions in 0.41 s
ok   MolmoSpaces, close                FLUX      32 actions in 0.49 s
ok   RoboLab                           FLUX      32 actions in 0.48 s
ok   real robot, no environment name   FLUX      32 actions in 0.48 s
ok   real robot, unknown name          FLUX      32 actions in 0.48 s
All requests were answered by the right model.
```

## Change something

- **The routing rules** are in [`lab_rule.py`](../src/roboperst/molmobot/lab_rule.py) and
  [`suite.py`](../src/roboperst/molmobot/suite.py). Only the last step of the build runs again, so it takes seconds. The build
  checks our files against [`checksums/code.sha256`](../checksums/code.sha256): update that file, or remove the check.
- **The server's options** are in the `ENTRYPOINT` of the Dockerfile. Arguments after the image name are added to them, and the
  last value wins: `docker run … roboperst-r6 --model.play_speed=1.0`.
