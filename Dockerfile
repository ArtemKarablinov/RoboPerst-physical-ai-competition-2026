# syntax=docker/dockerfile:1.7
#
# RoboPerst r6: the image of submission 7f09ee7c3b0367ab, rebuilt from public, pinned sources.
#
#   HF_TOKEN=hf_... ./build.sh        (or call `docker buildx build` yourself: see README.md)
#
# One GPU container, two public policies, no fine-tuning:
#   - MolmoBot-DROID (AllenAI), bf16, in positronic's Python 3.13 environment;
#   - FLUX 3 Action DROID (Black Forest Labs), variants/sd-fp8r (one sampling step, fp8), in its own Python 3.12
#     environment, started as a second process by our router.
# Every source is pinned by digest, commit or SHA-256, and the build stops when a checksum does not match.

# ---------------------------------------------------------------------------------------------------------------
# 1. positronic: the policy server, at the commit our submitted image was built from.
# ---------------------------------------------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:0.9.30-python3.13-bookworm@sha256:47965cdc9d53a515f68f78241161c901e70051ce428f12e791bd7fe19f6a631a AS positronic
ARG POSITRONIC_REV=e625d5148442fda9d229ab647932370252ba606f

# cv2, a dependency of positronic, loads libGL when it is imported.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/positronic:/positronic/client:/positronic/wire:/positronic/model_server:/positronic/vocabulary:/positronic/evals \
    UV_PROJECT_ENVIRONMENT=/positronic/.venv \
    VIRTUAL_ENV=/positronic/.venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=600

WORKDIR /positronic
RUN git init -q . \
 && git fetch -q --depth 1 https://github.com/Positronic-Robotics/positronic.git "$POSITRONIC_REV" \
 && git checkout -q FETCH_HEAD \
 && rm -rf .git \
 && uv sync --locked --python 3.13 --extra molmoact2 --no-dev \
 && uv cache clean

# ---------------------------------------------------------------------------------------------------------------
# 2. MolmoBot-DROID: AllenAI's code, its tokenizer, and the weights cast from fp32 to bf16.
# ---------------------------------------------------------------------------------------------------------------
FROM positronic AS molmobot
ARG MOLMOBOT_REV=33c0ca77bf6062a23d60ffd4a6859334c4a46d30
ARG MOLMOBOT_WEIGHTS_REV=cbe6ec358958d07ddfb20d3aa54e560e9e1b18c9
ARG QWEN_REV=cdbee75f17c01a7cc42f958dc650907174af0554
COPY checksums/ /checksums/
COPY tools/convert_molmobot_bf16.py /tools/

RUN mkdir -p /opt/molmobot/src && git init -q /tmp/molmobot && cd /tmp/molmobot \
 && git fetch -q --depth 1 https://github.com/allenai/MolmoBot.git "$MOLMOBOT_REV" \
 && git checkout -q FETCH_HEAD \
 && mv MolmoBot/olmo /opt/molmobot/src/olmo \
 && cd / && rm -rf /tmp/molmobot \
 && uv pip install --no-cache --no-deps --target /opt/molmobot/deps \
      omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 torchmetrics==1.9.0 lightning-utilities==0.15.3

RUN mkdir -p /opt/molmobot/tokenizer && cd /opt/molmobot/tokenizer \
 && for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json; do \
      curl -fsSL --retry 5 -o "$f" "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/$QWEN_REV/$f" || exit 1; \
    done \
 && sha256sum -c /checksums/tokenizer.sha256

# Downloads 20 GB, keeps 10 GB. All in one step, so the fp32 file enters no layer.
RUN mkdir -p /tmp/fp32 && cd /tmp/fp32 \
 && url="https://huggingface.co/allenai/MolmoBot-DROID/resolve/$MOLMOBOT_WEIGHTS_REV" \
 && curl -fsSL --retry 5 -o config.yaml "$url/config.yaml" \
 && echo "Downloading the MolmoBot weights, 20 GB" \
 && curl -fsSL --retry 10 --retry-all-errors -C - -o model.pt "$url/model.pt" \
 && sha256sum -c /checksums/molmobot-fp32.sha256 \
 && /positronic/.venv/bin/python /tools/convert_molmobot_bf16.py /tmp/fp32 /opt/molmobot/MolmoBot-DROID-bf16 \
 && rm -rf /tmp/fp32 \
 && cd /opt/molmobot/MolmoBot-DROID-bf16 && sha256sum -c /checksums/molmobot-bf16.sha256

# ---------------------------------------------------------------------------------------------------------------
# 3. FLUX 3 Action: BFL's code, encoders and environment come from positronic's public image; the one-step fp8
#    DiT comes from Hugging Face (gated: accept the licence once, then pass a read token as a build secret).
# ---------------------------------------------------------------------------------------------------------------
FROM positro/flux3-action@sha256:80bf19457cd9d8d292ac4c7cc42bd2982b0589329ce82f18226672bbc57ea143 AS flux
ARG FLUX_POLICY_REPO=black-forest-labs/flux-3-action-droid
ARG FLUX_POLICY_REVISION=3d0887bdc7acee1686b19afac267125d519ff4f1
COPY checksums/ /checksums/
COPY patches/ /patches/

RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" HF_HUB_OFFLINE=0 /opt/flux-action/.venv/bin/python -c "\
from huggingface_hub import snapshot_download as d; \
d('$FLUX_POLICY_REPO', revision='$FLUX_POLICY_REVISION', allow_patterns=['variants/sd-fp8r/*'])" \
 && cd "$HF_HOME/hub/models--black-forest-labs--flux-3-action-droid/snapshots/$FLUX_POLICY_REVISION/variants" \
 && sha256sum -c /checksums/flux-weights.sha256 \
 && rm -f "$(readlink -f gd/model.safetensors)" gd/model.safetensors

# Three small changes to the serving code, see patches/README.md.
RUN patch -p1 -d /opt/flux-action < /patches/flux-action.patch \
 && cp /patches/ctx_cache.py /opt/flux-action/src/flux_action/ctx_cache.py

# ---------------------------------------------------------------------------------------------------------------
# 4. The final image: both models in one container, and our router in front.
# ---------------------------------------------------------------------------------------------------------------
FROM positronic AS final

# The Python 3.12 that FLUX's environment was built with, beside positronic's 3.13.
COPY --from=flux /usr/local/bin/python3.12 /usr/local/bin/python3.12
COPY --from=flux /usr/local/lib/libpython3.12.so.1.0 /usr/local/lib/libpython3.12.so.1.0
COPY --from=flux /usr/local/lib/python3.12 /usr/local/lib/python3.12
COPY --from=flux /usr/local/include/python3.12 /usr/local/include/python3.12
COPY --from=flux /opt/flux-action /opt/flux-action
COPY --from=flux /opt/hf-home/hub /opt/hf-home/hub
COPY --from=flux /opt/flux3_action /opt/flux3_action
COPY --from=molmobot /opt/molmobot /opt/molmobot

COPY patches/positronic-flux-backend.patch /tmp/
COPY checksums/code.sha256 /opt/molmobot/code.sha256
COPY src/roboperst /opt/molmobot/src/roboperst
RUN patch -p1 -d /positronic < /tmp/positronic-flux-backend.patch && rm /tmp/positronic-flux-backend.patch \
 && sha256sum -c --quiet /opt/molmobot/code.sha256

# Offline from here on: the container needs no network.
ENV PYTHONPATH=/opt/molmobot/src:/positronic:/positronic/client:/positronic/wire:/positronic/model_server:/positronic/vocabulary:/positronic/evals \
    LANG=C.UTF-8 \
    HF_HOME=/opt/hf-home \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    UV_OFFLINE=1 \
    UV_NO_SYNC=1 \
    FLUX_POLICY_REPO=black-forest-labs/flux-3-action-droid \
    FLUX_POLICY_REVISION=3d0887bdc7acee1686b19afac267125d519ff4f1 \
    FLUX_POLICY_SUBFOLDER=variants/sd-fp8r \
    FLUX3_TE_CPU=1 \
    FLUX3_KEEP_TE_OFFLOAD=1 \
    FLUX3_STATIC_MODE=default \
    FLUX3_HOT_MODE=default \
    FLUX3_CTX_CACHE_BUDGET=160 \
    MOLMOBOT_PIPELINE=droid_flux_suite_guard \
    MOLMOBOT_SRC=/opt/molmobot/src \
    MOLMOBOT_DEPS=/opt/molmobot/deps \
    MOLMOBOT_CHECKPOINT=/opt/molmobot/MolmoBot-DROID-bf16 \
    MOLMOBOT_TOKENIZER=/opt/molmobot/tokenizer \
    MOLMOBOT_WARM_TASKS=/opt/molmobot/src/roboperst/molmobot/warm_tasks.json \
    MOLMOBOT_LOG_CALL_SEC=0 \
    TRITON_CACHE_DIR=/tmp/roboperst-cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/roboperst-cache/inductor

EXPOSE 8000

# The same command line as the submitted image. Extra `docker run` arguments go to the router.
ENTRYPOINT ["/bin/sh", "-c", "exec /positronic/.venv/bin/python -m roboperst.molmobot.router \"$MOLMOBOT_PIPELINE\" --model.execute_steps=16 --model.compile_head=inductor --model.num_flow_steps=5 --model.play_speed=1.75 --model.play_speed_open=1.0 --model.stall_kick=nohist --model.flux_te_mode=stream --model.flux_encode_port=9101 --model.flux_encode_batch=4 --model.flux_hold=True --model.flux_hold_wait=8.0 --model.flux_hold_deadline=11.5 --pipeline.camside=/opt/molmobot/src/roboperst/molmobot/camside-v1.pt --pipeline.camside_sha256=abe54d723c2e8809b6e6e8197720456f08a971081946f4206a52a370e9b4dd5c --pipeline.camside_margin=15.0 --model.prompt_cap=300 \"$@\"", "--"]

LABEL org.opencontainers.image.title="roboperst-r6" \
      org.opencontainers.image.source="https://github.com/ArtemKarablinov/RoboPerst-physical-ai-competition-2026" \
      org.opencontainers.image.description="MolmoBot-DROID and FLUX 3 Action DROID behind one router. Contains FLUX weights: non-commercial use, see /opt/flux3_action." \
      org.opencontainers.image.licenses="Apache-2.0 AND LicenseRef-FLUX-Kommunity-1.0"
