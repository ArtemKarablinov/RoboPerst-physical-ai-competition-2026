#!/usr/bin/env bash
# Check a built image against the submitted one: every file of our code and patches, and all model weights.
# Needs no GPU. Takes a few minutes, because it reads about 17 GB of weights.
#
#   ./verify.sh [image name]        # default name: roboperst-r6
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm --network none -v "$PWD/checksums:/checksums:ro" --entrypoint /bin/sh "${1:-roboperst-r6}" -euc '
  echo "code and patches:";  sha256sum -c --quiet /checksums/code.sha256 && echo "  same as the submitted image"
  echo "tokenizer:";         cd "$MOLMOBOT_TOKENIZER" && sha256sum -c --quiet /checksums/tokenizer.sha256 && echo "  same"
  echo "MolmoBot weights:";  cd "$MOLMOBOT_CHECKPOINT" && sha256sum -c --quiet /checksums/molmobot-bf16.sha256 && echo "  same"
  echo "FLUX weights:";      cd "$HF_HOME/hub/models--black-forest-labs--flux-3-action-droid/snapshots/$FLUX_POLICY_REVISION/variants" \
                             && sha256sum -c --quiet /checksums/flux-weights.sha256 && echo "  same"'
echo "All checks passed."
