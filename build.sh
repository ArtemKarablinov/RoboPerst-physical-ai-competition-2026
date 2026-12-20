#!/usr/bin/env bash
# Build the RoboPerst r6 image. Needs Docker on amd64 Linux and a Hugging Face read token; no GPU.
#
#   HF_TOKEN=hf_... ./build.sh [image name]        # default name: roboperst-r6
#
# The token is used only to download the gated FLUX weights. It is a build secret and enters no layer.
set -euo pipefail
cd "$(dirname "$0")"
image="${1:-roboperst-r6}"
gate=https://huggingface.co/black-forest-labs/flux-3-action-droid

die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null || die "Docker is not installed."
docker buildx version >/dev/null 2>&1 || die "Docker buildx is missing (Docker 23 or later has it)."
[ "$(docker version -f '{{.Server.Arch}}')" = amd64 ] || die "Build on an amd64 Linux machine: this Docker is not amd64."

# The token: the environment first, then the file `hf auth login` writes.
if [ -z "${HF_TOKEN:-}" ]; then
  file="${HF_HOME:-$HOME/.cache/huggingface}/token"
  [ -s "$file" ] && HF_TOKEN="$(cat "$file")"
fi
[ -n "${HF_TOKEN:-}" ] || die "No Hugging Face token. Create a read token at https://huggingface.co/settings/tokens
       and run:  HF_TOKEN=hf_... ./build.sh"
export HF_TOKEN

# Find out now, not after 30 minutes, that the licence was not accepted. The token goes to curl on stdin.
code=$(curl -s -o /dev/null -w '%{http_code}' -L -K - \
  "$gate/resolve/3d0887bdc7acee1686b19afac267125d519ff4f1/variants/sd-fp8r/config.json" \
  <<<"header = \"Authorization: Bearer $HF_TOKEN\"") || true
case "$code" in
  200) ;;
  401|403) die "This token cannot read the FLUX weights (HTTP $code).
       Open $gate , accept the licence, and try again." ;;
  *) die "Hugging Face did not answer as expected (HTTP ${code:-none}). Check the network and try again." ;;
esac

echo "Building $image. The downloads are about 60 GB, and the build needs about 160 GB of free disk."
docker buildx build --load --platform linux/amd64 --secret id=hf_token,env=HF_TOKEN -t "$image" .
echo
echo "Built $image. Start it with:  ./run.sh"
