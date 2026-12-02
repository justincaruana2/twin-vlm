#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-parcels/main.toml}"
shift || true

torchrun --standalone --nproc_per_node="${WORLD_SIZE:-4}" -m twinvlm.counter.main cut \
  --config "$CONFIG" "$@"
