#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-parcels/main.toml}"
WEIGHTS="${2:-checkpoints/twinvlm_main.pt}"

twinvlm grade --config "$CONFIG" --weights "$WEIGHTS"
