#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-parcels/main.toml}"
twinvlm dop --config "$CONFIG"
