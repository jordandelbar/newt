#!/usr/bin/env sh
set -eu

# ANCHOR: health
curl -i localhost:3000/v2/health/ready
# ANCHOR_END: health

# ANCHOR: metadata
curl -s localhost:3000/v2/models/mobilenet
# ANCHOR_END: metadata
