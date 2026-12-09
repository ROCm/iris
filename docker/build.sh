#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

SCRIPT_DIR=$(dirname "$(realpath "$0")")

IMAGE_NAME=${1:-"iris-dev"}

# Build from the repo root: the Dockerfile copies in apptainer/iris.def and
# .github/scripts/install_rocshmem.sh, which a docker/-only context cannot see.
pushd "$SCRIPT_DIR/.." > /dev/null

docker build -t "$IMAGE_NAME" -f docker/Dockerfile .

popd > /dev/null
