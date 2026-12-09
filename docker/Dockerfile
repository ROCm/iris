# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# The iris-dev image (docker-compose.yml, docker/build.sh, and CI on hosts without
# Apptainer via .github/scripts/container_build.sh). Build from the repo root:
#
#   docker build -t iris-dev -f docker/Dockerfile .
#
# Like docker/Dockerfile.cluster, it is apptainer/iris.def rather than a copy of it:
# it runs iris.def's %post verbatim, so ROCm, Triton and rocSHMEM always match the
# CI image. BASE must be iris.def's `From:` line (a Dockerfile cannot read it from
# there); the build fails if they differ. On top of iris.def it adds the RDMA
# userspace RCCL GIN needs (see docs/conceptual/rccl-gin.md, Requirements).

ARG BASE=rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
FROM ${BASE}
ARG BASE

SHELL ["/bin/bash", "-c"]

# iris.def's %files
COPY .github/scripts/install_rocshmem.sh /opt/install_rocshmem.sh
COPY apptainer/iris.def /tmp/iris.def

# %post is run with /bin/sh, as Apptainer does; it starts a `bash -c` itself.
RUN def_base="$(sed -n 's/^From: *//p' /tmp/iris.def)" && \
    if [ "$def_base" != "$BASE" ]; then \
        echo "BASE=$BASE but apptainer/iris.def is From: $def_base; update BASE in docker/Dockerfile" >&2; exit 1; \
    fi && \
    sed -n '/^%post/,/^%environment/{/^%/d;p}' /tmp/iris.def > /tmp/post.sh && \
    sh -e /tmp/post.sh && \
    rm -f /tmp/post.sh /tmp/iris.def

# RDMA userspace: ROCm 10.1 images have no libibverbs, and without it RCCL reports GIN
# unavailable without saying why. The NIC vendor's provider (libionic for AMD Pollara
# NICs) comes from the host, bind-mounted at run time.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libibverbs1 ibverbs-providers && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /etc/libibverbs.d && \
    { [ -f /etc/libibverbs.d/ionic.driver ] || echo "driver ionic" > /etc/libibverbs.d/ionic.driver; }

# iris.def's %environment. Docker cannot source it, so it is restated here.
ENV TRITON_PATH=/opt/triton \
    ROCM_PATH=/opt/rocm \
    PYTHONPATH=/opt/triton \
    PATH=/opt/rocm/bin:$PATH \
    LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}} \
    OMPI_MCA_mtl="^ofi" \
    OMPI_MCA_pml="ob1" \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    HSA_NO_SCRATCH_RECLAIM=1

# Set up workspace
WORKDIR /workspace

# Create entrypoint script
RUN echo '#!/bin/bash' > /entrypoint.sh && \
    echo 'echo "Welcome to the ROCm-aware Docker image!"' >> /entrypoint.sh && \
    echo 'if [ $# -eq 0 ]; then' >> /entrypoint.sh && \
    echo '    exec /bin/bash' >> /entrypoint.sh && \
    echo 'else' >> /entrypoint.sh && \
    echo '    exec "$@"' >> /entrypoint.sh && \
    echo 'fi' >> /entrypoint.sh && \
    chmod +x /entrypoint.sh

# Set the entrypoint
ENTRYPOINT ["/bin/bash", "-c", "source /entrypoint.sh && exec bash"]
