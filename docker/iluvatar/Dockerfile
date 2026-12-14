# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build the development/CI image from the repository root with --target dev.
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1@sha256:752ae765466a71c66396f3826850678b53395d80d0348701cbe43b38f6d59de0
ARG IXTE_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/ixte/5.0.0+corex.5.0.1/ixte-5.0.0+corex.5.0.1-cp312-cp312-linux_x86_64.whl#sha256=19467a7981d964ca6b51a102aee6a5d5f1ca5f2beb12c24dc46afdfb0241fa14

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base
SHELL ["/bin/bash", "-c"]

ARG IXTE_WHEEL_URL
# Install the original vendor wheel normally and let it resolve its dependencies.
# TE-FL is installed from the checked-out source by setup_iluvatar.sh.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir "${IXTE_WHEEL_URL}"

WORKDIR /workspace

# ---------- dev stage ----------
FROM base AS dev
# Project runtime/test dependencies come from the checkout's .[test] metadata.
# Install CI infrastructure and the confirmed missing MCore checkpoint dependency:
# its filesystem_async worker requires psutil, which MCore does not declare.
# ONNX requires ml_dtypes; 0.5.4 supports the runtime's NumPy 1.x on Python 3.12.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir \
    pytest==8.2.1 \
    expecttest \
    coverage \
    pytest-cov \
    build \
    tensorboard \
    psutil \
    ml_dtypes==0.5.4

# ---------- test stage ----------
FROM base AS test
# Minimal native IXTE validation environment, without development/CI tools.
LABEL description="FlagOS Iluvatar minimal validation environment with native IXTE"
