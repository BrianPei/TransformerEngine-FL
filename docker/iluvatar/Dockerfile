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
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1@sha256:fb0280be3f2b1c7feba3b1b933dce9e6ae85690c0b7edb615d7577c1c632777c
ARG IXTE_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/ixte/5.0.0+corex.5.0.1/ixte-5.0.0+corex.5.0.1-cp312-cp312-linux_x86_64.whl#sha256=19467a7981d964ca6b51a102aee6a5d5f1ca5f2beb12c24dc46afdfb0241fa14
ARG TE_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/transformer-engine/2.17.0+fl.0.3.0/transformer_engine-2.17.0+fl.0.3.0-py3-none-any.whl#sha256=52dfe39c6d3109dbb0ebf1c8b35cc19efe4a8f74a0b1593806c790dc4ba9d42c

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV IX_HOME=/usr/local/corex CUDA_HOME=/usr/local/corex GEMS_VENDOR=iluvatar \
    TE_FL_SKIP_CUDA=1 NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1 \
    NVTE_FRAMEWORK=pytorch NVTE_WITH_NCCL_EP=0 TE_FL_PREFER=flagos \
    PYTHON_BIN=/flagos/bin/python PYTHONDONTWRITEBYTECODE=1 PIP_PROGRESS_BAR=off

# Protect the runtime's vendor stack when installing wheel/project dependencies.
RUN mkdir -p /opt/te-image/wheels && python -c 'from pathlib import Path; from importlib import metadata as m; \
    names = ("torch", "torchvision", "torchaudio", "flagtree", "flag_gems", "flagcx", "numpy"); \
    Path("/opt/te-image/runtime-constraints.txt").write_text("".join(f"{name}=={m.version(name)}\n" for name in names))'
ENV PIP_CONSTRAINT=/opt/te-image/runtime-constraints.txt

ARG IXTE_WHEEL_URL
ARG TE_WHEEL_URL
# Retain the original, hash-verified wheels without patching or repacking them.
RUN python -m pip download --no-deps --dest /opt/te-image/wheels "${IXTE_WHEEL_URL}" "${TE_WHEEL_URL}" \
    && python -m pip install --no-deps --target /opt/ixte-native /opt/te-image/wheels/ixte-*.whl

# IXTE also owns transformer_engine. Keep it isolated, and expose only its
# unchanged native libraries under TE-FL's vendor namespace using symlinks.
RUN python -c 'from pathlib import Path; import site; \
    native = Path("/opt/ixte-native/transformer_engine"); \
    target = Path(site.getsitepackages()[0]) / "transformer_engine_iluvatar"; \
    (target / "pytorch").mkdir(parents=True); \
    (target / "__init__.py").write_text("\"\"\"IXTE native namespace adapter.\"\"\"\n"); \
    (target / "pytorch/__init__.py").write_text("\"\"\"IXTE native extension namespace.\"\"\"\n"); \
    extension = next((native / "pytorch").glob("ixte_torch*.so")); \
    (target / "pytorch" / extension.name).symlink_to(extension); \
    (target / "libs").symlink_to(native / "libs", target_is_directory=True); \
    (target.parent / "ixte_native_metadata.pth").write_text("/opt/ixte-native\n")'
RUN python -m pip install --no-cache-dir /opt/te-image/wheels/transformer_engine-*.whl \
    && python -m pip check

# Execute the uv-managed helper by its original path so prefix detection works.
RUN python -c 'from pathlib import Path; import sys; \
    source = Path(sys.base_prefix) / "bin/python3-config"; assert source.is_file(), source; \
    target = Path(sys.prefix) / "bin/python3-config"; \
    target.write_text("#!/bin/sh\nexec " + str(source) + " \"$@\"\n"); target.chmod(0o755)' \
    && python3-config --includes && python3-config --extension-suffix

# The platform launcher retains its existing per-op/attention compatibility
# policy. Do not bake strict mode or additional backend overrides into the image.
WORKDIR /workspace
CMD ["bash"]
LABEL maintainer="FlagOS Contributors"

# ---------- dev stage ----------
FROM base AS dev
# Project runtime/test dependencies come from the checkout's .[test] metadata.
# The remaining packages support shared QA, coverage and MCore compilation.
RUN python -m pip install --no-cache-dir \
    pytest==8.2.1 expecttest coverage pytest-cov build tensorboard \
    scipy pybind11 regex six psutil \
    && python -m pip check
LABEL description="FlagOS TransformerEngine-FL Iluvatar development and CI environment"

# ---------- test stage ----------
FROM base AS test
# Minimal original-wheel validation environment, without development/CI tools.
LABEL description="FlagOS Iluvatar minimal validation environment with original TE-FL and IXTE wheels"
