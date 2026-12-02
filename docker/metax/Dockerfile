# syntax=docker/dockerfile:1
# Build from the repository root:
# docker build -f docker/metax/Dockerfile -t harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-metax-ci-20261202 .
ARG METAX_RUNTIME_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.8.1.3:2.3.0@sha256:77f066000a100aac41c62a4b3cb3eae2a99185725039b84bdfc4d6b421550cd9
FROM ${METAX_RUNTIME_IMAGE}
ARG METAX_RUNTIME_IMAGE
ARG VCS_REF=unknown
ARG BUILD_DATE=unknown
ARG PYPI_INDEX=https://mirrors.cloud.tencent.com/pypi/simple
ARG METAX_TE_WHEEL=https://resource.flagos.net/repository/flagos-pypi-metax/packages/transformer-engine/2.13.0+b8a251b9.maca3.8.0.0.torch2.10/transformer_engine-2.13.0+b8a251b9.maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl#sha256=8ce9e6eac898c85dd2dbb4f2726c7b64adcbe65f4f3e4f1dcb5cdb06f24cd080
LABEL org.opencontainers.image.title="TransformerEngine-FL MetaX CI" \
      org.opencontainers.image.source="https://github.com/flagos-ai/TransformerEngine-FL" \
      org.opencontainers.image.base.name="${METAX_RUNTIME_IMAGE}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="2.17.0-metax-ci-20261202" \
      io.flagos.accelerator.backend="metax"

# Preserve the Runtime's MACA Torch, Apex, FlashAttention and both compilers.
# CI uses the vendor Triton; BASH_ENV otherwise selects FlagTree in new shells.
ENV VIRTUAL_ENV=/opt/te-check \
    PATH=/opt/te-check/bin:/flagos/bin:/opt/maca/bin:${PATH} \
    PYTHONPATH=/opt/triton \
    PLATFORM=metax GEMS_VENDOR=metax TE_FL_SKIP_CUDA=1 TE_FL_PREFER=flagos \
    NVTE_WITH_MACA=1 NVTE_WITH_NCCL_EP=0 NVTE_FRAMEWORK=pytorch \
    MACA_HOME=/opt/maca CUDA_HOME=/opt/maca TE_METAX_TE_HOME=/opt/metax-te \
    TORCH_DISTRIBUTED_BACKEND=mccl \
    PIP_CONSTRAINT=/opt/te-image/constraints.txt

RUN /flagos/bin/python -m venv --system-site-packages /opt/te-check \
    && printf '%s\n' /flagos/lib/python3.12/site-packages > /opt/te-check/lib/python3.12/site-packages/runtime-base.pth \
    && ln -sf "$(python -c 'import sys; print(sys.base_prefix)')/bin/python3-config" /opt/te-check/bin/python3-config \
    && printf '#!/bin/sh\nexec /opt/maca/tools/cu-bridge/bin/cucc "$@"\n' > /opt/maca/bin/nvcc \
    && printf '#!/bin/sh\nexec /opt/maca/tools/cu-bridge/bin/gnu "$@"\n' > /opt/maca/bin/gnu \
    && chmod +x /opt/maca/bin/nvcc /opt/maca/bin/gnu \
    && python3-config --extension-suffix

COPY docker/metax/constraints.txt docker/metax/requirements-ci.txt /opt/te-image/
RUN python -m pip install --no-cache-dir --index-url "${PYPI_INDEX}" -r /opt/te-image/requirements-ci.txt \
    && python -m pip install --no-cache-dir --no-deps --target "${TE_METAX_TE_HOME}" "${METAX_TE_WHEEL}"

# Install this checkout, retaining the separate vendor extension namespace.
COPY . /opt/te-build
RUN TE_FL_SKIP_CUDA=1 NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1 \
        python -m pip install --no-cache-dir --no-deps --no-build-isolation /opt/te-build \
    && rm -rf /opt/te-build

# TE-FL attention imports the legacy transformer_engine_metax namespace,
# while MetaX TE >= 2.13 ships transformer_engine/. Provide the actual vendor
# Python modules under the legacy namespace without overwriting TE-FL.
# Both the native vendor extension and the runtime use the torch 2.10 ABI.
RUN python - <<'PY'
from pathlib import Path
import re
import shutil
import sysconfig
home=Path('/opt/metax-te')
site=Path(sysconfig.get_paths()['purelib'])
dest=site/'transformer_engine_metax'
if dest.exists():
    shutil.rmtree(dest)
shutil.copytree(home/'transformer_engine',dest,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.so','__pycache__','csrc','include'))
for p in dest.rglob('*.py'):
 s=p.read_text()
 s=re.sub(r'\btransformer_engine\b','transformer_engine_metax',s)
 s=s.replace('transformer_engine_torch','transformer_engine_torch_metax')
 p.write_text(s)
# Keep the vendor root lazy so backend discovery does not import PyTorch
# attention while TE-FL itself is still initializing.
(dest/'__init__.py').write_text('__version__ = "2.13.0"\n')
p=dest/'pytorch/__init__.py'
p.write_text(p.read_text().replace('load_framework_extension("torch")', ''))
p=dest/'common/__init__.py'
s=p.read_text()
marker = 'if "NVTE_PROJECT_BUILDING" not in os.environ'
assert marker in s, 'Unexpected vendor core initialization layout'
s=s.split(marker)[0]
p.write_text(s)
# The wheel is isolated rather than registered as transformer_engine_metax
# in pip. Skip its normal distribution checks and automatic framework load;
# the extension bridge below owns loading, without replacing TE-FL dispatch.
with (dest/'common/__init__.py').open('a') as f:
 f.write('\n@functools.lru_cache(maxsize=None)\ndef get_te_path():\n    return Path("/opt/metax-te")\n')
(site/'transformer_engine_torch_metax.py').write_text('''import ctypes
import importlib.util
import os
from pathlib import Path
import sys
import torch
pkg = Path("/opt/metax-te/transformer_engine")
ctypes.CDLL(str(pkg / "libtransformer_engine.so"), mode=ctypes.RTLD_GLOBAL)
owner = sys.modules.pop("transformer_engine_torch", None)
flags = sys.getdlopenflags()
try:
    sys.setdlopenflags(os.RTLD_LAZY | os.RTLD_GLOBAL)
    spec = importlib.util.spec_from_file_location("transformer_engine_torch", str(next(pkg.glob("transformer_engine_torch*.so"))))
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
finally:
    sys.setdlopenflags(flags)
    if owner is not None:
        sys.modules["transformer_engine_torch"] = owner
    else:
        sys.modules.pop("transformer_engine_torch", None)
sys.modules[__name__] = native
''')
# The original shared library lives in the original package directory.
(dest/'libtransformer_engine.so').symlink_to(home/'transformer_engine/libtransformer_engine.so')
# v2.17 adds padding controls absent from this vendor forward signature.
# Only default (unpadded) semantics can be forwarded to the older API.
with (dest/'pytorch/attention/dot_product_attention/backends.py').open('a') as f:
 f.write('''
class _LegacyFlashAttention(FlashAttention):
    def forward(self, *args, pad_between_seqs=False, cu_seqlens_q_padded=None,
                cu_seqlens_kv_padded=None, **kwargs):
        if pad_between_seqs or cu_seqlens_q_padded is not None or cu_seqlens_kv_padded is not None:
            raise NotImplementedError("MetaX TE 2.13 does not support padded sequence controls")
        return super().forward(*args, **kwargs)

FlashAttention = _LegacyFlashAttention
''')

assert (dest/'pytorch/attention/dot_product_attention/backends.py').is_file()
print('Installed vendor attention namespace:', dest)
PY

RUN python -m pip check \
    && python -m pip freeze --all > /opt/te-image/requirements.lock \
    && python - <<'PY'
import importlib.metadata as m
from pathlib import Path
import triton
assert m.version("torch") == "2.10.0+metax3.8.1.0"
assert m.version("triton") == "3.6.0+metax3.8.1.0"
assert triton.__file__.startswith("/opt/triton/")
assert list(Path("/opt/metax-te/transformer_engine").glob("transformer_engine_torch*.so"))
print("MetaX CI dependencies verified")
PY

WORKDIR /workspace
ENTRYPOINT []
CMD ["bash"]
