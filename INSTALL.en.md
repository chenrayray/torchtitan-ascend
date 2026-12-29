# Installation Guide

## Environment Requirements

- Hardware and OS: Ascend 950PR&DT series products and Linux aarch64.
- Software: Python 3.12, CANN 9.3.0, and the matching driver and firmware.
- Build tools: Git, curl, a compiler that supports C++20, Clang/LLD, and the zlib development library.

| Component | Version |
|---|---|
| Python | `3.12` |
| PyTorch | `2.16.0+cpu` |
| Torchvision | `0.29.2+cpu` |
| torch_npu | [2.16.0rc1](https://gitcode.com/Ascend/pytorch/releases/compatibility_release-pytorch2.16.0) |
| Triton-Ascend | `3.6.0.post3` |
| TorchTitan | `0.5.0`, commit `cfd0d6e12a137fd36175b5fa3a69d240705894da` |
| FLA NPU | `26.12.0.dev20261218+67960a1` |

For CI images with CANN `9.3.0-weekly.20261216.01`, see [Build Images](ci/OVERVIEW.md#build-images). For the supported scope of each model, see [Models and Recipes](README.en.md#models-and-recipes).

## Prepare the Environment

Run the following commands in sequence in the same working directory. The source code is stored in `torchtitan-ascend/` and `torchtitan/`.

```bash
git clone --branch main https://gitcode.com/Ascend/torchtitan-ascend.git
python3.12 -m venv torchtitan-ascend/.venv
source torchtitan-ascend/.venv/bin/activate
python -m pip install uv
source /usr/local/Ascend/ascend-toolkit/set_env.sh

export UV_OVERRIDE="$(pwd)/torchtitan-ascend/overrides.txt"
export UV_CONSTRAINT="$(pwd)/torchtitan-ascend/constraints.txt"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

## Install Dependencies

### PyTorch

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.16.0+cpu' 'torchvision==0.29.2+cpu'
```

### torch_npu

The installer downloads the official CPython 3.12 wheel for Linux aarch64 or
x86_64 and verifies its SHA-256 before installation. See [constraints.txt](constraints.txt)
for the pinned versions.

```bash
bash torchtitan-ascend/scripts/build-npu-wheels.sh --ensure-torch-npu
```

### Triton-Ascend

```bash
uv pip install --reinstall-package triton-ascend \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    'triton-ascend==3.6.0.post3'
export TRITON_ASCEND_BISHENGIR_PATH="$(python -c \
    'import triton; print(triton.__path__[0] + "/backends/ascend/bishengir")')"
test -x "$TRITON_ASCEND_BISHENGIR_PATH/bin/bishengir-compile"

uv pip install 'cmake>=3.20,<4.0' 'ninja>=1.11.1' wheel setuptools 'pybind11==3.1.0'
git clone --branch v3.6.0.post3 --single-branch \
    https://github.com/triton-lang/triton-ascend.git
git -C triton-ascend checkout --detach 89e4bfea95e050244baa9240811e497c7df1461b
git -C triton-ascend apply \
    ../torchtitan-ascend/fixes/triton-ascend/TA-3-cxx20-launcher.patch \
    ../torchtitan-ascend/fixes/triton-ascend/zero-stride-store.patch

cd triton-ascend
MAX_JOBS=16 TRITON_BUILD_WITH_CLANG_LLD=true TRITON_BUILD_PROTON=OFF \
    TRITON_WHEEL_NAME=triton-ascend TRITON_APPEND_CMAKE_ARGS='-DTRITON_BUILD_UT=OFF' \
    python setup.py bdist_wheel
uv pip install --no-deps --force-reinstall dist/triton_ascend-*.whl
cd ..
```

### TorchTitan

```bash
git clone https://github.com/pytorch/torchtitan.git
git -C torchtitan checkout cfd0d6e12a137fd36175b5fa3a69d240705894da
```

### FLA NPU

In the environment where you have installed PyTorch, torch_npu, and Triton-Ascend, install the wheel that matches your chip from the common parent directory of the two repositories. Ascend 950 uses `flash-linear-attention-npu-a5`. Ascend 910B uses `flash-linear-attention-npu-a2`. The versions of both packages are locked in [constraints.txt](constraints.txt).

```bash
uv pip install -c torchtitan-ascend/constraints.txt \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
    flash-linear-attention-npu-a5
python -m fla_npu_opp_manage --status
```

On Ascend 910B, replace the package name in the command with `flash-linear-attention-npu-a2`. The wheel includes the Python interface, the Stable ABI library, and the precompiled OPP. When Python starts, `fla_npu_opp_env.pth` registers the built-in `fla_npu_transformer` in `ASCEND_CUSTOM_OPP_PATH`.

## Install This Project

```bash
uv pip install -e torchtitan -e torchtitan-ascend
uv pip check
```

## Run Verification

In the working directory above, load the environment and start the single-device Qwen3 debug recipe:

```bash
source torchtitan-ascend/.venv/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export PET_LOCAL_ADDR=127.0.0.1
unset PYTORCH_NPU_ALLOC_CONF

cd torchtitan
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3 CONFIG=qwen3_debugmodel_npu \
    ./run_train.sh
```

This recipe uses the built-in tokenizer and the test data and runs 10 steps. For the dependencies, data, and startup method of other models, see [Models and Recipes](README.en.md#models-and-recipes).
