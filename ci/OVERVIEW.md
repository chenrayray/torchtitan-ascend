# TorchTitan-Ascend CI Docker Overview

[English](OVERVIEW.md) | [简体中文](OVERVIEW.zh.md)

## Image Information

| Target | Image Name | Base Image |
| ------ | ------ | ------ |
| CPU | `torchtitan-ascend:0.5.0-cpu-bookworm-py3.12` | `python:3.12-slim-bookworm` |
| Ascend 910B (`a2`) | `torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-910b-ubuntu22.04-py3.12` | `ascendai/cann:9.3.0-beta.2-910b-ubuntu22.04-py3.12` |
| Ascend 950 (`a5`) | `torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-950-ubuntu22.04-py3.12` | `ascendai/cann:9.3.0-beta.2-950-ubuntu22.04-py3.12` |

The [CPU](Dockerfile.cpu) and [NPU](Dockerfile.npu) builds share the [base dependency installation](install-common.sh). A2 and A5 use different CANN base images and FLA packages. Docker reuses cached dependencies and compiled backends across source edits.

The image working directory is `/opt/torchtitan-ascend`. CI runs upstream tests in `/opt/torchtitan` and Ascend tests in the root of this repository.

[Runtime dependencies](../requirements.txt) and [development dependencies](../requirements-dev.txt) share [version constraints](../constraints.txt). See [build-npu-wheels.sh](../scripts/build-npu-wheels.sh) and [fixes/README.md](../fixes/README.md) for NPU source revisions and patches.

## Build Images

Run Docker Buildx with BuildKit from the repository root, using the entire repository as the build context. The CPU example targets x86_64 CI. Build A2 and A5 on aarch64 hosts. No NPU or preinstalled CANN is needed to build the images.

| Build Variable | Purpose | Default |
| ------ | ------ | ------ |
| `PLATFORM` | Target platform | Docker default for CPU, `linux/arm64` for NPU |
| `MAX_JOBS` | Source compilation parallelism; adjust to available memory | `32` |
| `CORPORATE_CA_FILE` | Path to a PEM CA certificate for the corporate HTTPS gateway | Auto-detect a host certificate |

```bash
# CPU
bash ci/build.sh cpu 3.12

# Ascend 910B
bash ci/build.sh a2 3.12 9.3.0-weekly.20261216.01

# Ascend 950
bash ci/build.sh a5 3.12 9.3.0-weekly.20261216.01
```

The [build script](build.sh) selects the Dockerfile. Omit the CANN version for CPU builds. For weekly NPU builds, the [installer](install-cann-weekly.sh) removes the beta.2 packages inside the image, downloads and verifies Toolkit, the chip-specific Ops package and NNAL, then checks the HCOMM build timestamp. The download filenames retain `~` and the output image tags use `-`. Pass `9.3.0-beta.2` as the third argument to keep the original CANN packages.

For direct Docker builds, use `-f ci/Dockerfile.cpu` for CPU and `-f ci/Dockerfile.npu --build-arg DEVICE=a2 --build-arg CANN_CHANNEL=weekly` for NPU. Use `DEVICE=a5` for A5. Leave `CANN_VERSION` at `9.3.0-beta.2` to select the base image. NPU CI images set `TORCHINDUCTOR_NPU_BACKEND=triton_experimental` and apply the [MLA build fix](../fixes/README.md). A5 images also [build SFAG and LIG](install-kimi-dsa.sh) for the 96-head gradient tests using the [Kimi K3.1 instructions](../docs/models/kimi_k3_1.md#安装-dsa-训练算子).

Use `--build-arg CPU_BASE_IMAGE=...`, `--build-arg A2_BASE_IMAGE=...` or `--build-arg A5_BASE_IMAGE=...` to select a mirror with the same version and architecture. CPU builds accept `--build-arg DEBIAN_MIRROR=https://mirrors.huaweicloud.com`. NPU builds accept the `PIP_INDEX_URL` and `UV_INDEX_URL` build arguments for public PyPI mirrors. The upstream test checkout must match the revision in `ci/install-common.sh`.

Rebuild the image when dependencies or compilation tools change. Append `--no-cache` for a complete rebuild.

## Run Tests

Run the following commands inside the container using the source at `/opt/torchtitan-ascend`. The pipeline should run `ci/run-testlist.sh` from its checkout for the current test run.

| Target | Test List |
| ------ | ------ |
| CPU | `ci/testlists/cpu.txt` |
| A2 single card | `ci/testlists/a2-1card.txt` |
| A2 two cards | `ci/testlists/a2-2card.txt` |
| A2 eight cards | `ci/testlists/a2-8card.txt` |

```bash
# CPU
bash /opt/torchtitan-ascend/ci/run-testlist.sh cpu

# A2 single card
bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-1card

# A2 two cards
bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-2card

# A2 eight cards
bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-8card
```

The script installs code from its repository, copies adapted tests, and delegates execution of the corresponding list and repository-specific cases under `tests/torchtitan-ascend/` to [`ci/run_testlist.py`](run_testlist.py). The A2 test runner loads CANN and the other runtime environments automatically, including when invoked through `docker exec`; no manual entrypoint invocation is required.

GitCode A2 jobs run [the installer](../scripts/build-npu-wheels.sh) with `--ensure-torch-npu`. It verifies the official wheel’s SHA-256 and installs it. Triton stays unchanged.

### Test-Specific Dependencies

CPU and A2 images install TorchAO from the `ci` dependency group. A5 images install the TorchAO and TorchAO-Ascend pair from the `quant` extra for MXFP8, HIF8 and W4A8 tests. CPU images also install Triton and Dist-MoE from `ci-cpu` and both HyperParallel and FSDPTurbo from the project extras. The pins are in [pyproject.toml](../pyproject.toml). CI installs these packages with `--no-deps` to avoid pulling in accelerator runtimes.

In GitCode's CPU and two-card A2 jobs, [`ci/run-testlist.sh`](run-testlist.sh) refreshes the test dependencies declared in the PR when dependency pins change or packages are missing, and reuses the preinstalled image packages otherwise. Local runs use the packages in the image.

### Local CPU Validation

Run on the host, using the image's source at `/opt/torchtitan-ascend`:

```bash
docker run --rm torchtitan-ascend:0.5.0-cpu-bookworm-py3.12 \
    bash /opt/torchtitan-ascend/ci/run-testlist.sh cpu
```

### Local A2 Validation

The following example runs the 8-card list. Run in Bash on a host with the Ascend driver installed and device IDs `0..7`:

```bash
docker run --rm --network host --ipc host \
    --device=/dev/davinci{0..7} \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-910b-ubuntu22.04-py3.12 \
    bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-8card
```

Distributed tests start their own workers. Do not wrap the entire list in another `torchrun` invocation.

## Script Arguments and Results

```bash
# From the checkout root inside the container: install, copy, and collect CPU tests
BATCH=100 bash ci/run-testlist.sh cpu --collect-only
```

| Argument | Meaning | Default |
| ------ | ------ | ------ |
| `cpu` / `a2-1card` / `a2-2card` / `a2-8card` | Run the corresponding list; allocate devices for the group | `cpu` |
| `BATCH` | Positive target number of entries per worker batch. A single file group can exceed it | `250` |
| `JOBS` | Parallel pytest worker count (each with an isolated cold compiler cache) | Auto-scaled by CPU affinity for `cpu` (up to `8`) and `a2-1card` (up to `6`); `1` otherwise or with custom pytest arguments |
| `SHARD` | Shard slice `INDEX/TOTAL` (positive integers with `INDEX <= TOTAL`) | `1/1` |
| `WORKDIR` | TorchTitan test working directory | `/opt/torchtitan` |
| `TESTLIST` | Custom upstream list, relative to the invocation directory | `ci/testlists/<target>.txt` |
| pytest arguments | Passed to each pytest invocation, such as `--collect-only` | None |

`cpu` and `a2-1card` run all repository unit test files under `tests/torchtitan-ascend/unit_tests/` for their device layer; `a2-2card` and `a2-8card` only select repository cases marked with `@pytest.mark.multi_gpu` so single-card compiled suites are not repeated.

The runner skips blank lines and comments. Parallel CPU jobs collect repository tests before distributing pytest node IDs. Upstream CPU tests sharing a fixed port and single-card A2 tests stay together by file across shards, workers and batches. Register new CPU suites sharing a fixed port in `FIXED_PORT_FILES` in [run_testlist.py](run_testlist.py).

Parallel workers use private compiler caches, pytest caches and temporary directories. To keep local `--lf` history, use `JOBS=1` from the first run. Passing pytest arguments or setting a nonempty `PYTEST_ADDOPTS` selects serial execution. An explicit `JOBS>1` then fails before installation. Each source and batch runs a separate pytest session. Options such as `--junitxml` that write to a shared path leave only the last report. Run pytest directly on the intended cases in one session for a single report.

### Reading the Actions Log

- `START` shows the target, worker count and shard. `RUN` and `DONE` identify the source, worker and batch (e.g. `ascend/w2/b1`). Every 30 seconds `LIVE` shows the completed case count and longest waiting worker. Search for full node IDs to find individual pytest outcomes.
- `FAIL` identifies the stage and error. `REPRO` gives a single-case command for the same environment. Failed batches print their pytest output. Later batches still run. Failed CPU pre-collection stops the repository phase.
- The summary separates upstream and repository results. Collection skips and deselections are counted separately. Check the skip reasons and device requirements for any source marked `ALL_SKIPPED`. The `multi_gpu` marker only selects cases. Tests requiring `torchrun` still need the specified launcher.
- The exit code is `1` for any failed batch or no matches across the run, `2` for invalid runner arguments or a missing or empty list, and `0` otherwise. Skipping an entire source produces a warning. Collection-only runs print a `Collection Summary`.

## Add Upstream Tests

### 1. Prepare Test Files and Lists on a Personal Branch

| Target | torchtitan adapted cases | torchtitan-ascend cases | Test List |
| ------ | ------ | ------ | ------ |
| CPU | `tests/torchtitan/unit_tests/cpu/` | `tests/torchtitan-ascend/unit_tests/cpu/` | `ci/testlists/cpu.txt` |
| A2 | `tests/torchtitan/unit_tests/gpu/` | `tests/torchtitan-ascend/unit_tests/gpu/` | `ci/testlists/a2-{1,2,8}card.txt` |

List entry paths match where CI actually collects the cases: entries under `tests/torchtitan/` use the path after being copied into the upstream checkout (drop the `torchtitan/` prefix); `tests/torchtitan-ascend/` needs no entries, as CI runs every case in that directory matching the target device layer.

Make changes on a personal branch in the host checkout. Prepare the complete test file when adaptation is required. When reusing an unchanged test from the pinned TorchTitan version, add only its list entry. CPU tests must run without NPU packages installed. Verify that each test file and node ID exists in the pinned upstream version. Repository-specific test cases go under `tests/torchtitan-ascend/`, which CI runs by default without any list entry.

Add the node ID to the corresponding TXT file's test-file group. Add a group comment for a new test file. Write one node ID per line, for example:

```text
tests/unit_tests/cpu/config/test_configurable.py::TestConfigurable::test_valid_config
```

This entry already exists and only demonstrates the format. Check for duplicates before adding an entry. Do not include `pytest`, command-line arguments, quotes, or inline comments in the list. New dependencies also require installation configuration changes.

Assign adapted torchtitan NPU tests to `a2-1card.txt`, `a2-2card.txt`, or `a2-8card.txt` according to their actual device requirement (`world_size` for distributed tests); register each entry in exactly one group to avoid duplicates. Repository-specific NPU cases need no registration and are collected by default for A2 targets.

### 2. Prepare the Target Test Image

Use the target CPU or A2 image; update the image when dependencies change.

### 3. Start a Validation Container

Run on the host from the repository root, mounting the local checkout at `/workspace/torchtitan-ascend`:

```bash
# CPU
docker run --rm -it -v "$PWD":/workspace/torchtitan-ascend torchtitan-ascend:0.5.0-cpu-bookworm-py3.12 bash
```

```bash
# A2
docker run --rm -it --network host --ipc host \
    --device=/dev/davinci{0..7} \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$PWD":/workspace/torchtitan-ascend \
    torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-910b-ubuntu22.04-py3.12 bash
```

### 4. Collect and Check New Tests

Run inside the container. For A2 tests, replace `cpu` with the corresponding A2 list target:

```bash
cd /workspace/torchtitan-ascend
bash ci/run-testlist.sh cpu --collect-only
```

Verify that the new node IDs are collected. Keep the complete `[parameter]` suffix for parameterized cases, without shell quotes in TXT lists. Adding a test file without registering its node IDs does not run it automatically. If a test is skipped, check its device, data, and dependency requirements.

### 5. Validate the Complete List and Submit a PR

Inside the corresponding container, run the complete list for its target:

```bash
# From the checkout root inside the CPU container
bash ci/run-testlist.sh cpu

# From the checkout root inside the A2 container, select the allocated device count
bash ci/run-testlist.sh a2-1card
bash ci/run-testlist.sh a2-2card
bash ci/run-testlist.sh a2-8card
```

After the complete list passes, commit the test files, matching list, and required code or dependency configuration, then submit a PR to the official target branch. Keep the original branch for an existing PR. Report the tested commit, image name, commands, and pytest pass, fail, and skip results in the PR. Skipped tests alone do not establish successful validation.

## License

This project uses the [BSD 3-Clause License](../LICENSE). See the [third-party notice](../Third_Party_Open_Source_Software_Notice) for component attributions.
