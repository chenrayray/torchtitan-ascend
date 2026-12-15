# TorchTitan-Ascend CI Docker Overview

[English](OVERVIEW.md) | [简体中文](OVERVIEW.zh.md)

## Image Information

| Target | Image Name | Base Image |
| ------ | ------ | ------ |
| CPU | `torchtitan-ascend:0.4.0-cpu-bookworm-py3.12` | `python:3.12-slim-bookworm` |
| Ascend 910B (`a2`) | `torchtitan-ascend:0.4.0-cann9.2.0-910b-ubuntu22.04-py3.12` | `ascendai/cann:9.2.0-910b-ubuntu22.04-py3.12` |
| Ascend 950 (`a5`) | `torchtitan-ascend:0.4.0-cann9.2.0-950-ubuntu22.04-py3.12` | `ascendai/cann:9.2.0-950-ubuntu22.04-py3.12` |

The [CPU](Dockerfile.cpu) and [NPU](Dockerfile.npu) builds share the [base dependency installation](install-common.sh). A2 and A5 use different CANN base images and FLA packages. Docker reuses cached dependencies and compiled backends across source edits.

The image working directory is `/opt/torchtitan-ascend`. CI runs upstream tests in `/opt/torchtitan` and Ascend tests in the root of this repository.

[Runtime dependencies](../requirements.txt) and [development dependencies](../requirements-dev.txt) share [version constraints](../constraints.txt). See [build-npu-wheels.sh](../scripts/build-npu-wheels.sh) and [fixes/README.md](../fixes/README.md) for NPU source revisions and patches.

## Build Images

Run from the repository root on an aarch64 build machine with Docker installed and access to dependency download sources.

| Build Variable | Purpose | Default |
| ------ | ------ | ------ |
| `PLATFORM` | Target container platform (NPU targets require `linux/arm64`) | `linux/arm64` |
| `MAX_JOBS` | Source compilation parallelism; adjust to available memory | `32` |
| `CORPORATE_CA_FILE` | Path to a PEM CA certificate for the corporate HTTPS gateway | Auto-detect a host certificate |

```bash
# CPU
bash ci/build.sh cpu 3.12

# Ascend 910B
bash ci/build.sh a2 3.12 9.2.0

# Ascend 950
bash ci/build.sh a5 3.12 9.2.0
```

Pass the target, Python version, and CANN version in that order. Omit the CANN version for CPU builds. The script selects the base image from these arguments and combines them with the [project version](../assets/version.txt) to generate the tags shown above.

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

The script installs code from its repository, copies adapted tests, and runs the corresponding list together with the repository-specific cases collected from `tests/torchtitan-ascend/` by device layer. The A2 test runner loads CANN and the other runtime environments automatically, including when invoked through `docker exec`; no manual entrypoint invocation is required.

### Test-Specific Dependencies

CPU and NPU images both install TorchAO from the `ci` dependency group. CPU images also install Triton and Dist-MoE from `ci-cpu` and HyperParallel from the project extra. The pins are in [pyproject.toml](../pyproject.toml). CI installs these packages with `--no-deps` to avoid pulling in accelerator runtimes.

In GitCode's CPU and two-card A2 jobs, [`ci/run-testlist.sh`](run-testlist.sh) installs the test dependencies declared in the PR. Local runs use the packages in the image.

### Local CPU Validation

Run on the host, using the image's source at `/opt/torchtitan-ascend`:

```bash
docker run --rm torchtitan-ascend:0.4.0-cpu-bookworm-py3.12 \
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
    torchtitan-ascend:0.4.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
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
| `BATCH` | Entries per batch; must be a positive integer | `150` |
| `WORKDIR` | TorchTitan test working directory | `/opt/torchtitan` |
| pytest arguments | Passed to each pytest invocation, such as `--collect-only` | None |

The list runner skips blank lines and comments. Each batch runs once, and the runner continues with later batches after a failure. Pytest prints details as each batch runs. The final summary lists failed batches and pytest's failure and error messages. If pytest cannot find a listed test, the summary marks that batch as unexecuted.

Filters such as `-k` can deselect an entire batch. The runner returns `0` on success, `1` if any batch fails or the filter matches no tests across all batches, and `2` for invalid runner arguments or a missing or empty list. Use pytest's `skipped` summary to identify skipped tests.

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
docker run --rm -it -v "$PWD":/workspace/torchtitan-ascend torchtitan-ascend:0.4.0-cpu-bookworm-py3.12 bash
```

```bash
# A2
docker run --rm -it --network host --ipc host \
    --device=/dev/davinci{0..7} \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$PWD":/workspace/torchtitan-ascend \
    torchtitan-ascend:0.4.0-cann9.2.0-910b-ubuntu22.04-py3.12 bash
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

This repository is released under Apache License 2.0. See [LICENSE](../LICENSE). Third-party licenses are provided in [LICENSE-BSD-3-Clause](../LICENSE-BSD-3-Clause) and [Third_Party_Open_Source_Software_Notice](../Third_Party_Open_Source_Software_Notice).
