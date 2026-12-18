# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
"""Type-check the Hyper integration against its fixed policy definition."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from pathlib import Path


def main():
    """Check the Hyper extension with its pinned mixed-precision policy."""
    root = Path(__file__).resolve().parent.parent
    site_packages = Path(sysconfig.get_path("purelib"))
    if not (site_packages / "hyper_parallel/core/fully_shard/utils.py").is_file():
        raise RuntimeError("The pinned HyperParallel source is unavailable")
    with (root / "pyproject.toml").open("rb") as stream:
        base = tomllib.load(stream)["tool"]["pyrefly"]
    imports = base["replace-imports-with-any"]
    policy_imports = [
        name for name in imports if name not in {"hyper_parallel", "hyper_parallel.*"}
    ]
    match = root / "torchtitan_ascend/extensions/hyper_parallel/fsdp/mp_policy.py"
    with tempfile.TemporaryDirectory(prefix="hyper-pyrefly-") as temp:
        temporary_root = Path(temp)
        shutil.copytree(
            site_packages / "hyper_parallel", temporary_root / "hyper_parallel"
        )
        patch_dir = root / "fixes/hyper-parallel"
        patches = sorted(patch_dir.glob("*.patch"))
        subprocess.run(
            ["git", "apply", *map(str, patches)], cwd=temporary_root, check=True
        )
        config_path = temporary_root / "pyrefly.toml"
        config = f'python-version = {json.dumps(base["python-version"])}\n'
        config += f"replace-imports-with-any = {json.dumps(imports)}\n"
        config += "[[sub-config]]\n"
        config += f"matches = {json.dumps(str(match))}\n"
        config += f"replace-imports-with-any = {json.dumps(policy_imports)}\n"
        config_path.write_text(config)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [
                "pyrefly",
                "check",
                str(root / "torchtitan_ascend/extensions/hyper_parallel/**/*.py"),
                str(root / "torchtitan_ascend/models/deepseek_v4_1/hp_fsdp.py"),
                "--config",
                str(config_path),
                "--search-path",
                str(root),
                "--search-path",
                str(temporary_root),
                "--site-package-path",
                str(site_packages),
                "--remove-unused-ignores",
                "--summarize-errors",
            ],
            cwd=root,
            env=env,
            check=False,
        )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
