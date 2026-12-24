# SPDX-License-Identifier: BSD-3-Clause
"""Enforce layer import boundaries, core AST rules, and runtime patch isolation."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIRST_PARTY = ("torchtitan_ascend", "torchtitan_ascend_recipes")
DEVICE_MODULE = "torchtitan_ascend/device.py"
PATCHES_DIR = ROOT / "torchtitan_ascend" / "patches"
PATCHES_README = PATCHES_DIR / "README.md"

SHARED_OVERRIDE_PACKAGES = {
    "common",
    "deepep",
    "hyper_parallel",
    "memory",
    "moonep",
    "quantization",
    "vocab_parallel",
}

OPTIONAL_RUNTIMES = {
    "cann_ops_nn",
    "cann_ops_transformer",
    "cann_ops_transformer_custom",
    "deep_ep",
    "deep_ep_experimental",
    "fla_npu",
    "fsdp_turbo",
    "monarch",
    "moonep",
    "ops",
    "tile_kernels",
    "torch_npu",
    "torchft",
    "torchft_ascend",
    "vllm",
    "vllm_ascend",
}

UNDECLARED_EXTERNAL_PACKAGES = {
    "cann_ops_transformer_custom",
    "monarch",
    "ops",
    "vllm",
    "vllm_ascend",
}

SUPPORTED_PREFIXES = (
    "torchtitan_ascend/config/",
    "torchtitan_ascend/device.py",
    "torchtitan_ascend/extensions/",
    "torchtitan_ascend/models/",
    "torchtitan_ascend/overrides/",
    "torchtitan_ascend/patches/",
    "torchtitan_ascend_recipes/models/",
)

FORBIDDEN_LAYER_IMPORTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "core-independent-of-recipes",
        ("torchtitan_ascend",),
        ("torchtitan_ascend_recipes",),
    ),
    (
        "supported-independent-of-experiments",
        (
            "torchtitan_ascend.config",
            "torchtitan_ascend.device",
            "torchtitan_ascend.extensions",
            "torchtitan_ascend.models",
            "torchtitan_ascend.overrides",
            "torchtitan_ascend.patches",
            "torchtitan_ascend_recipes.models",
        ),
        ("torchtitan_ascend.experiments",),
    ),
    (
        "models-pure-semantics",
        ("torchtitan_ascend.models",),
        (
            "torchtitan_ascend.experiments",
            "torchtitan_ascend.extensions",
            "torchtitan_ascend.overrides",
            "torchtitan_ascend.patches",
        ),
    ),
    (
        "recipes-no-hardware-query",
        ("torchtitan_ascend_recipes",),
        ("torchtitan_ascend.device",),
    ),
    (
        "leaves-stay-leaves",
        ("torchtitan_ascend.config", "torchtitan_ascend.device"),
        (
            "torchtitan_ascend.experiments",
            "torchtitan_ascend.extensions",
            "torchtitan_ascend.models",
            "torchtitan_ascend.overrides",
            "torchtitan_ascend.patches",
        ),
    ),
    (
        "patches-self-contained",
        ("torchtitan_ascend.patches",),
        (
            "torchtitan_ascend.config",
            "torchtitan_ascend.experiments",
            "torchtitan_ascend.extensions",
            "torchtitan_ascend.models",
            "torchtitan_ascend.overrides",
            "torchtitan_ascend_recipes",
        ),
    ),
    (
        "only-setup-imports-patches",
        (
            "torchtitan_ascend.config",
            "torchtitan_ascend.device",
            "torchtitan_ascend.experiments",
            "torchtitan_ascend.extensions",
            "torchtitan_ascend.models",
            "torchtitan_ascend.overrides",
            "torchtitan_ascend_recipes",
        ),
        ("torchtitan_ascend.patches",),
    ),
)

# Existing debt allowlists (strictly ratcheted: remove entries once migrated).
LEGACY_IMPORTS = {
    "torchtitan_ascend.experiments.graph_trainer.compilation -> torchtitan_ascend.patches.inductor.split_with_sizes_copy",
    "torchtitan_ascend.extensions.hyper_parallel.fsdp.wrap -> torchtitan_ascend.patches.distributed._hyper_parallel_fsdp",
    "torchtitan_ascend.models.deepseek_v4_1.hp_fsdp -> torchtitan_ascend.extensions.hyper_parallel.fsdp.mp_policy",
    "torchtitan_ascend.models.deepseek_v4_1.hp_fsdp -> torchtitan_ascend.extensions.hyper_parallel.fsdp.prefetch",
    "torchtitan_ascend.models.deepseek_v4_1.hp_fsdp -> torchtitan_ascend.extensions.hyper_parallel.fsdp.wrap",
    "torchtitan_ascend.models.kimi_k3_1.hp_fsdp -> torchtitan_ascend.extensions.hyper_parallel.fsdp.prefetch",
    "torchtitan_ascend.models.kimi_k3_1.hp_fsdp -> torchtitan_ascend.extensions.hyper_parallel.fsdp.wrap",
    "torchtitan_ascend.patches.distributed._hyper_parallel_fsdp -> torchtitan_ascend.extensions.hyper_parallel.fsdp.param",
    "torchtitan_ascend.patches.distributed.dist_muon_scratch -> torchtitan_ascend.overrides.dist_muon",
    "torchtitan_ascend.patches.observability.batch_flops -> torchtitan_ascend.overrides.common.metrics",
    "torchtitan_ascend.patches.observability.metrics -> torchtitan_ascend.overrides.quantization",
    "torchtitan_ascend.patches.observability.metrics -> torchtitan_ascend.overrides.quantization.hif8",
    "torchtitan_ascend.patches.observability.metrics -> torchtitan_ascend.overrides.quantization.mxfp8.grouped",
    "torchtitan_ascend.patches.observability.metrics -> torchtitan_ascend.overrides.quantization.mxfp8.linear",
    "torchtitan_ascend_recipes.models.muse_glimmer -> torchtitan_ascend.device",
}

LEGACY_TRAINER_MODULES = {
    "torchtitan_ascend/overrides/memory/op_replay_training.py",
    "torchtitan_ascend/overrides/moonep/training.py",
}

LEGACY_UNDECLARED_IMPORT_MODULES = {
    "torchtitan_ascend/overrides/deepseek_v4_1/indexer.py",
    "torchtitan_ascend/overrides/qwen4_native/layers.py",
}


def _matches(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(f"{p}.") for p in prefixes)


def _discover_modules(root: Path) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for package in FIRST_PARTY:
        base = root / package
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            mod = (
                path.relative_to(root).as_posix().removesuffix(".py").replace("/", ".")
            )
            modules[mod.removesuffix(".__init__")] = path
    return modules


def _resolve_imports(
    module: str, path: Path, tree: ast.Module, known: set[str]
) -> set[str]:
    pkg = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                keep = len(pkg) - (node.level - 1)
                if keep < 0:
                    continue
                prefix = pkg[:keep]
                base = ".".join([*prefix, node.module] if node.module else prefix)
            else:
                base = node.module or ""
            for alias in node.names:
                candidate = f"{base}.{alias.name}" if base else alias.name
                if candidate in known:
                    targets.add(candidate)
                elif base:
                    targets.add(base)
    return {t for t in targets if t.split(".")[0] in FIRST_PARTY and t != module}


def _imported_roots(stmt: ast.AST) -> set[str]:
    if isinstance(stmt, ast.Import):
        return {alias.name.split(".")[0] for alias in stmt.names}
    if isinstance(stmt, ast.ImportFrom) and not stmt.level and stmt.module:
        return {stmt.module.split(".")[0]}
    return set()


def _check_top_level_runtimes(tree: ast.Module, relative: str) -> list[str]:
    errors: list[str] = []
    for stmt in tree.body:
        if hits := sorted(_imported_roots(stmt) & OPTIONAL_RUNTIMES):
            errors.append(
                f"[top-level-runtime-import] {relative}:{stmt.lineno}: "
                f"import {', '.join(hits)} inside the constructor or kernel instead of module top level"
            )
    return errors


def _has_trainer_boundary_violation(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if (isinstance(base, ast.Name) and base.id == "Trainer") or (
                    isinstance(base, ast.Attribute) and base.attr == "Trainer"
                ):
                    return True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations = [
                *(arg.annotation for arg in node.args.args),
                *(arg.annotation for arg in node.args.kwonlyargs),
                node.returns,
            ]
            for ann in annotations:
                if ann is not None and "Trainer.Config" in ast.unparse(ann):
                    return True
    return False


def _check_raw_device_queries(tree: ast.Module, relative: str) -> list[str]:
    device_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "torchtitan_ascend":
            for alias in node.names:
                if alias.name == "device":
                    device_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torchtitan_ascend.device" and alias.asname:
                    device_aliases.add(alias.asname)
    errors: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get_device_name"
            and not (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in device_aliases
            )
        ):
            errors.append(
                f"[raw-device-name-query] {relative}:{node.lineno}: "
                "use torchtitan_ascend.device (require_device or get_device_name) instead of querying torch.npu directly"
            )
    return errors


def _check_patches(patches_dir: Path, readme_path: Path) -> list[str]:
    errors: list[str] = []
    readme_links = {
        m.group(1).split("#", 1)[0]
        for m in re.finditer(
            r"\]\(([^)]+\.py)\)", readme_path.read_text(encoding="utf-8")
        )
        if not m.group(1).startswith(("http://", "https://", "/", ".."))
    }
    for path in sorted(patches_dir.rglob("*.py")):
        rel = path.relative_to(patches_dir).as_posix()
        if rel in ("__init__.py", "registry.py", "_imports.py"):
            continue
        parts = rel.split("/")
        is_private = any(p.startswith("_") and p != "__init__.py" for p in parts)
        is_public = not is_private and (
            len(parts) in (1, 2)
            and parts[-1] != "__init__.py"
            or (len(parts) == 3 and parts[2] == "__init__.py")
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        patch_names = {"patch"}
        if is_private:
            for stmt in tree.body:
                if isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    for dec in stmt.decorator_list:
                        if isinstance(dec, ast.Call) and (
                            (
                                isinstance(dec.func, ast.Name)
                                and dec.func.id in patch_names
                            )
                            or (
                                isinstance(dec.func, ast.Attribute)
                                and dec.func.attr == "patch"
                            )
                        ):
                            errors.append(
                                f"[private-patch-decorator] torchtitan_ascend/patches/{rel}:{dec.lineno}: "
                                "private _*.py patch modules must register lazily in an installer, "
                                "never via top-level @patch"
                            )
        elif is_public:
            has_patch = any(
                isinstance(n, ast.Call)
                and (
                    (isinstance(n.func, ast.Name) and n.func.id == "patch")
                    or (isinstance(n.func, ast.Attribute) and n.func.attr == "patch")
                )
                for n in ast.walk(tree)
            )
            if has_patch and rel not in readme_links:
                errors.append(
                    f"[undocumented-public-patch] torchtitan_ascend/patches/{rel}: "
                    "document public runtime patches in torchtitan_ascend/patches/README.md"
                )
    return errors


def check_repository(root: Path = ROOT) -> list[str]:
    """Check layer import boundaries, AST rules, and runtime patch isolation."""
    modules = _discover_modules(root)
    known = set(modules.keys())
    model_override_pkgs = tuple(
        f"torchtitan_ascend.overrides.{d.name}"
        for d in sorted((root / "torchtitan_ascend" / "overrides").iterdir())
        if d.is_dir()
        and not d.name.startswith("_")
        and d.name not in SHARED_OVERRIDE_PACKAGES
    )

    errors: list[str] = []
    seen_legacy_imports: set[str] = set()
    seen_trainer_modules: set[str] = set()
    seen_undeclared_modules: set[str] = set()

    for module, path in sorted(modules.items()):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        for target in sorted(_resolve_imports(module, path, tree, known)):
            edge = f"{module} -> {target}"
            violated: str | None = None
            for rule_name, sources, forbidden in FORBIDDEN_LAYER_IMPORTS:
                if _matches(module, sources) and _matches(target, forbidden):
                    violated = rule_name
                    break
            if violated is None:
                src_model = next(
                    (p for p in model_override_pkgs if _matches(module, (p,))), None
                )
                dst_model = next(
                    (p for p in model_override_pkgs if _matches(target, (p,))), None
                )
                if src_model and dst_model and src_model != dst_model:
                    violated = "model-overrides-independent"
            if violated is not None:
                if edge in LEGACY_IMPORTS:
                    seen_legacy_imports.add(edge)
                else:
                    errors.append(f"[{violated}] forbidden import: {edge}")

        if not relative.startswith("torchtitan_ascend/experiments/") and not (
            path.name.startswith("_") and path.name.endswith("_ops.py")
        ):
            errors.extend(_check_top_level_runtimes(tree, relative))

        if relative != DEVICE_MODULE:
            errors.extend(_check_raw_device_queries(tree, relative))

        if relative.startswith(
            ("torchtitan_ascend/models/", "torchtitan_ascend/overrides/")
        ) and _has_trainer_boundary_violation(tree):
            if relative in LEGACY_TRAINER_MODULES:
                seen_trainer_modules.add(relative)
            else:
                errors.append(
                    f"[trainer-outside-recipes] {relative}: keep Trainer and Trainer.Config assembly in torchtitan_ascend_recipes/"
                )

        if relative.startswith(SUPPORTED_PREFIXES):
            bad_pkgs = sorted(
                {
                    pkg
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.Import, ast.ImportFrom))
                    for pkg in (_imported_roots(node) & UNDECLARED_EXTERNAL_PACKAGES)
                }
            )
            if bad_pkgs:
                if relative in LEGACY_UNDECLARED_IMPORT_MODULES:
                    seen_undeclared_modules.add(relative)
                else:
                    errors.append(
                        f"[undeclared-external-import] {relative}: unsupported external "
                        f"package(s) {', '.join(bad_pkgs)} in public module"
                    )

    for stale in sorted(LEGACY_IMPORTS - seen_legacy_imports):
        errors.append(
            f"[stale-allowlist] remove resolved LEGACY_IMPORTS entry: {stale}"
        )
    for stale in sorted(LEGACY_TRAINER_MODULES - seen_trainer_modules):
        errors.append(
            f"[stale-allowlist] remove resolved LEGACY_TRAINER_MODULES entry: {stale}"
        )
    for stale in sorted(LEGACY_UNDECLARED_IMPORT_MODULES - seen_undeclared_modules):
        errors.append(
            f"[stale-allowlist] remove resolved LEGACY_UNDECLARED_IMPORT_MODULES entry: {stale}"
        )

    errors.extend(
        _check_patches(root / "torchtitan_ascend" / "patches", PATCHES_README)
    )
    return errors


def main() -> int:
    """Run architecture checks and print any violations."""
    errors = check_repository()
    for message in errors:
        print(message, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
