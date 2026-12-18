# SPDX-License-Identifier: BSD-3-Clause
"""Schedule pytest batches for the upstream list and the repository test tree."""

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from testlist_report import Batch, log, Phase, summary

# These suites initialize process groups on fixed ports (29511 and 12362).
FIXED_PORT_FILES = {
    "tests/unit_tests/cpu/components/checkpointer/test_checkpoint.py",
    "tests/unit_tests/cpu/models/common/test_cp_attention.py",
}
COMPRESSOR = (
    "tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_compressor.py::"
)


@dataclass(frozen=True)
class Config:
    target: str
    source_dir: Path
    workdir: Path
    entries: list[str]
    batch_size: int
    jobs: int
    shard: int
    shards: int
    pytest_args: list[str]
    custom: bool


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--target", required=True, choices=("cpu", "a2-1card", "a2-2card", "a2-8card")
    )
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--testlist", required=True, type=Path)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.workdir.is_dir():
        parser.error(f"workdir not found: {args.workdir}")
    try:
        lines = args.testlist.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        parser.error(f"cannot read test list: {error}")
    entries = [
        entry for line in lines if (entry := line.strip()) and not entry.startswith("#")
    ]
    if not entries:
        parser.error(f"no test cases in {args.testlist}")

    def positive(name: str, default: int) -> int:
        raw = os.environ.get(name, str(default))
        if not re.fullmatch("[1-9][0-9]*", raw):
            parser.error(f"{name} must be a positive integer")
        return int(raw)

    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", os.environ.get("SHARD", "1/1"))
    if not match or int(match[1]) > int(match[2]):
        parser.error("SHARD must be INDEX/TOTAL with 1 <= INDEX <= TOTAL")

    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    # Keep user options, cache and output files under the control of native pytest.
    custom = bool(pytest_args or os.environ.get("PYTEST_ADDOPTS"))
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    auto = {"cpu": min(8, cpus // 2), "a2-1card": min(6, cpus // 4)}
    jobs = positive("JOBS", 1 if custom else max(1, auto.get(args.target, 1)))
    if custom and jobs > 1:
        parser.error("custom pytest arguments or PYTEST_ADDOPTS require JOBS=1")
    config = Config(
        args.target,
        args.source_dir.resolve(),
        args.workdir.resolve(),
        entries,
        positive("BATCH", 250),
        jobs,
        int(match[1]),
        int(match[2]),
        pytest_args,
        custom,
    )
    if args.validate_only:
        parser.exit()
    return config


def discover(cfg: Config) -> list[str]:
    device = "cpu" if cfg.target == "cpu" else "gpu"
    directory = cfg.source_dir / "tests/torchtitan-ascend/unit_tests" / device

    def fail(error: OSError) -> None:
        raise error

    return sorted(
        (Path(root) / name).relative_to(cfg.source_dir).as_posix()
        for root, _, files in os.walk(directory, onerror=fail)
        for name in files
        if name.startswith("test_") and name.endswith(".py")
    )


def groups(entries: list[str], *, by_file: bool) -> list[list[str]]:
    grouped = {}
    for i, entry in enumerate(entries):
        path = entry.partition("::")[0]
        key = path if by_file or path in FIXED_PORT_FILES else i
        grouped.setdefault(key, []).append(entry)
    return list(grouped.values())


def batches(units: list[list[str]], limit: int):
    batch = []
    for unit in units:
        if batch and len(batch) + len(unit) > limit:
            yield batch
            batch = []
        batch.extend(unit)
    if batch:
        yield batch


def worker_env(cfg: Config, directory: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(Path(__file__).parent), env.get("PYTHONPATH")))
    )
    if cfg.jobs > 1:
        for name in ("TRITON", "TORCHINDUCTOR", "HELION"):
            env[f"{name}_CACHE_DIR"] = str(directory / name)
        threads = (
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            if cfg.target == "cpu"
            else ("TORCHINDUCTOR_COMPILE_THREADS",)
        )
        for name in threads:
            env.setdefault(name, "4")
    return env


async def stop_group(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
        for _ in range(20):
            await asyncio.sleep(0.1)
            process.poll()
            os.killpg(process.pid, 0)
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


async def execute(
    cmd: list[str], *, env: dict[str, str], directory: Path, phase: Phase, batch: Batch
) -> int:
    # Each subprocess owns its event stream. Never mix test output with the protocol.
    events = directory / "events.jsonl"
    env["TTA_EVENTS"] = str(events)
    with events.open("w+b") as stream, (directory / "pytest.log").open("wb") as output:
        process = subprocess.Popen(
            cmd,
            cwd=batch.cwd,
            env=env,
            start_new_session=True,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            while True:
                code = process.poll()
                while line := stream.readline():
                    if not line.endswith(b"\n") and code is None:
                        stream.seek(-len(line), os.SEEK_CUR)
                        break
                    phase.report(batch, **json.loads(line))
                if code is not None:
                    return code
                phase.heartbeat()
                await asyncio.sleep(0.1)
        finally:
            if process.poll() is None:
                await stop_group(process)


async def run_batch(
    cfg: Config,
    phase: Phase,
    batch: Batch,
    entries: list[str],
    directory: Path,
    *,
    expand: bool = False,
) -> None:
    directory.mkdir(exist_ok=True)
    env = worker_env(cfg, directory)
    cmd = [sys.executable, "-m", "pytest", "-p", "pytest_reporter", "--color=no"]
    if phase.name == "ascend" and cfg.target != "cpu":
        # Keep the Compressor exclusion until CI supports grad_enabled=True.
        cmd.append(f"--deselect={COMPRESSOR}")
        if cfg.target in ("a2-2card", "a2-8card"):
            env["TTA_MULTI_GPU"] = "1"
    if cfg.jobs > 1:
        cmd.extend(
            [
                f"--basetemp={directory / 'tmp'}",
                "-o",
                f"cache_dir={directory / 'pytest_cache'}",
            ]
        )
    if expand:
        cmd.append("--collect-only")
        env["TTA_EXPAND"] = "1"
    cmd.extend(cfg.pytest_args)
    cmd.extend(entries)

    phase.active[batch.label] = batch
    started = time.monotonic()
    log(f"▶️  RUN    {batch.label}  entries={len(entries)}")
    code = await execute(cmd, env=env, directory=directory, phase=phase, batch=batch)
    del phase.active[batch.label]
    counts = batch.counts
    filtered = (
        code == 5
        and not counts["selected"]
        and (counts["deselected"] or counts["collection_skips"])
    )
    failed = (
        bool(batch.first_failure) or not batch.finished or (code != 0 and not filtered)
    )
    if expand:
        # The actual workers count the selected items, not the discovery pass.
        if len(batch.nodes) != counts.pop("selected", 0):
            failed = True
    elif batch.collect:
        phase.collected_only = True
    elif code == 0 and counts["selected"] != batch.completed:
        log(
            f"❌ FAIL   {batch.label}  expected={counts['selected']}  reported={batch.completed}"
        )
        failed = True
    phase.counts.update(counts)
    if failed:
        reason = batch.first_failure
        if code == 4:
            reason = "batch not executed"
        elif not batch.finished:
            reason = f"missing session report, last={batch.current}"
        phase.failures.append(f"{batch.label}  pytest_exit={code}  {reason}")
        log(f"❌ BATCH  {phase.failures[-1]}")
    if failed or cfg.custom:
        with (directory / "pytest.log").open(errors="replace") as output:
            for line in output:
                print(line.rstrip() if batch.collect else "│ " + line.rstrip())
    if not failed:
        result = " ".join(f"{k.lower()}={v}" for k, v in counts.items() if v)
        if expand:
            result = f"expanded={len(batch.nodes)}"
        log(f"🏁 DONE   {batch.label}  {time.monotonic() - started:.1f}s  {result}")


async def run_phase(cfg: Config, root: Path, *, upstream: bool) -> Phase:
    name, cwd = ("upstream", cfg.workdir) if upstream else ("ascend", cfg.source_dir)
    phase = Phase(name)
    entries = cfg.entries if upstream else discover(cfg)
    units = groups(entries, by_file=not upstream or cfg.target == "a2-1card")
    units = units[cfg.shard - 1 :: cfg.shards]
    size = sum(map(len, units))
    log(
        f"\n📦 {name}  {'entries' if upstream else 'files'}={size}/{len(entries)}  cwd={cwd}"
    )
    collect = None
    if not upstream and cfg.target == "cpu" and cfg.jobs > 1 and units:
        collect = Batch("ascend/collect", cwd)
        await run_batch(
            cfg, phase, collect, [u[0] for u in units], root / "collect", expand=True
        )
        units = [] if phase.failures else groups(collect.nodes, by_file=False)

    async def worker(index: int) -> None:
        label = f"{name}/w{index + 1}"
        directory = root / f"{name}-{index}"
        for number, items in enumerate(
            batches(units[index :: cfg.jobs], cfg.batch_size), 1
        ):
            await run_batch(
                cfg, phase, Batch(f"{label}/b{number}", cwd), items, directory
            )

    async with asyncio.TaskGroup() as tasks:
        for i in range(min(cfg.jobs, len(units))):
            tasks.create_task(worker(i))
    if (
        collect
        and not phase.failures
        and len(collect.nodes) != phase.counts["selected"]
    ):
        phase.failures.append(
            f"{collect.label}  collected={len(collect.nodes)}  selected={phase.counts['selected']}"
        )
        log(f"❌ FAIL   {phase.failures[-1]}")
    phase.end()
    return phase


async def run(cfg: Config) -> int:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, task.cancel, sig)
    mode = "  serial=custom-pytest-options" if cfg.custom else ""
    log(
        f"🚀 START  target={cfg.target}  jobs={cfg.jobs}  batch={cfg.batch_size}  shard={cfg.shard}/{cfg.shards}{mode}"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="tta-testlist-") as tmp:
            upstream = await run_phase(cfg, Path(tmp), upstream=True)
            ascend = await run_phase(cfg, Path(tmp), upstream=False)
            return summary([upstream, ascend])
    except asyncio.CancelledError as error:
        log(f"🛑 CANCEL signal={error.args[0]}")
        return 128 + error.args[0]


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(run(parse_args())))
    except OSError as error:
        sys.exit(f"ERROR: {error}")
