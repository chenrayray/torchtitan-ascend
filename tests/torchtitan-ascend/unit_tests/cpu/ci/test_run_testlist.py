# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the test-list runner with real pytest subprocesses and isolated roots."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


_RUNNER = Path(__file__).resolve().parents[5] / "ci/run_testlist.py"


def _run(
    root,
    *args,
    jobs=None,
    target="cpu",
    fail=False,
    repository="def test_local(): pass",
    batch=250,
):
    upstream = root / "upstream"
    upstream.mkdir(exist_ok=True)
    (upstream / "test_suite.py").write_text(
        f"def test_first(tmp_path): assert {not fail}\n"
        "def test_second(): pass\n"
        "def test_unlisted(): assert False\n"
    )
    listing = root / "cases.txt"
    listing.write_text("test_suite.py::test_first\ntest_suite.py::test_second\n")
    source = root / "ascend"
    device = "cpu" if target == "cpu" else "gpu"
    tests = source / "tests/torchtitan-ascend/unit_tests" / device
    tests.mkdir(parents=True)
    (tests / "test_local.py").write_text(repository)

    # These tests can themselves be running under another test-list worker.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(root),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "BATCH": str(batch),
    }
    if jobs is not None:
        env["JOBS"] = str(jobs)
    return subprocess.run(
        [
            sys.executable,
            _RUNNER,
            "--source-dir",
            source,
            "--workdir",
            upstream,
            "--testlist",
            listing,
            "--target",
            target,
            "--",
            *args,
        ],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )


def test_custom_cache_preserves_unrelated_files(tmp_path):
    sentinel = tmp_path / "upstream/shared/keep"
    sentinel.parent.mkdir(parents=True)
    sentinel.touch()
    result = _run(tmp_path, "--cache-clear", "-o", "cache_dir=shared")
    assert result.returncode == 0, result.stdout
    assert sentinel.exists()


def test_parallel_basetemp_cannot_bypass_pytest_validation(tmp_path):
    sentinel = tmp_path / "upstream/worker-1/keep"
    sentinel.parent.mkdir(parents=True)
    sentinel.touch()
    result = _run(tmp_path, "--basetemp=.", jobs=2)
    assert sentinel.exists()
    assert result.returncode == 2, result.stdout


@pytest.fixture
def lastfailed(tmp_path):
    path = tmp_path / "upstream/.pytest_cache/v/cache/lastfailed"
    path.parent.mkdir(parents=True)
    return path


def test_workers_ignore_and_preserve_malformed_cache(tmp_path, lastfailed):
    lastfailed.write_text("{")
    result = _run(tmp_path, jobs=2)
    assert result.returncode == 0, result.stdout
    assert lastfailed.read_text() == "{"


def test_last_failed_outside_list_does_not_hide_failure(tmp_path, lastfailed):
    lastfailed.write_text('{"test_suite.py::test_unlisted": true}')
    result = _run(tmp_path, "--lf", fail=True)
    assert result.returncode == 1, result.stdout
    assert "test_suite.py::test_first FAILED" in result.stdout


@pytest.mark.parametrize("jobs", [1, 2])
def test_failure_reports_repro_and_keeps_running(tmp_path, jobs):
    result = _run(tmp_path, jobs=jobs, fail=True, batch=1)
    assert result.returncode == 1, result.stdout
    lines = result.stdout.splitlines()
    assert "test_suite.py::test_first FAILED" in lines
    assert "test_suite.py::test_second PASSED" in lines
    assert any(
        "REPRO" in line and "test_suite.py::test_first" in line for line in lines
    )
    assert "test_local.py::test_local PASSED" in result.stdout


def test_precollect_failure_cannot_be_retried_as_success(tmp_path):
    result = _run(
        tmp_path,
        jobs=2,
        repository=(
            "import sys\n"
            "if '--collect-only' in sys.argv or '--co' in sys.argv:\n"
            "    raise RuntimeError('broken pre-collection')\n"
            "def test_local(): pass\n"
        ),
    )
    assert result.returncode == 1, result.stdout
    assert "broken pre-collection" in result.stdout


def test_worker_exit_without_session_report_is_a_failure(tmp_path):
    result = _run(
        tmp_path, jobs=2, repository="import os\ndef test_early_exit(): os._exit(0)"
    )
    assert result.returncode == 1, result.stdout
    assert "test_early_exit" in result.stdout


def test_no_matching_tests_fails_even_in_quiet_mode(tmp_path):
    result = _run(tmp_path, "-q", "-k", "missing_test")
    assert result.returncode == 1, result.stdout
    assert "no tests selected" in result.stdout.lower()


def test_precollect_reports_skipped_module(tmp_path):
    result = _run(
        tmp_path,
        jobs=2,
        repository="import pytest\npytest.skip('unavailable module', allow_module_level=True)",
    )
    assert result.returncode == 0, result.stdout
    assert "unavailable module" in result.stdout


def test_multicard_reports_all_skipped_separately_from_upstream(tmp_path):
    result = _run(
        tmp_path,
        target="a2-2card",
        repository=(
            "import pytest\n"
            "def test_single(): assert False\n"
            "@pytest.mark.multi_gpu\n"
            "def test_multi(): pytest.skip('requires torchrun')\n"
        ),
    )
    assert result.returncode == 0, result.stdout
    assert "test_suite.py::test_first PASSED" in result.stdout
    assert "test_local.py::test_multi SKIPPED" in result.stdout
    assert "deselected=1" in result.stdout
    warnings = [
        line
        for line in result.stdout.splitlines()
        if "ALL_SKIPPED" in line and "WARN" in line
    ]
    assert len(warnings) == 1 and "ascend" in warnings[0]
    assert "requires torchrun" in result.stdout


def test_collect_only_lists_nodes_without_passing_them(tmp_path):
    result = _run(tmp_path, "--collect-only", "-q", fail=True)
    assert result.returncode == 0, result.stdout
    assert "test_suite.py::test_first" in result.stdout.splitlines()
    assert "Collection Summary" in result.stdout
    assert " PASSED" not in result.stdout


def test_zero_exit_cannot_hide_failure(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    (upstream / "conftest.py").write_text(
        "def pytest_sessionfinish(session): session.exitstatus = 0\n"
    )
    result = _run(tmp_path, "--rootdir=..", fail=True)
    assert result.returncode == 1, result.stdout
    command = next(line for line in result.stdout.splitlines() if "REPRO" in line)
    assert str(upstream) in command
    assert command.endswith(" -vv test_suite.py::test_first")


def test_precollected_items_must_reach_workers(tmp_path):
    source = tmp_path / "ascend"
    source.mkdir()
    (source / "conftest.py").write_text(
        "def pytest_collection_modifyitems(config, items):\n"
        "    if not config.option.collectonly:\n"
        "        config.hook.pytest_deselected(items=items[:])\n"
        "        items.clear()\n"
    )
    result = _run(tmp_path, jobs=2)
    assert result.returncode == 1, result.stdout
    assert "collected=1" in result.stdout and "selected=0" in result.stdout
