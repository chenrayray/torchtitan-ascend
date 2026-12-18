# SPDX-License-Identifier: BSD-3-Clause
"""Report pytest events to the test-list runner, independently of terminal output."""

import json
import os
from pathlib import Path
from typing import TextIO

import pytest


def pytest_configure(config: pytest.Config) -> None:
    path = os.environ.pop("TTA_EVENTS")
    stream = open(path, "a", encoding="utf-8", buffering=1)
    config.add_cleanup(stream.close)
    config.pluginmanager.register(Reporter(stream, config.rootpath))
    if os.environ.pop("TTA_MULTI_GPU", ""):
        marker = config.option.markexpr
        config.option.markexpr = f"({marker}) and multi_gpu" if marker else "multi_gpu"


def _reason(report) -> str:
    detail = report.longrepr
    if isinstance(detail, tuple):
        return str(detail[2]).removeprefix("Skipped: ")
    return str(detail)


class Reporter:
    """Emit one outcome per item, accounting for setup and teardown failures."""

    def __init__(self, stream: TextIO, root: Path):
        self.root = root
        self.cwd = Path.cwd()
        self.stream = stream
        self.results = {}

    def emit(self, event: str, **fields) -> None:
        self.stream.write(json.dumps({"event": event, **fields}) + "\n")

    def failure(self, report, when: str) -> None:
        path, sep, test = report.nodeid.partition("::")
        self.emit(
            "failure",
            node=report.nodeid,
            target=os.path.relpath(self.root / path, self.cwd) + sep + test,
            when=when,
            error=report.longreprtext[-800:],
        )

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.emit("skip", node=report.nodeid, reason=_reason(report))
        elif report.failed:
            self.failure(report, "collect")

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        self.emit("deselected", count=len(items))

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.emit(
            "selected",
            count=len(session.items),
            collect=session.config.option.collectonly,
        )
        if os.environ.pop("TTA_EXPAND", ""):
            self.emit("nodes", items=[item.nodeid for item in session.items])

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        self.emit("start", node=nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        node = report.nodeid
        status, duration, reason = self.results.get(node, ("PASSED", 0.0, ""))
        if report.failed:
            status = "FAILED" if report.when == "call" else "ERROR"
            self.failure(report, report.when)
        elif status not in ("FAILED", "ERROR"):
            if hasattr(report, "wasxfail"):
                status = "XFAIL" if report.skipped else "XPASS"
                reason = report.wasxfail
            elif report.skipped:
                status, reason = "SKIPPED", _reason(report)
        self.results[node] = status, duration + report.duration, reason

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        if nodeid in self.results:
            status, duration, reason = self.results.pop(nodeid)
            self.emit(
                "case", node=nodeid, status=status, duration=duration, reason=reason
            )

    def pytest_sessionfinish(self) -> None:
        self.emit("finish")
