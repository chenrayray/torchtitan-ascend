# SPDX-License-Identifier: BSD-3-Clause
"""Render searchable test results and progress for the Actions log."""

import shlex
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import indent


def log(message: str) -> None:
    print(message, flush=True)


@dataclass
class Batch:
    label: str
    cwd: Path
    counts: Counter[str] = field(default_factory=Counter)
    nodes: list[str] = field(default_factory=list)
    current: str = "collecting"
    since: float = field(default_factory=time.monotonic)
    collect: bool = False
    finished: bool = False
    first_failure: str = ""
    completed: int = 0

    def event(self, event: str, **data) -> None:
        if event == "selected":
            self.counts["selected"] = data["count"]
            self.collect = data["collect"]
            log(
                f"🔎 SELECT {self.label}  selected={data['count']}  deselected={self.counts['deselected']}"
            )
        elif event == "deselected":
            self.counts["deselected"] += data["count"]
        elif event == "nodes":
            self.nodes = data["items"]
        elif event == "start":
            self.current = data["node"]
            self.since = time.monotonic()
        elif event == "finish":
            self.finished = True
        elif event == "failure":
            self.first_failure = self.first_failure or data["node"] or data["when"]
            if data["when"] == "collect":
                self.counts["ERROR"] += 1
            log(f"❌ FAIL   {self.label}  {data['when']}  {data['node']}")
            log(indent(data["error"], "│ "))
            if data["node"]:
                command = shlex.join(["python", "-m", "pytest", "-vv", data["target"]])
                log(f"   REPRO  cd {shlex.quote(str(self.cwd))} && {command}")


@dataclass
class Phase:
    name: str
    started: float = field(default_factory=time.monotonic)
    active: dict[str, Batch] = field(default_factory=dict)
    counts: Counter[str] = field(default_factory=Counter)
    skipped: Counter[tuple[str, str]] = field(default_factory=Counter)
    failures: list[str] = field(default_factory=list)
    slowest: list[tuple[float, str]] = field(default_factory=list)
    elapsed: float = 0.0
    collected_only: bool = False
    all_skipped: bool = False
    cases: int = 0
    last_update: float = field(default_factory=time.monotonic)

    def report(self, batch: Batch, event: str, **data) -> None:
        if event == "case":
            node, status = data["node"], data["status"]
            # Actions case lookup requires a bare node ID and pytest outcome.
            log(f"{node} {status}")
            batch.counts[status] += 1
            batch.completed += 1
            batch.current = "finishing"
            batch.since = time.monotonic()
            self.cases += 1
            if status != "SKIPPED" and data["duration"] >= 1:
                self.slowest.append((data["duration"], node))
            if status in ("SKIPPED", "XFAIL"):
                self.skipped[status, data["reason"]] += 1
        elif event == "skip":
            batch.counts["collection_skips"] += 1
            log(
                f"⏭️  SKIP   {batch.label}  collection  {data['node']}  {data['reason']}"
            )
        else:
            batch.event(event, **data)

    def heartbeat(self) -> None:
        now = time.monotonic()
        if now - self.last_update >= 30 and self.active:
            oldest = min(self.active.values(), key=lambda b: b.since)
            log(
                f"⏳ LIVE   {self.name}  elapsed={now - self.started:.0f}s  cases_done={self.cases}"
                f"  active={len(self.active)}  longest={oldest.label} ({now - oldest.since:.0f}s)  {oldest.current}"
            )
            self.last_update = now

    def end(self) -> None:
        self.elapsed = time.monotonic() - self.started
        c = self.counts
        self.all_skipped = (
            bool(c["SKIPPED"] or c["collection_skips"])
            and c["SKIPPED"] == c["selected"]
        )
        if self.all_skipped:
            log(
                f"⚠️  WARN   {self.name}  ALL_SKIPPED  selected={c['selected']}  collection_skips={c['collection_skips']}"
            )
        for (status, reason), count in self.skipped.most_common():
            log(f"   {status:<8} {self.name}  {count:>4} × {reason}")


def summary(phases: list[Phase]) -> int:
    totals = sum((p.counts for p in phases), Counter())
    failures = [label for p in phases for label in p.failures]
    elapsed = sum(p.elapsed for p in phases)
    collect_only = any(p.collected_only for p in phases)
    log("\n📋 Collection Summary" if collect_only else "\n📊 CI Test Summary")
    log(
        "┌──────────┬──────────┬────────┬────────┬───────┬────────┬───────┬───────┬─────────┐"
    )
    log(
        "│ Source   │ Selected │ Passed │ Failed │ Error │ Skip   │ XFail │ XPass │    Time │"
    )
    log(
        "├──────────┼──────────┼────────┼────────┼───────┼────────┼───────┼───────┼─────────┤"
    )
    rows = [(p.name, p.counts, p.elapsed) for p in phases]
    rows.append(("Total", totals, elapsed))
    for name, c, seconds in rows:
        log(
            f"│ {name:<8} │ {c['selected']:>8} │ {c['PASSED']:>6} │ {c['FAILED']:>6} │ {c['ERROR']:>5}"
            f" │ {c['SKIPPED']:>6} │ {c['XFAIL']:>5} │ {c['XPASS']:>5} │ {seconds:>6.1f}s │"
        )
    log(
        "└──────────┴──────────┴────────┴────────┴───────┴────────┴───────┴───────┴─────────┘"
    )
    if totals["collection_skips"] or totals["deselected"]:
        log(
            f"   collection_skips={totals['collection_skips']}  deselected={totals['deselected']}"
        )
    slowest = sorted((item for p in phases for item in p.slowest), reverse=True)[:5]
    for duration, node in slowest:
        log(f"🐢 SLOW   {duration:6.2f}s  {node}")
    if failures:
        log(f"❌ RESULT exit=1  failed_batches={len(failures)}")
        for failure in failures:
            log(f"   ↳ {failure}")
        return 1
    if not totals["selected"]:
        log("❌ RESULT exit=1  no tests selected")
        return 1
    if collect_only:
        log(f"📋 RESULT exit=0  collect-only  selected={totals['selected']}")
    elif skipped := [p.name for p in phases if p.all_skipped]:
        log(
            f"⚠️  RESULT exit=0  ALL_SKIPPED={','.join(skipped)}  elapsed={elapsed:.1f}s"
        )
    else:
        log(f"✅ RESULT exit=0  elapsed={elapsed:.1f}s")
    return 0
