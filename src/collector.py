"""Real-time and offline journalctl log collector."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class LogEvent:
    """Normalized log entry parsed from journalctl JSON output."""

    timestamp: float  # Unix epoch in seconds
    unit: str
    priority: int  # Syslog priority: 0 (emerg) .. 7 (debug)
    message: str
    pid: str = ""

    @classmethod
    def from_journal_json(cls, raw: dict) -> "LogEvent":
        """Parse a single journalctl `-o json` object into a LogEvent."""
        ts_raw = raw.get("__REALTIME_TIMESTAMP", "0")
        timestamp = int(ts_raw) / 1_000_000.0

        unit = (
            raw.get("_SYSTEMD_UNIT")
            or raw.get("_SYSTEMD_USER_UNIT")
            or raw.get("SYSLOG_IDENTIFIER")
            or raw.get("_COMM")
            or "unknown"
        )

        try:
            priority = int(raw.get("PRIORITY", 6))
        except (TypeError, ValueError):
            priority = 6

        msg = raw.get("MESSAGE", "")
        # journalctl encodes non-UTF8 / binary messages as a list of byte ints
        if isinstance(msg, list):
            message = bytes(msg).decode("utf-8", errors="replace")
        else:
            message = str(msg)

        pid = str(raw.get("_PID", ""))
        return cls(
            timestamp=timestamp,
            unit=unit,
            priority=priority,
            message=message,
            pid=pid,
        )

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "unit": self.unit,
            "priority": self.priority,
            "message": self.message,
            "pid": self.pid,
        }


def stream_journalctl(
    follow: bool = True,
    lines: int | None = None,
    since: str | None = None,
    until: str | None = None,
) -> Iterator[LogEvent]:
    """Stream LogEvent objects from systemd journalctl."""
    cmd = ["journalctl", "-o", "json", "--no-pager"]
    if follow:
        cmd.append("-f")
    if lines is not None:
        cmd.extend(["-n", str(lines)])
    if since is not None:
        cmd.extend(["--since", since])
    if until is not None:
        cmd.extend(["--until", until])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                yield LogEvent.from_journal_json(raw)
            except json.JSONDecodeError:
                continue
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def read_jsonl(path: str | Path) -> Iterator[LogEvent]:
    """Replay saved LogEvent records from a JSONL file."""
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "__REALTIME_TIMESTAMP" in data:
                yield LogEvent.from_journal_json(data)
            else:
                yield LogEvent(**data)


def capture_journal_to_jsonl(
    output_path: str | Path,
    lines: int | None = 2000,
    since: str | None = None,
    until: str | None = None,
) -> int:
    """Capture historical journalctl logs to a JSONL file for offline training/eval."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as f:
        for event in stream_journalctl(follow=False, lines=lines, since=since, until=until):
            f.write(json.dumps(event.to_dict()) + "\n")
            count += 1
    return count

