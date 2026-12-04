"""Safe, isolated fault-injection runner that records ground-truth timestamps."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FaultEvent:
    fault_type: str
    start_ts: float
    end_ts: float
    details: str


def inject_ssh_bruteforce(attempts: int = 25, interval_sec: float = 0.1) -> FaultEvent:
    """Emit realistic sshd brute-force failure bursts into journald via systemd-cat."""
    start_ts = time.time()
    users = ["admin", "root", "ubuntu", "oracle", "postgres"]
    for i in range(attempts):
        user = users[i % len(users)]
        ip = f"185.220.101.{(i % 20) + 10}"
        port = 41000 + i
        msg = f"Failed password for invalid user {user} from {ip} port {port} ssh2"
        subprocess.run(
            ["systemd-cat", "-t", "sshd", "-p", "err"],
            input=msg + "\n",
            text=True,
            check=False,
        )
        time.sleep(interval_sec)
    end_ts = time.time()
    return FaultEvent(
        fault_type="ssh_bruteforce",
        start_ts=start_ts,
        end_ts=end_ts,
        details=f"{attempts} failed sshd auth events via systemd-cat",
    )


def inject_oom_kill(memory_max: str = "25M") -> FaultEvent:
    """Trigger a real Linux kernel cgroup OOM kill inside an isolated user scope."""
    start_ts = time.time()
    # Allocate ~120MB inside a 25MB cgroup with swap disabled -> guaranteed kernel OOM kill
    subprocess.run(
        [
            "systemd-run",
            "--user",
            "--wait",
            "-p",
            f"MemoryMax={memory_max}",
            "-p",
            "MemorySwapMax=0",
            "python3",
            "-c",
            "buf = [bytearray(1024 * 1024) for _ in range(120)]",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    end_ts = time.time()
    return FaultEvent(
        fault_type="oom_kill",
        start_ts=start_ts,
        end_ts=end_ts,
        details=f"cgroup OOM kill triggered under MemoryMax={memory_max}",
    )


def inject_failing_service(duration_sec: float = 6.0) -> FaultEvent:
    """Launch a transient systemd user service that crash-loops, then stop it cleanly."""
    unit_name = "fault-crashloop-test"
    subprocess.run(["systemctl", "--user", "stop", unit_name], capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", unit_name], capture_output=True)

    start_ts = time.time()
    subprocess.run(
        [
            "systemd-run",
            "--user",
            f"--unit={unit_name}",
            "--property=Restart=on-failure",
            "--property=RestartSec=1",
            "--property=StartLimitIntervalSec=0",
            "/bin/sh",
            "-c",
            "echo 'CRITICAL: upstream database connection refused' >&2; exit 1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    time.sleep(duration_sec)
    subprocess.run(["systemctl", "--user", "stop", unit_name], capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", unit_name], capture_output=True)
    end_ts = time.time()
    return FaultEvent(
        fault_type="failing_service",
        start_ts=start_ts,
        end_ts=end_ts,
        details=f"systemd user crash-loop for {duration_sec}s",
    )


def run_all_faults(
    output_path: str | Path = "data/fault_events.jsonl",
    gap_sec: float = 6.0,
    repeats: int = 5,
) -> list[FaultEvent]:
    """Run all 3 synthetic fault scenarios `repeats` times and save ground-truth timestamps."""
    events: list[FaultEvent] = []

    for r in range(1, repeats + 1):
        print(f"[Round {r}/{repeats}] Injecting SSH brute-force burst...")
        events.append(inject_ssh_bruteforce())
        time.sleep(gap_sec)

        print(f"[Round {r}/{repeats}] Injecting cgroup OOM kill...")
        events.append(inject_oom_kill())
        time.sleep(gap_sec)

        print(f"[Round {r}/{repeats}] Injecting failing systemd service crash-loop...")
        events.append(inject_failing_service(duration_sec=5.0))
        if r < repeats:
            time.sleep(gap_sec)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(asdict(ev)) + "\n")

    return events


if __name__ == "__main__":
    injected = run_all_faults()
    for ev in injected:
        print(f"Recorded {ev.fault_type}: {ev.start_ts:.2f} -> {ev.end_ts:.2f} ({ev.details})")

