# Linux Log Anomaly Detector with Fault Injection

Real-time `systemd` / `journalctl` anomaly detection pipeline using **Drain3** online log template parsing, sliding-window feature engineering, and unsupervised models (**Isolation Forest** vs. **PyTorch Autoencoder**), evaluated against isolated, reproducible fault injections.

## Architecture

1. **Ingestion (`src/collector.py`)**: Streams `journalctl -o json` in real time or captures/replays `.jsonl` logs, normalizing binary `MESSAGE` byte arrays and systemd unit metadata.
2. **Template Parsing (`src/parser.py`)**: Strips ANSI escape codes and parses messages into structured templates via **Drain3** with regex masking (`UUID`, `IP`, `HEX`, `NUM`).
3. **Sliding-Window Features (`src/features.py`)**: Extracts fixed-width vectors (`15s` / `30s` windows, `5s` stride) containing known template counts, an explicit **`UNSEEN` template bucket**, volume, unique template count, error/warning ratios, Shannon entropy, and mean inter-arrival time.
4. **Unsupervised Detectors (`src/models/`)**:
   - `IsolationForestDetector` (tabular baseline)
   - `AutoencoderDetector` (PyTorch MLP reconstruction-error detector)
5. **Safe Fault Injection (`src/fault_injection/runner.py`)**:
   > **Note:** The injected faults are **synthetic and isolated** so they never harm the host OS:
   > - **SSH brute-force burst:** `systemd-cat -t sshd -p err` auth failures
   > - **Kernel cgroup OOM kill:** `systemd-run --user -p MemoryMax=25M -p MemorySwapMax=0`
   > - **Failing systemd service:** transient `systemd --user` crash-loop (`Restart=on-failure`)

## Evaluation Methodology & Results

- **Baseline:** 20,000 normal `journalctl` logs captured prior to fault injection.
- **Chronological 3-way split (zero leakage):** `60%` Train / `20%` Calibration (threshold selection) / `20%` Held-out Normal Test (FPR).
- **Fault Benchmark:** 5 repeats × 3 synthetic fault types = **15 fault events**.

See [`results/eval_report.md`](results/eval_report.md) for the full comparison table:
- **Autoencoder (15s window, p95):** **15/15 (100%)** faults detected, **0.7%** Normal Test FPR, **3.7 ± 3.3s** mean detection latency, **0.905** Window F1.
- **Autoencoder (30s window, p95):** **15/15 (100%)** faults detected, **0.0%** Normal Test FPR, **7.0 ± 8.4s** mean detection latency, **0.905** Window F1.
- **Isolation Forest:** Struggled on the high-dimensional sparse template count matrix (`0/15` on faults, `22.7%` FPR at p95).

## Quick Start

```bash
uv sync
.venv/bin/python -m pytest -v
```
