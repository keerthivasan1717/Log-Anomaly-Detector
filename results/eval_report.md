# Fault-Injection Evaluation Results

Chronological split: **60% Train / 20% Calibration / 20% Held-out Normal Test**. Injected faults are synthetic (isolated `systemd-cat`, `systemd-run` cgroup OOM, and user service crash-loops).

| Model | Window (s) | Threshold Pct | Faults Detected | Detection Rate | Normal Test FPR | Latency (mean ± std s) | Window F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IsolationForest | 15 | p95 | 0/15 | 0% | 22.7% | N/A | 0.000 |
| Autoencoder | 15 | p95 | 15/15 | 100% | 0.7% | 3.7 ± 3.3 | 0.905 |
| IsolationForest | 15 | p99 | 0/15 | 0% | 0.0% | N/A | 0.000 |
| Autoencoder | 15 | p99 | 0/15 | 0% | 0.0% | N/A | 0.000 |
| IsolationForest | 30 | p95 | 0/15 | 0% | 23.1% | N/A | 0.000 |
| Autoencoder | 30 | p95 | 15/15 | 100% | 0.0% | 7.0 ± 8.4 | 0.905 |
| IsolationForest | 30 | p99 | 0/15 | 0% | 0.0% | N/A | 0.000 |
| Autoencoder | 30 | p99 | 0/15 | 0% | 0.0% | N/A | 0.000 |
