# Fault-Injection Evaluation Results

| Model | Window (s) | Threshold Pct | Faults Detected | Detection Rate | Normal Val FPR | Mean Latency (s) | Window F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IsolationForest | 15 | p95 | 2/3 | 67% | 6.1% | 9.0 | 0.286 |
| Autoencoder | 15 | p95 | 3/3 | 100% | 27.3% | 7.2 | 0.909 |
| IsolationForest | 15 | p99 | 0/3 | 0% | 0.0% | N/A | 0.000 |
| Autoencoder | 15 | p99 | 3/3 | 100% | 15.2% | 7.2 | 0.909 |
| IsolationForest | 30 | p95 | 2/3 | 67% | 9.1% | 24.0 | 0.286 |
| Autoencoder | 30 | p95 | 3/3 | 100% | 36.4% | 18.9 | 1.000 |
| IsolationForest | 30 | p99 | 0/3 | 0% | 0.0% | N/A | 0.000 |
| Autoencoder | 30 | p99 | 3/3 | 100% | 21.2% | 18.9 | 0.909 |
