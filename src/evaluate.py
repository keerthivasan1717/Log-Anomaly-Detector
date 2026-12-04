"""End-to-end training, 3-way chronological calibration, fault-injection evaluation, and ablation reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.collector import read_jsonl
from src.fault_injection.runner import FaultEvent
from src.features import WindowFeatureExtractor, WindowSample
from src.models.autoencoder import AutoencoderDetector
from src.models.isolation_forest import IsolationForestDetector
from src.parser import LogParser


@dataclass
class EvalMetrics:
    model_name: str
    window_sec: float
    threshold_percentile: float
    faults_detected: int
    total_faults: int
    detection_rate: float
    false_positive_rate: float
    mean_latency_sec: float | None
    std_latency_sec: float | None
    window_precision: float
    window_recall: float
    window_f1: float


def load_fault_events(path: str | Path) -> list[FaultEvent]:
    events: list[FaultEvent] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(FaultEvent(**json.loads(line)))
    return events


def window_overlaps_fault(
    win: WindowSample,
    fault: FaultEvent,
    grace_sec: float = 5.0,
) -> bool:
    """True if [win.start_time, win.end_time] overlaps [fault.start_ts, fault.end_ts + grace_sec]."""
    return win.end_time >= fault.start_ts and win.start_time <= (fault.end_ts + grace_sec)


def compute_metrics(
    model_name: str,
    window_sec: float,
    threshold_percentile: float,
    normal_test_preds: np.ndarray,
    fault_windows: Sequence[WindowSample],
    fault_preds: np.ndarray,
    faults: Sequence[FaultEvent],
) -> EvalMetrics:
    """Compute FPR on held-out normal test windows + detection rate, latency spread, and F1."""
    fpr = float(normal_test_preds.mean()) if len(normal_test_preds) > 0 else 0.0

    y_true = np.array(
        [any(window_overlaps_fault(w, f) for f in faults) for w in fault_windows],
        dtype=bool,
    )
    y_pred = np.asarray(fault_preds, dtype=bool)

    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    detected = 0
    latencies: list[float] = []
    for fault in faults:
        first_alert_ts: float | None = None
        for w, pred in zip(fault_windows, y_pred):
            if pred and window_overlaps_fault(w, fault):
                first_alert_ts = w.end_time
                break
        if first_alert_ts is not None:
            detected += 1
            latencies.append(max(0.0, first_alert_ts - fault.start_ts))

    total_faults = len(faults)
    detection_rate = detected / total_faults if total_faults > 0 else 0.0
    mean_latency = float(np.mean(latencies)) if latencies else None
    std_latency = float(np.std(latencies)) if latencies else None

    return EvalMetrics(
        model_name=model_name,
        window_sec=window_sec,
        threshold_percentile=threshold_percentile,
        faults_detected=detected,
        total_faults=total_faults,
        detection_rate=detection_rate,
        false_positive_rate=fpr,
        mean_latency_sec=mean_latency,
        std_latency_sec=std_latency,
        window_precision=precision,
        window_recall=recall,
        window_f1=f1,
    )


def run_evaluation(
    normal_path: str | Path = "data/normal_train.jsonl",
    fault_log_path: str | Path = "data/fault_capture.jsonl",
    fault_events_path: str | Path = "data/fault_events.jsonl",
    output_dir: str | Path = "results",
) -> list[EvalMetrics]:
    """Train on 60% normal, calibrate on 20% normal, test on 20% normal + fault stream."""
    normal_events = list(read_jsonl(normal_path))
    fault_log_events = list(read_jsonl(fault_log_path))
    faults = load_fault_events(fault_events_path)

    # Strict 3-way chronological split: 60% train / 20% calibration / 20% test
    n = len(normal_events)
    train_end = int(n * 0.6)
    cal_end = int(n * 0.8)
    train_events = normal_events[:train_end]
    cal_events = normal_events[train_end:cal_end]
    test_events = normal_events[cal_end:]

    all_results: list[EvalMetrics] = []

    for window_sec in (15.0, 30.0):
        parser = LogParser()
        train_parsed = [parser.parse(e.message, unit=e.unit) for e in train_events]
        cal_parsed = [parser.parse(e.message, unit=e.unit) for e in cal_events]
        test_parsed = [parser.parse(e.message, unit=e.unit) for e in test_events]
        fault_parsed = [parser.parse(e.message, unit=e.unit) for e in fault_log_events]

        extractor = WindowFeatureExtractor(window_sec=window_sec, stride_sec=5.0)
        extractor.fit_vocab(train_parsed)

        X_train = np.vstack([w.features for w in extractor.transform_stream(train_events, train_parsed)])
        X_cal = np.vstack([w.features for w in extractor.transform_stream(cal_events, cal_parsed)])
        X_test = np.vstack([w.features for w in extractor.transform_stream(test_events, test_parsed)])
        fault_wins = extractor.transform_stream(fault_log_events, fault_parsed)
        X_fault = np.vstack([w.features for w in fault_wins])

        # Fit once per (model, window_sec), then calibrate at each percentile
        if_det = IsolationForestDetector(contamination=0.01)
        if_det.fit(X_train, threshold_percentile=99.0, X_cal=X_cal)

        ae_det = AutoencoderDetector(input_dim=extractor.feature_dim, epochs=35)
        ae_det.fit(X_train, threshold_percentile=99.0, X_cal=X_cal)

        for pct in (95.0, 99.0):
            if_det.calibrate(X_cal, threshold_percentile=pct)
            all_results.append(
                compute_metrics(
                    model_name="IsolationForest",
                    window_sec=window_sec,
                    threshold_percentile=pct,
                    normal_test_preds=if_det.predict(X_test),
                    fault_windows=fault_wins,
                    fault_preds=if_det.predict(X_fault),
                    faults=faults,
                )
            )

            ae_det.calibrate(X_cal, threshold_percentile=pct)
            all_results.append(
                compute_metrics(
                    model_name="Autoencoder",
                    window_sec=window_sec,
                    threshold_percentile=pct,
                    normal_test_preds=ae_det.predict(X_test),
                    fault_windows=fault_wins,
                    fault_preds=ae_det.predict(X_fault),
                    faults=faults,
                )
            )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "eval_metrics.json").write_text(
        json.dumps([asdict(r) for r in all_results], indent=2),
        encoding="utf-8",
    )
    (out_path / "eval_report.md").write_text(
        format_markdown_table(all_results),
        encoding="utf-8",
    )
    return all_results


def format_markdown_table(results: Sequence[EvalMetrics]) -> str:
    lines = [
        "# Fault-Injection Evaluation Results\n",
        "Chronological split: **60% Train / 20% Calibration / 20% Held-out Normal Test**. "
        "Injected faults are synthetic (isolated `systemd-cat`, `systemd-run` cgroup OOM, and user service crash-loops).\n",
        "| Model | Window (s) | Threshold Pct | Faults Detected | Detection Rate | Normal Test FPR | Latency (mean ± std s) | Window F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if r.mean_latency_sec is not None and r.std_latency_sec is not None:
            lat = f"{r.mean_latency_sec:.1f} ± {r.std_latency_sec:.1f}"
        else:
            lat = "N/A"
        lines.append(
            f"| {r.model_name} | {r.window_sec:.0f} | p{r.threshold_percentile:.0f} | "
            f"{r.faults_detected}/{r.total_faults} | {r.detection_rate:.0%} | "
            f"{r.false_positive_rate:.1%} | {lat} | {r.window_f1:.3f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    res = run_evaluation()
    print(format_markdown_table(res))
