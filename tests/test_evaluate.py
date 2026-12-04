"""Unit tests for evaluation metrics calculation."""

import numpy as np

from src.evaluate import compute_metrics
from src.fault_injection.runner import FaultEvent
from src.features import WindowSample


def test_compute_metrics_tracks_detection_fpr_and_latency():
    faults = [
        FaultEvent(fault_type="ssh_bruteforce", start_ts=100.0, end_ts=105.0, details="test"),
        FaultEvent(fault_type="oom_kill", start_ts=200.0, end_ts=202.0, details="test"),
    ]
    fault_windows = [
        WindowSample(80.0, 95.0, 5, np.zeros(1), []),     # normal
        WindowSample(95.0, 110.0, 30, np.zeros(1), []),   # overlaps fault 1 (end=110 -> lat=10s)
        WindowSample(185.0, 200.0, 10, np.zeros(1), []),  # overlaps fault 2 (end=200 -> lat=0s)
    ]
    fault_preds = np.array([False, True, False])  # catches fault 1, misses fault 2
    normal_val_preds = np.array([False, False, True, False])  # 1/4 = 25% FPR

    m = compute_metrics(
        model_name="TestModel",
        window_sec=15.0,
        threshold_percentile=99.0,
        normal_test_preds=normal_val_preds,
        fault_windows=fault_windows,
        fault_preds=fault_preds,
        faults=faults,
    )
    assert m.faults_detected == 1
    assert m.total_faults == 2
    assert m.detection_rate == 0.5
    assert m.false_positive_rate == 0.25
    assert m.mean_latency_sec == 10.0

