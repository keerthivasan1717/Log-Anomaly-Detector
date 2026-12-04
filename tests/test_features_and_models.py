"""Unit tests for sliding-window feature extraction and anomaly detectors."""

import numpy as np

from src.collector import LogEvent
from src.features import WindowFeatureExtractor
from src.models.autoencoder import AutoencoderDetector
from src.models.isolation_forest import IsolationForestDetector
from src.parser import LogParser


def test_window_features_and_detectors_separate_faults():
    parser = LogParser()
    normal_events: list[LogEvent] = []
    normal_parsed = []

    # 120 seconds of calm normal logs (2 templates)
    for i in range(120):
        msg = (
            f"Scheduled healthcheck ok id={i}"
            if i % 2 == 0
            else f"Heartbeat from worker {i % 3}"
        )
        ev = LogEvent(timestamp=1000.0 + i, unit="app.service", priority=6, message=msg)
        normal_events.append(ev)
        normal_parsed.append(parser.parse(ev.message, unit=ev.unit))

    extractor = WindowFeatureExtractor(window_sec=15.0, stride_sec=5.0)
    extractor.fit_vocab(normal_parsed)
    normal_windows = extractor.transform_stream(normal_events, normal_parsed)
    X_train = np.vstack([w.features for w in normal_windows])

    # Fault burst: 20 rapid error logs with an unseen template
    fault_events: list[LogEvent] = []
    fault_parsed = []
    for j in range(20):
        ev = LogEvent(
            timestamp=2000.0 + j * 0.2,
            unit="sshd.service",
            priority=3,
            message=f"Failed password for root from 192.168.1.{j} port {40000 + j}",
        )
        fault_events.append(ev)
        fault_parsed.append(parser.parse(ev.message, unit=ev.unit))

    fault_windows = extractor.transform_stream(fault_events, fault_parsed)
    X_fault = np.vstack([w.features for w in fault_windows])

    # 1. Isolation Forest
    if_det = IsolationForestDetector(contamination=0.02)
    if_det.fit(X_train, threshold_percentile=95.0)
    assert if_det.score(X_fault).mean() > if_det.score(X_train).mean()
    assert if_det.predict(X_fault).any()

    # 2. Autoencoder
    ae_det = AutoencoderDetector(input_dim=extractor.feature_dim, epochs=25)
    ae_det.fit(X_train, threshold_percentile=95.0)
    assert ae_det.score(X_fault).mean() > ae_det.score(X_train).mean()
    assert ae_det.predict(X_fault).any()

