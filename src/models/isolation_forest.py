"""Unsupervised Isolation Forest anomaly detector for log windows."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IsolationForestDetector:
    """Isolation Forest with StandardScaler and calibrated percentile threshold."""

    def __init__(
        self,
        contamination: float = 0.01,
        n_estimators: int = 150,
        random_state: int = 42,
    ) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self.threshold: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        threshold_percentile: float = 99.0,
        X_cal: np.ndarray | None = None,
    ) -> None:
        """Fit scaler + Isolation Forest on normal train windows, calibrate on X_cal (or X_train)."""
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled)
        self.calibrate(X_cal if X_cal is not None else X_train, threshold_percentile)

    def calibrate(self, X_cal: np.ndarray, threshold_percentile: float = 99.0) -> None:
        """Set anomaly threshold on a held-out normal calibration split."""
        scores = self.score(X_cal)
        self.threshold = float(np.percentile(scores, threshold_percentile))

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores where higher = more anomalous."""
        X_scaled = self.scaler.transform(X)
        # sklearn decision_function returns >0 for inliers, <0 for outliers
        return -self.model.decision_function(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return boolean mask: True if window is anomalous."""
        return self.score(X) > self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        with Path(path).open("rb") as f:
            return pickle.load(f)

