"""Lightweight PyTorch Autoencoder anomaly detector for log windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class _MLPAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 8) -> None:
        super().__init__()
        hidden = max(16, min(64, input_dim))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    """Unsupervised reconstruction-error anomaly detector."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        lr: float = 1e-3,
        epochs: int = 40,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = StandardScaler()
        self.net = _MLPAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
        self.threshold: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        threshold_percentile: float = 99.0,
        X_cal: np.ndarray | None = None,
    ) -> list[float]:
        """Train Autoencoder on normal windows and calibrate threshold on X_cal (or X_train)."""
        X_scaled = self.scaler.fit_transform(X_train).astype(np.float32)
        dataset = TensorDataset(torch.from_numpy(X_scaled))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.net.train()
        losses: list[float] = []
        for _ in range(self.epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.net(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)
            losses.append(epoch_loss / len(X_scaled))

        self.calibrate(X_cal if X_cal is not None else X_train, threshold_percentile)
        return losses

    def calibrate(self, X_cal: np.ndarray, threshold_percentile: float = 99.0) -> None:
        """Set anomaly threshold on a held-out normal calibration split."""
        scores = self.score(X_cal)
        self.threshold = float(np.percentile(scores, threshold_percentile))

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute per-window reconstruction MSE (higher = more anomalous)."""
        self.net.eval()
        X_scaled = self.scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            tensor_x = torch.from_numpy(X_scaled)
            recon = self.net(tensor_x)
            mse = ((tensor_x - recon) ** 2).mean(dim=1)
        return mse.numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_dim": self.input_dim,
                "latent_dim": self.latent_dim,
                "state_dict": self.net.state_dict(),
                "scaler": self.scaler,
                "threshold": self.threshold,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AutoencoderDetector":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(input_dim=ckpt["input_dim"], latent_dim=ckpt["latent_dim"])
        det.net.load_state_dict(ckpt["state_dict"])
        det.scaler = ckpt["scaler"]
        det.threshold = float(ckpt["threshold"])
        return det

