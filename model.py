import os
import json
import math
import random
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Reproducibility helpers
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Loss functions
class ReconstructionLoss:
    def __init__(self, name: str = "mse"):
        self.name = name.lower()
        self.loss_fn = self._build()

    def _build(self) -> Callable:
        if self.name == "mse":
            return nn.MSELoss(reduction="none")
        if self.name == "mae":
            return nn.L1Loss(reduction="none")
        if self.name == "huber":
            return nn.SmoothL1Loss(reduction="none")
        raise ValueError(f"Unknown loss: {self.name}")

    def __call__(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # returns per-window loss
        loss = self.loss_fn(recon, target)
        return loss.mean(dim=(1, 2))

# Aggregation strategies

class WindowAggregator:
    def __init__(self, strategy: str = "mean", top_k: float = 0.1):
        self.strategy = strategy
        self.top_k = top_k

    def aggregate(self, scores: np.ndarray) -> float:
        if len(scores) == 0:
            return 0.0

        if self.strategy == "mean":
            return float(scores.mean())

        if self.strategy == "max":
            return float(scores.max())

        if self.strategy == "topk":
            k = max(1, int(len(scores) * self.top_k))
            return float(np.sort(scores)[-k:].mean())

        if self.strategy == "p95":
            return float(np.percentile(scores, 95))

        raise ValueError(f"Unknown aggregation strategy: {self.strategy}")


# Base model interfaces

class BaseAnomalyModel:
    def fit(self, windows: np.ndarray) -> None:
        raise NotImplementedError

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score_series(
        self,
        windows: np.ndarray,
        aggregator: WindowAggregator,
    ) -> float:
        scores = self.score_windows(windows)
        return aggregator.aggregate(scores)


# PCA baseline (kept intentionally)

class PCABaseline(BaseAnomalyModel):
    def __init__(self, n_components: Optional[int] = None):
        from sklearn.decomposition import PCA

        self.n_components = n_components
        self.model = PCA(n_components=n_components)

    def fit(self, windows: np.ndarray) -> None:
        flat = windows.reshape(len(windows), -1)
        self.model.fit(flat)

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        flat = windows.reshape(len(windows), -1)
        recon = self.model.inverse_transform(self.model.transform(flat))
        error = np.mean((flat - recon) ** 2, axis=1)
        return error



# Torch utilities


def build_dataloader(
    windows: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TensorDataset(torch.tensor(windows, dtype=torch.float32))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# Training diagnostics
class TrainingStats:
    def __init__(self):
        self.epoch_losses: List[float] = []

    def update(self, loss: float) -> None:
        self.epoch_losses.append(loss)

    def last(self) -> float:
        return self.epoch_losses[-1]

    def trend(self, window: int = 5) -> float:
        if len(self.epoch_losses) < window:
            return 0.0
        recent = self.epoch_losses[-window:]
        return recent[-1] - recent[0]


# Torch trainer (model-agnostic)

class TorchTrainer:
    def __init__(
        self,
        model: nn.Module,
        loss: ReconstructionLoss,
        lr: float = 1e-3,
        batch_size: int = 128,
        device: Optional[str] = None,
    ):
        self.model = model
        self.loss = loss
        self.batch_size = batch_size

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.stats = TrainingStats()

    def fit(
        self,
        windows: np.ndarray,
        epochs: int = 10,
        verbose: bool = True,
    ) -> None:
        loader = build_dataloader(windows, self.batch_size, shuffle=True)
        self.model.train()

        for epoch in range(epochs):
            total_loss = 0.0
            for (x,) in loader:
                x = x.to(self.device)
                recon = self.model(x)
                loss = self.loss(recon, x).mean()

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            self.stats.update(avg_loss)

            if verbose:
                print(f"epoch {epoch + 1}: loss={avg_loss:.6f}")

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        loader = build_dataloader(windows, self.batch_size, shuffle=False)
        self.model.eval()

        scores = []
        with torch.no_grad():
            for (x,) in loader:
                x = x.to(self.device)
                recon = self.model(x)
                error = self.loss(recon, x)
                scores.append(error.cpu().numpy())

        return np.concatenate(scores)

# Checkpoint utilities
def save_checkpoint(
    model: nn.Module,
    path: str,
    metadata: Optional[Dict] = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: str = "cpu",
) -> Dict:
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["state_dict"])
    return payload.get("metadata", {})

class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            hidden_dim,
            input_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        h = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder(h)
        return out


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = out[:, :, : x.size(2)]
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = out[:, :, : x.size(2)]
        out = self.relu(out)
        out = self.dropout(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        channels: List[int],
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        for i, ch in enumerate(channels):
            in_ch = input_dim if i == 0 else channels[i - 1]
            layers.append(
                TemporalBlock(
                    in_ch,
                    ch,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
            )
        self.encoder = nn.Sequential(*layers)
        self.decoder = nn.Conv1d(channels[-1], input_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        z = self.encoder(x)
        out = self.decoder(z)
        return out.transpose(1, 2)


class NeuralAnomalyModel(BaseAnomalyModel):
    def __init__(
        self,
        model: nn.Module,
        loss_name: str = "mse",
        lr: float = 1e-3,
        batch_size: int = 128,
        device: Optional[str] = None,
    ):
        self.loss = ReconstructionLoss(loss_name)
        self.trainer = TorchTrainer(
            model=model,
            loss=self.loss,
            lr=lr,
            batch_size=batch_size,
            device=device,
        )

    def fit(self, windows: np.ndarray, epochs: int = 20) -> None:
        self.trainer.fit(windows, epochs=epochs)

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        return self.trainer.score_windows(windows)


class ModelFactory:
    def __init__(self, seed: int = 42):
        set_seed(seed)

    def create(
        self,
        name: str,
        input_dim: int,
        **kwargs,
    ) -> BaseAnomalyModel:
        name = name.lower()

        if name == "pca":
            return PCABaseline(**kwargs)

        if name == "lstm":
            model = LSTMAutoencoder(
                input_dim=input_dim,
                hidden_dim=kwargs.get("hidden_dim", 64),
                num_layers=kwargs.get("num_layers", 2),
                dropout=kwargs.get("dropout", 0.1),
            )
            return NeuralAnomalyModel(
                model=model,
                loss_name=kwargs.get("loss", "mse"),
                lr=kwargs.get("lr", 1e-3),
                batch_size=kwargs.get("batch_size", 128),
            )

        if name == "tcn":
            model = TCNAutoencoder(
                input_dim=input_dim,
                channels=kwargs.get("channels", [32, 64, 64]),
                kernel_size=kwargs.get("kernel_size", 3),
                dropout=kwargs.get("dropout", 0.1),
            )
            return NeuralAnomalyModel(
                model=model,
                loss_name=kwargs.get("loss", "huber"),
                lr=kwargs.get("lr", 1e-3),
                batch_size=kwargs.get("batch_size", 128),
            )

        raise ValueError(f"Unknown model type: {name}")


class AnomalyScoringPipeline:
    def __init__(
        self,
        model: BaseAnomalyModel,
        aggregator: WindowAggregator,
    ):
        self.model = model
        self.aggregator = aggregator

    def fit(self, train_windows: np.ndarray, epochs: int = 20) -> None:
        if isinstance(self.model, PCABaseline):
            self.model.fit(train_windows)
        else:
            self.model.fit(train_windows, epochs=epochs)

    def score_series_batch(
        self,
        series_records: List[Dict],
    ) -> Dict[str, float]:
        results = {}
        for record in series_records:
            sid = record["series_id"]
            windows = record["windows"]
            score = self.model.score_series(windows, self.aggregator)
            results[sid] = score
        return results


class ExperimentResult:
    def __init__(self):
        self.window_scores: Dict[str, np.ndarray] = {}
        self.series_scores: Dict[str, float] = {}
        self.metadata: Dict = {}

    def add_series_score(self, sid: str, score: float) -> None:
        self.series_scores[sid] = score

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "series_scores.json"), "w") as f:
            json.dump(self.series_scores, f, indent=2)
        with open(os.path.join(path, "metadata.json"), "w") as f:
            json.dump(self.metadata, f, indent=2)
