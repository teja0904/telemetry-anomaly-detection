import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class Normalizer:
    def __init__(self):
        self.mean = None
        self.std = None
        self.fitted = False

    def fit(self, windows: np.ndarray) -> None:
        flat = windows.reshape(-1, windows.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0)
        self.std[self.std == 0] = 1.0
        self.fitted = True

    def transform(self, windows: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted")
        return (windows - self.mean) / self.std

    def save(self, path: str) -> None:
        obj = {"mean": self.mean.tolist(), "std": self.std.tolist()}
        with open(path, "w") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, path: str) -> "Normalizer":
        with open(path, "r") as f:
            obj = json.load(f)
        norm = cls()
        norm.mean = np.array(obj["mean"])
        norm.std = np.array(obj["std"])
        norm.fitted = True
        return norm


class TimeSeriesDataset:
    def __init__(
        self,
        data_dir: str,
        window_size: int = 128,
        stride: int = 16,
        min_sequence_length: int = 256,
        normalize: bool = True,
    ):
        self.data_dir = data_dir
        self.window_size = window_size
        self.stride = stride
        self.min_sequence_length = min_sequence_length
        self.normalize = normalize

        self.train_dir = os.path.join(data_dir, "train")
        self.test_dir = os.path.join(data_dir, "test")

        self.normalizers: Dict[int, Normalizer] = {}

        self._validate_directories()

    def _validate_directories(self) -> None:
        if not os.path.exists(self.train_dir):
            raise FileNotFoundError(self.train_dir)
        if not os.path.exists(self.test_dir):
            raise FileNotFoundError(self.test_dir)

    def _load_series(self, path: str) -> np.ndarray:
        series = np.load(path)

        if series.ndim != 2:
            raise ValueError(f"Expected 2D array, got {series.shape}")

        if series.shape[0] < self.min_sequence_length:
            raise ValueError("Sequence too short")

        if not np.isfinite(series).all():
            raise ValueError("NaN or inf values found")

        return series.astype(np.float32)

    def _generate_windows(
        self, series: np.ndarray
    ) -> Tuple[np.ndarray, List[int]]:
        windows = []
        starts = []

        max_start = series.shape[0] - self.window_size
        for start in range(0, max_start + 1, self.stride):
            end = start + self.window_size
            windows.append(series[start:end])
            starts.append(start)

        return np.stack(windows), starts

    def _group_series(self, split_dir: str) -> Dict[int, List[Tuple[str, np.ndarray]]]:
        grouped: Dict[int, List[Tuple[str, np.ndarray]]] = {}

        for fname in sorted(os.listdir(split_dir)):
            if not fname.endswith(".npy"):
                continue

            series_id = fname.replace(".npy", "")
            series = self._load_series(os.path.join(split_dir, fname))
            dim = series.shape[1]

            grouped.setdefault(dim, []).append((series_id, series))

        return grouped

    def _compute_stats(self, series_list: List[np.ndarray]) -> Dict[str, float]:
        lengths = [s.shape[0] for s in series_list]
        return {
            "num_series": len(series_list),
            "min_length": int(np.min(lengths)),
            "max_length": int(np.max(lengths)),
            "mean_length": float(np.mean(lengths)),
        }

    def prepare_training_data(
        self,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        grouped = self._group_series(self.train_dir)
        output = {}

        for dim, items in grouped.items():
            all_windows = []
            all_starts = []

            for _, series in items:
                windows, starts = self._generate_windows(series)
                all_windows.append(windows)
                all_starts.extend(starts)

            windows = np.concatenate(all_windows, axis=0)

            if self.normalize:
                norm = Normalizer()
                norm.fit(windows)
                windows = norm.transform(windows)
                self.normalizers[dim] = norm

            output[dim] = {
                "windows": windows,
                "window_starts": np.array(all_starts),
                "stats": self._compute_stats([s for _, s in items]),
            }

        return output

    def prepare_test_data(
        self,
    ) -> Dict[int, List[Dict[str, np.ndarray]]]:
        grouped = self._group_series(self.test_dir)
        output = {}

        for dim, items in grouped.items():
            norm = self.normalizers.get(dim)

            records = []
            for series_id, series in items:
                windows, starts = self._generate_windows(series)

                if self.normalize and norm is not None:
                    windows = norm.transform(windows)

                records.append(
                    {
                        "series_id": series_id,
                        "windows": windows,
                        "window_starts": np.array(starts),
                        "series_length": series.shape[0],
                    }
                )

            output[dim] = records

        return output

    def summarize(self) -> None:
        print("Dataset summary")
        print("Window size:", self.window_size)
        print("Stride:", self.stride)
        print("Normalize:", self.normalize)

        train_grouped = self._group_series(self.train_dir)
        for dim, items in train_grouped.items():
            stats = self._compute_stats([s for _, s in items])
            print(f"Train dim={dim}:", stats)

        test_grouped = self._group_series(self.test_dir)
        for dim, items in test_grouped.items():
            stats = self._compute_stats([s for _, s in items])
            print(f"Test dim={dim}:", stats)


class AnomalyLabels:
    def __init__(self, labels_path: str):
        self.labels = pd.read_csv(labels_path)
        self._validate()

    def _validate(self) -> None:
        if "chan_id" not in self.labels.columns:
            raise ValueError("Missing chan_id column")
        if "anomaly_sequences" not in self.labels.columns:
            raise ValueError("Missing anomaly_sequences column")

    def get_ranges(self, series_id: str) -> List[Tuple[int, int]]:
        row = self.labels[self.labels["chan_id"] == series_id]
        if row.empty:
            return []

        raw = row.iloc[0]["anomaly_sequences"]
        ranges = json.loads(raw)

        return [(int(start), int(end)) for start, end in ranges]

    def window_labels(
        self,
        series_id: str,
        window_starts: np.ndarray,
        window_size: int,
    ) -> np.ndarray:
        ranges = self.get_ranges(series_id)
        labels = np.zeros(len(window_starts), dtype=np.int32)

        for i, start in enumerate(window_starts):
            end = start + window_size
            for a_start, a_end in ranges:
                if not (end <= a_start or start >= a_end):
                    labels[i] = 1
                    break

        return labels
