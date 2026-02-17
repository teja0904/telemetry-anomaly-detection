import os
import json
import numpy as np
from typing import Dict, List

from data import TimeSeriesDataset
from model import ModelFactory, WindowAggregator, PCABaseline

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_and_score(
    model_name: str,
    dimension: int,
    normalize: bool,
    aggregation: str,
    data_dir: str = "data",
    window_size: int = 128,
    stride: int = 16,
    epochs: int = 20,
):
    dataset = TimeSeriesDataset(
        data_dir=data_dir,
        window_size=window_size,
        stride=stride,
        normalize=normalize,
    )

    train_data = dataset.prepare_training_data()
    test_data = dataset.prepare_test_data()

    factory = ModelFactory(seed=42)
    aggregator = WindowAggregator(strategy=aggregation, top_k=0.05)

    if model_name == "tcn":
        model = factory.create(
            name="tcn",
            input_dim=dimension,
            loss="huber",
        )
    else:
        model = factory.create(
            name=model_name,
            input_dim=dimension,
        )

    valid_windows = []
    for windows in train_data[dimension].values():
        if isinstance(windows, np.ndarray) and windows.ndim == 3 and windows.shape[0] > 0:
            valid_windows.append(windows)

    if not valid_windows:
        raise RuntimeError(f"No valid training windows for dim={dimension}")

    X_train = np.concatenate(valid_windows, axis=0)

    print(
        f"[train] model={model_name} dim={dimension} "
        f"samples={X_train.shape[0]}"
    )

    if isinstance(model, PCABaseline):
        model.fit(X_train)
    else:
        model.fit(X_train, epochs=epochs)

    window_scores: Dict[str, List[float]] = {}
    series_scores: Dict[str, float] = {}

    for rec in test_data[dimension]:
        sid = rec["series_id"]
        windows = rec["windows"]

        if not isinstance(windows, np.ndarray) or windows.ndim != 3 or windows.shape[0] == 0:
            continue

        scores = model.score_windows(windows)
        window_scores[sid] = scores.tolist()
        series_scores[sid] = aggregator.aggregate(scores)

    result = {
        "model": model_name,
        "dimension": dimension,
        "normalize": normalize,
        "aggregation": aggregation,
        "window_size": window_size,
        "stride": stride,
        "window_scores": window_scores,
        "scores": series_scores,
    }

    fname = f"{model_name}_d{dimension}_norm{int(normalize)}_{aggregation}.json"
    with open(os.path.join(RESULTS_DIR, fname), "w") as f:
        json.dump(result, f, indent=2)

    print(f"[saved] {fname}")


if __name__ == "__main__":
    models = ["pca", "lstm", "tcn"]
    dimensions = [25, 55]
    normalizations = [False, True]
    aggregations = ["mean", "topk", "p95"]

    for model in models:
        for dim in dimensions:
            for norm in normalizations:
                for agg in aggregations:
                    print(
                        f"\nRunning {model} | dim={dim} | normalize={norm} | agg={agg}"
                    )
                    train_and_score(
                        model_name=model,
                        dimension=dim,
                        normalize=norm,
                        aggregation=agg,
                        window_size=128,
                        stride=16,
                        epochs=20,
                    )
