import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple


from data import AnomalyLabels

ASSETS_DIR = "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)


class RangeEvaluator:
    def __init__(
        self,
        labels_path: str,
        window_size: int,
        threshold_quantile: float = 0.95,
    ):
        self.labels = AnomalyLabels(labels_path)
        self.window_size = window_size
        self.threshold_quantile = threshold_quantile

    def _window_labels(
        self,
        series_id: str,
        window_starts: np.ndarray,
    ) -> np.ndarray:
        return self.labels.window_labels(
            series_id,
            window_starts,
            self.window_size,
        )

    def range_f1(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        threshold = np.quantile(scores, self.threshold_quantile)
        preds = (scores >= threshold).astype(int)

        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()

        if tp == 0:
            return 0.0

        precision = tp / (tp + fp)
        recall = tp / (tp + fn)

        return 2 * precision * recall / (precision + recall)

    def evaluate_experiment(
        self,
        result: dict,
        window_index: dict,
    ) -> float:
        f1s = []

        for sid, window_scores in result["window_scores"].items():
            if sid not in window_index:
                continue

            window_starts = window_index[sid]["window_starts"]
            window_scores = np.asarray(window_scores)
            labels = self._window_labels(sid, window_starts)

            if len(window_scores) != len(labels):
                continue

            f1 = self.range_f1(window_scores, labels)
            f1s.append(f1)

        if not f1s:
            return 0.0

        return float(np.mean(f1s))


def load_window_index(data_dir: str, dim: int):
    from data import TimeSeriesDataset

    dataset = TimeSeriesDataset(data_dir=data_dir)
    test_data = dataset.prepare_test_data()[dim]

    index = {}
    for rec in test_data:
        index[rec["series_id"]] = {
            "window_starts": rec["window_starts"],
        }
    return index


def plot_model_comparison(df: pd.DataFrame) -> None:
    best = (
        df.groupby(["model", "normalize", "aggregation"])
        .range_f1.mean()
        .reset_index()
        .sort_values("range_f1", ascending=False)
    )

    top = best.head(6)

    labels = [
        f"{r.model}\n(norm={r.normalize}, {r.aggregation})"
        for r in top.itertuples()
    ]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, top.range_f1.values)
    plt.ylabel("Range-based F1")
    plt.title("Top performing configurations")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "model_comparison.png"))
    plt.close()


def plot_error_distribution(
    scores: Dict[str, list],
    labels: AnomalyLabels,
    window_index: dict,
    title: str,
    fname: str,
):
    normal = []
    anomalous = []

    for sid, window_scores in scores.items():
        if sid not in window_index:
            continue

        starts = window_index[sid]["window_starts"]
        window_scores = np.asarray(window_scores)
        y = labels.window_labels(sid, starts, window_size=128)

        if len(window_scores) != len(y):
            continue

        normal.extend(window_scores[y == 0])
        anomalous.extend(window_scores[y == 1])

    all_scores = normal + anomalous
    if not all_scores:
        return

    clip_val = np.percentile(all_scores, 99)
    normal = np.clip(normal, None, clip_val)
    anomalous = np.clip(anomalous, None, clip_val)

    plt.figure(figsize=(8, 5))
    plt.hist(normal, bins=50, histtype="step", linewidth=2, label="normal", density=True)
    plt.hist(anomalous, bins=50, histtype="step", linewidth=2, label="anomalous", density=True)
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Density")
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, fname), dpi=150)
    plt.close()


def plot_time_series_example(
    data_dir: str,
    series_id: str,
    window_scores: Dict[str, list],
    labels: AnomalyLabels,
):
    path_train = os.path.join(data_dir, "test", f"{series_id}.npy")
    if not os.path.exists(path_train):
        return

    series = np.load(path_train)
    signal = series[:, 0]

    t = np.arange(len(signal))
    anomaly_ranges = labels.get_ranges(series_id)

    plt.figure(figsize=(14, 4))
    plt.plot(t, signal, label="signal", linewidth=1)

    for start, end in anomaly_ranges:
        plt.axvspan(start, end, color="red", alpha=0.2)

    window_scores = window_scores.get(series_id)
    if window_scores is None:
        return

    window_scores = np.asarray(window_scores)

    plt.title(f"Series {series_id}")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f"timeseries_{series_id}.png"))
    plt.close()


if __name__ == "__main__":
    results_dir = "results"
    labels_path = "data/labeled_anomalies.csv"

    evaluator = RangeEvaluator(
        labels_path=labels_path,
        window_size=128,
    )

    rows = []

    for fname in os.listdir(results_dir):
        if not fname.endswith(".json"):
            continue
        if fname == "all_results.json":
            continue

        with open(os.path.join(results_dir, fname)) as f:
            result = json.load(f)

        dim = result["dimension"]
        window_index = load_window_index("data", dim)

        f1 = evaluator.evaluate_experiment(result, window_index)

        rows.append(
            {
                "model": result["model"],
                "dimension": dim,
                "normalize": result["normalize"],
                "aggregation": result["aggregation"],
                "range_f1": f1,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("range_f1", ascending=False)

    print("\nResults:")
    print(df.head(10))
    print()
    df.to_csv("results/summary.csv", index=False)

    # Generate plots
    labels_obj = AnomalyLabels(labels_path)
    plot_model_comparison(df)

    best_row = df.iloc[0]
    best_file = (
        f"{best_row.model}_d{best_row.dimension}_"
        f"norm{int(best_row.normalize)}_"
        f"{best_row.aggregation}.json"
    )

    try:
        with open(os.path.join(results_dir, best_file)) as f:
            best_result = json.load(f)

        window_index = load_window_index("data", best_row.dimension)

        plot_error_distribution(
            scores=best_result["window_scores"],
            labels=labels_obj,
            window_index=window_index,
            title="Error distribution (best model)",
            fname="error_distribution.png",
        )

        example_ids = list(best_result["window_scores"].keys())[:3]
        for sid in example_ids:
            plot_time_series_example(
                data_dir="data",
                series_id=sid,
                window_scores=best_result["window_scores"],
                labels=labels_obj,
            )
    except FileNotFoundError:
        print(f"Could not find {best_file} for plotting.")
