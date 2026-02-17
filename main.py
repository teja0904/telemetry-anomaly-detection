import argparse
import logging
import sys
import os
import pandas as pd
import json

from train import train_and_score
from evaluate import RangeEvaluator, load_window_index, plot_model_comparison, plot_error_distribution, plot_time_series_example
from data import AnomalyLabels

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("Main")

def check_data_exists(data_dir: str):
    if not os.path.exists(data_dir):
        logger.error(f"Data directory '{data_dir}' not found.")
        logger.error("Please ensure you have unzipped the dataset into 'data/train' and 'data/test'.")
        sys.exit(1)
    
    train_dir = os.path.join(data_dir, "train")
    if not os.path.exists(train_dir) or not os.listdir(train_dir):
        logger.error(f"No training data found in {train_dir}")
        sys.exit(1)

def run_benchmark(args):
    logger.info("Starting benchmark...")
    
    models = ["pca", "lstm", "tcn"]
    dimensions = [55] # Focused on high-dim for the readme (add 25 if you want)
    normalizations = [False] # Based on your findings that raw data worked best
    aggregations = ["mean", "topk", "p95"]

    total_exps = len(models) * len(dimensions) * len(normalizations) * len(aggregations)
    curr = 0

    for model in models:
        for dim in dimensions:
            for norm in normalizations:
                for agg in aggregations:
                    curr += 1
                    logger.info(f"[{curr}/{total_exps}] Training {model} (dim={dim}, norm={norm}, agg={agg})")
                    try:
                        train_and_score(
                            model_name=model,
                            dimension=dim,
                            normalize=norm,
                            aggregation=agg,
                            data_dir=args.data_dir,
                            epochs=args.epochs,
                            window_size=128,
                            stride=16
                        )
                    except Exception as e:
                        logger.error(f"Failed run: {e}")

    logger.info("Benchmark training complete. Proceeding to evaluation...")
    run_evaluate(args)

def run_train_single(args):
    logger.info(f"Training single model: {args.model}")
    train_and_score(
        model_name=args.model,
        dimension=args.dim,
        normalize=args.normalize,
        aggregation=args.agg,
        data_dir=args.data_dir,
        epochs=args.epochs
    )
    logger.info("Training complete.")

def run_evaluate(args):
    logger.info("Evaluating results...")
    
    results_dir = "results"
    labels_path = os.path.join(args.data_dir, "labeled_anomalies.csv")
    
    if not os.path.exists(results_dir):
        logger.error("No results directory found. Run training first.")
        return

    evaluator = RangeEvaluator(
        labels_path=labels_path,
        window_size=128,
        threshold_quantile=0.95
    )

    rows = []
    # Evaluate every result JSON found
    for fname in os.listdir(results_dir):
        if not fname.endswith(".json") or fname == "summary.csv":
            continue

        try:
            with open(os.path.join(results_dir, fname)) as f:
                result = json.load(f)

            dim = result["dimension"]
            # Load window indices to map windows to timestamps
            window_index = load_window_index(args.data_dir, dim)
            
            f1 = evaluator.evaluate_experiment(result, window_index)
            
            rows.append({
                "model": result["model"],
                "dimension": dim,
                "normalize": result["normalize"],
                "aggregation": result["aggregation"],
                "range_f1": f1
            })
        except Exception as e:
            logger.warning(f"Could not evaluate {fname}: {e}")

    # Generate Summary CSV
    df = pd.DataFrame(rows)
    if df.empty:
        logger.warning("No valid results found to evaluate.")
        return

    df = df.sort_values("range_f1", ascending=False)
    summary_path = os.path.join(results_dir, "summary.csv")
    df.to_csv(summary_path, index=False)
    
    print("\nResults:")
    print(df.head(10))
    print()

    # Generate Plots
    logger.info("Generating assets...")
    labels = AnomalyLabels(labels_path)
    
    # 1. Bar Chart
    plot_model_comparison(df)
    
    # 2. Detailed plots for the Winner
    best_row = df.iloc[0]
    best_file = f"{best_row.model}_d{best_row.dimension}_norm{int(best_row.normalize)}_{best_row.aggregation}.json"
    
    try:
        with open(os.path.join(results_dir, best_file)) as f:
            best_result = json.load(f)
            
        window_index = load_window_index(args.data_dir, best_row.dimension)
        
        plot_error_distribution(
            scores=best_result["window_scores"],
            labels=labels,
            window_index=window_index,
            title=f"Error Distribution ({best_row.model})",
            fname="error_distribution.png"
        )
        
        # Plot top 3 series
        example_ids = list(best_result["window_scores"].keys())[:3]
        for sid in example_ids:
            plot_time_series_example(
                data_dir=args.data_dir,
                series_id=sid,
                window_scores=best_result["window_scores"],
                labels=labels
            )
            
        logger.info(f"Assets saved to {os.path.join(os.getcwd(), 'assets')}")
        
    except FileNotFoundError:
        logger.warning("Could not find best model result file for plotting.")

def main():
    parser = argparse.ArgumentParser(description="Service Health Anomaly Detection Pipeline")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Shared arguments
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument("--data_dir", type=str, default="data", help="Path to data directory")

    # Benchmark Command
    parser_bench = subparsers.add_parser("benchmark", parents=[parent_parser], help="Run full training and evaluation")
    parser_bench.add_argument("--epochs", type=int, default=20)

    # Train Single Command
    parser_train = subparsers.add_parser("train", parents=[parent_parser], help="Train a single configuration")
    parser_train.add_argument("--model", type=str, required=True, choices=["lstm", "tcn", "pca"])
    parser_train.add_argument("--dim", type=int, default=55)
    parser_train.add_argument("--normalize", action="store_true", help="Enable normalization")
    parser_train.add_argument("--agg", type=str, default="topk", choices=["mean", "topk", "p95"])
    parser_train.add_argument("--epochs", type=int, default=20)

    # Evaluate Command
    parser_eval = subparsers.add_parser("evaluate", parents=[parent_parser], help="Evaluate existing results in results/")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    check_data_exists(args.data_dir)

    if args.command == "benchmark":
        run_benchmark(args)
    elif args.command == "train":
        run_train_single(args)
    elif args.command == "evaluate":
        run_evaluate(args)

if __name__ == "__main__":
    main()