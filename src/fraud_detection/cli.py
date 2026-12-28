"""Command-line entry points; training imports are lazy for inference deployments."""

import argparse
import shutil
from pathlib import Path


def download_dataset(destination: str, dataset: str = "ulb") -> Path:
    import kagglehub

    target = Path(destination)
    if dataset == "ieee":
        if target.exists() and any(target.iterdir()):
            raise ValueError("Destination directory is not empty; refusing to overwrite IEEE-CIS data.")
        try:
            directory = Path(kagglehub.competition_download("ieee-fraud-detection"))
        except Exception as exc:
            raise RuntimeError(
                "Could not download IEEE-CIS dataset. Ensure Kaggle credentials are configured "
                "and competition rules are accepted at "
                "https://www.kaggle.com/competitions/ieee-fraud-detection/rules"
            ) from exc
        target.mkdir(parents=True, exist_ok=True)
        copied = False
        for name in ("train_transaction.csv", "train_identity.csv",
                     "test_transaction.csv", "test_identity.csv"):
            source = directory / name
            if source.is_file():
                shutil.copyfile(source, target / name)
                copied = True
        if not copied:
            raise FileNotFoundError("IEEE-CIS download did not contain expected CSV files.")
        return target.resolve()

    if target.exists():
        raise ValueError("Destination already exists; refusing to overwrite the dataset.")
    directory = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
    source = directory / "creditcard.csv"
    if not source.is_file():
        raise FileNotFoundError("Kaggle download did not contain creditcard.csv.")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target.resolve()


def main():
    parser = argparse.ArgumentParser(description="Credit card fraud detection benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download ULB or IEEE-CIS Kaggle dataset")
    download.add_argument("--dataset", choices=["ulb", "ieee"], default="ulb")
    download.add_argument("--output", default=None)
    training = commands.add_parser("train", help="Fast staged training (default) or full grid search")
    training.add_argument("--dataset", choices=["ulb", "ieee"], default="ulb")
    training.add_argument("--data", default=None)
    training.add_argument("--identity", default=None,
                          help="Optional IEEE-CIS train_identity.csv/.parquet path")
    training.add_argument("--output", default="artifacts")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--jobs", type=int, default=2)
    training.add_argument("--min-precision", type=float, default=0.80)
    training.add_argument("--quick", action="store_true", help="Use fewer trees, not fewer data rows")
    training.add_argument("--mode", choices=["fast", "grid"], default="fast")
    training.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    training.add_argument("--models", nargs="+", default=None,
                          choices=["logistic_regression", "xgboost", "lightgbm"])
    training.add_argument("--max-trees", type=int, default=300)
    training.add_argument("--patience", type=int, default=30)
    training.add_argument("--split", choices=["time", "stratified"], default="time",
                          help="IEEE-CIS split strategy (default: chronological 'time')")
    training.add_argument("--sample-rows", type=int, default=None,
                          help="Optional most-recent row window for fast IEEE-CIS experiments")
    training.add_argument("--calibrate", action="store_true",
                          help="Apply Platt probability calibration on IEEE-CIS stopping slice")
    training.add_argument("--fp-cost", type=float, default=10.0,
                          help="Estimated manual review cost per false positive ($)")
    training.add_argument("--resume", action="store_true")
    predict = commands.add_parser("predict", help="Score a CSV in bounded-memory chunks")
    predict.add_argument("--model", default="artifacts/model.joblib")
    predict.add_argument("--data", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--chunk-size", type=int, default=10_000)
    args = parser.parse_args()
    if args.command == "download":
        output = args.output or ("data/ieee-fraud-detection" if args.dataset == "ieee" else "data/creditcard.csv")
        print(download_dataset(output, dataset=args.dataset))
    elif args.command == "train":
        data = args.data or ("data/ieee-fraud-detection" if args.dataset == "ieee" else "data/creditcard.csv")
        if args.dataset == "ieee":
            if args.mode == "grid":
                parser.error("Grid mode is only supported for --dataset ulb.")
            from fraud_detection.fast_training import FAST_MODELS
            from fraud_detection.ieee import train_ieee_fast
            train_ieee_fast(
                data, args.output, identity=args.identity, seed=args.seed, jobs=args.jobs,
                min_precision=args.min_precision, device=args.device,
                models=args.models or FAST_MODELS,
                max_trees=40 if args.quick else args.max_trees,
                patience=args.patience, split_strategy=args.split,
                sample_rows=args.sample_rows, calibrate=args.calibrate,
                fp_cost=args.fp_cost, resume=args.resume,
            )
        elif args.mode == "grid":
            if args.device != "cpu" or args.models or args.resume:
                parser.error("Grid mode is CPU-only and does not support --models or --resume.")
            from fraud_detection.training import train
            train(data, args.output, args.seed, args.jobs, args.quick, args.min_precision)
        else:
            from fraud_detection.fast_training import FAST_MODELS, train_fast
            train_fast(data, args.output, seed=args.seed, jobs=args.jobs,
                       min_precision=args.min_precision, device=args.device,
                       models=args.models or FAST_MODELS,
                       max_trees=40 if args.quick else args.max_trees,
                       patience=args.patience, resume=args.resume)
    else:
        from fraud_detection.prediction import predict_csv
        count = predict_csv(args.model, args.data, args.output, args.chunk_size)
        print(f"Scored {count} transactions into {args.output}")


if __name__ == "__main__":
    main()
