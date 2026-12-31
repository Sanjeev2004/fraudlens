"""Create a private Linux demo bundle. Does not provision hosts or publish files."""

import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def compose():
    cfg = yaml.safe_load((ROOT / "compose.wallet.yml").read_text())
    cfg.pop("name")
    services = cfg["services"]
    services["wallet"]["image"] = "fraudlens-wallet:portfolio"
    services["gateway"].update(
        image="fraudlens-wallet:portfolio",
        ports=["127.0.0.1:${WALLET_PORT:?choose a loopback port}:8000"],
    )
    services["scoring"] = {
        "image": "fraudlens-wallet:portfolio",
        "pull_policy": "never",
        "ports": ["127.0.0.1:${SCORE_PORT:?choose a loopback port}:8000"],
        "volumes": ["./artifacts/ieee_live:/models:ro"],
        "environment": {"FRAUD_MODEL_PATH": "/models/model.joblib", "OMP_NUM_THREADS": "1"},
    }
    for service in services.values():
        service["logging"] = {"driver": "json-file", "options": {"max-size": "8m", "max-file": "2"}}
    return yaml.safe_dump(cfg, sort_keys=False)


def build():
    out = ROOT / "artifacts/release"
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "compose.yaml": compose().encode(),
        "README.md": b"# FraudLens synthetic wallet demonstration\n",
    }
    names = [
        ".dockerignore",
        "Dockerfile",
        "pyproject.toml",
        "LICENSE",
        "scripts/wallet_secrets.py",
        "config/decision_policy.json",
        "artifacts/banksim_challenger/challenger.joblib",
        "artifacts/banksim_challenger/results.json",
        "artifacts/ieee_live/model.joblib",
        "docs/portfolio.md",
        "deploy/Caddyfile.example",
    ]
    src = ROOT / "src/fraud_detection"
    for pattern in (
        "*.py",
        "*.html",
        "history.lua",
        "candidate.json",
        "aml_benchmark.json",
        "migrations/*.sql",
    ):
        names.extend(p.relative_to(ROOT).as_posix() for p in sorted(src.glob(pattern)))
    for name in names:
        files[name] = (ROOT / name).read_bytes()
    digest = hashlib.sha256(files["artifacts/banksim_challenger/challenger.joblib"]).hexdigest()
    if digest != json.loads(files["src/fraud_detection/candidate.json"])["sha256"]:
        raise ValueError("Regenerate the compact model manifest before bundling")
    name = "artifacts/ieee_live/report.json"
    report = json.loads((ROOT / name).read_bytes())
    fields = (
        "version",
        "selected_model",
        "dataset_type",
        "dataset",
        "splits",
        "split_strategy",
        "feature_importance",
        "calibration",
        "all_legitimate_baseline",
        "cost_optimal_threshold",
        "test",
        "validation",
        "mode",
        "selection_metric",
        "calibrated",
        "threshold_policy",
        "minimum_validation_precision",
    )
    files[name] = json.dumps({k: report[k] for k in fields if k in report}).encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(value).hexdigest()}  {path}\n" for path, value in sorted(files.items())
    ).encode()
    target = out / "fraudlens-portfolio.tar.gz"
    with tarfile.open(target.with_suffix(".tmp"), "w:gz") as archive:
        for path, value in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(value)
            archive.addfile(info, BytesIO(value))
    target.with_suffix(".tmp").replace(target)
    print(target, len(files), "files")


if __name__ == "__main__":
    build()
