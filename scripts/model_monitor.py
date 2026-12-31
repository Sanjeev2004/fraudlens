"""Import saved native model bundles and measure historical operation drift."""

import hashlib
import json
import math
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/mlops"


def drift(db, path):
    rows = db.execute(
        """
        SELECT split, operation, count(*) / sum(count(*)) over(partition by split)
        FROM read_parquet(?) WHERE split IN ('train','test') GROUP BY split, operation
    """,
        [str(path)],
    ).fetchall()
    train, test = [{k: p for s, k, p in rows if s == split} for split in ("train", "test")]
    if not train or not test:
        raise ValueError(f"Missing train or test in {path}")
    return math.fsum(abs(train.get(k, 0) - test.get(k, 0)) for k in train.keys() | test.keys()) / 2


def main():
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    from mlflow import MlflowClient

    OUT.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (OUT / "registry.db").as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    exp = client.get_experiment_by_name("FraudLens")
    eid = (
        exp.experiment_id if exp else client.create_experiment("FraudLens", (OUT / "runs").as_uri())
    )
    summary = {}
    with duckdb.connect(config={"threads": 1, "memory_limit": "450MB"}) as db:
        for name in ("banksim", "ieee_cis", "ibm_aml", "paysim"):
            tv = drift(db, ROOT / f"data/gold/{name}/features.parquet")
            model = "fraudlens_" + name
            if not client.search_registered_models(f"name = '{model}'"):
                client.create_registered_model(
                    model,
                    description="Native joblib bundles, require dataset-specific preprocessing.",
                )
            for kind in ("benchmark", "challenger"):
                folder = ROOT / f"artifacts/{name}_{kind}"
                report = folder / "results.json"
                bundle = folder / f"{kind}.joblib"
                scores = json.loads(report.read_bytes())["test"]
                with bundle.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                key = hashlib.sha256(
                    report.read_bytes() + f"{model}{kind}{digest}{tv}".encode()
                ).hexdigest()
                runs = client.search_runs(
                    [eid], f"tags.snapshot = '{key}' AND attributes.status = 'FINISHED'"
                )
                if runs:
                    rid = runs[0].info.run_id
                else:
                    rid = client.create_run(
                        eid, tags={"snapshot": key}, run_name=f"{name}-{kind}"
                    ).info.run_id
                    try:
                        for k, v in {"dataset": name, "variant": kind, "sha256": digest}.items():
                            client.log_param(rid, k, v)
                        for k in ("ap", "recall", "precision", "threshold"):
                            client.log_metric(rid, "test_" + k, float(scores[k]))
                        client.log_metric(rid, "operation_tv", tv)
                        for file in (report, bundle):
                            client.log_artifact(rid, str(file), "bundle")
                    except Exception:
                        client.set_terminated(rid, "FAILED")
                        raise
                    client.set_terminated(rid)
                versions = client.search_model_versions(f"name = '{model}' AND run_id = '{rid}'")
                version = (
                    versions[0]
                    if versions
                    else client.create_model_version(
                        model, client.get_run(rid).info.artifact_uri + "/bundle", rid
                    )
                )
                summary[f"{name}_{kind}"] = dict(
                    dataset=name,
                    variant=kind,
                    run=rid,
                    version=version.version,
                    operation_tv=tv,
                    **{k: scores[k] for k in ("ap", "recall", "precision")},
                )
                print(name, kind, version.version, round(tv, 4), flush=True)
    tmp = OUT / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
