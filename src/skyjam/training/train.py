"""Training pipeline: frozen features -> LightGBM vs. two baselines -> MLflow.

    skyjam-train                                  # current feature store build
    skyjam-train --max-slot 2026-11-30T00:00Z     # cut the history
    skyjam-train --features-parquet set.parquet --no-register   # replay

One run does five things in order:

1. reads one build of the feature store and freezes it (the exact rows are
   uploaded to MLflow together with the build id and the commit),
2. splits it by time,
3. trains one LightGBM model with a fixed seed,
4. scores model, persistence and climatology on the untouched test part,
5. registers the model if it beats both baselines, and moves the
   `production` alias if it is also at least as good as the model that
   currently holds it.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score

from skyjam.common.schema import (
    CELL_DEGRADED_SHARE_THRESHOLD,
    FORECAST_HORIZON_HOURS,
    H3_RESOLUTION,
    MIN_AIRCRAFT_PER_CELL,
    MIN_ALTITUDE_FT,
    NIC_DEGRADED_THRESHOLD,
    TARGET_COLUMN,
)
from skyjam.common.version import code_sha
from skyjam.features.compute import feature_columns
from skyjam.training.baselines import Climatology, persistence_prediction, persistence_score
from skyjam.training.evaluate import best_f1_threshold, evaluate, rows_per_hour
from skyjam.training.split import TRAIN_FRACTION, VALIDATION_FRACTION, Split, chronological_split

logger = logging.getLogger(__name__)

MODEL_NAME = "skyjam"
PRODUCTION_ALIAS = "production"
DEFAULT_EXPERIMENT = "skyjam"

# One small model, as agreed for MS3: the point is the chain, not the tuning.
# Seed, deterministic mode and a fixed thread count make a rerun on the same
# frozen rows give the same trees.
LGBM_PARAMS: dict[str, object] = {
    "objective": "binary",
    "metric": "average_precision",
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 2,
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 100

# Slices shown first in the run summary; the regions follow in a second table.
HEADLINE_SLICES = ("overall", "transitions", "clean_now", "afternoon", "other_hours")


@dataclass(frozen=True)
class Snapshot:
    """The frozen training set and where it came from."""

    frame: pd.DataFrame
    #: Logged as MLflow tags, so a model can be traced to its rows and code.
    lineage: dict[str, str]


@dataclass(frozen=True)
class TrainingResult:
    run_id: str
    metrics: pd.DataFrame
    registered_version: str | None
    promoted: bool
    reason: str
    summary: str


def freeze(frame: pd.DataFrame, build: dict[str, object]) -> Snapshot:
    """Pin a feature frame to the one build it came from.

    `build` is the `feature_runs` row of that build (empty when replaying a
    Parquet file). Rows are put in a fixed order because a SELECT without
    ORDER BY returns them in any order, and the row order changes the model.
    """
    run_ids = frame["feature_run_id"].unique()
    if len(run_ids) != 1:
        raise RuntimeError(f"expected rows of one feature build, got {sorted(run_ids)}")
    frame = frame.sort_values(["slot_start", "h3_cell"], ignore_index=True)
    lineage = {
        "feature_run_id": str(run_ids[0]),
        "feature_version": str(frame["feature_version"].iloc[0]),
        "training_first_slot": frame["slot_start"].min().isoformat(),
        "training_last_slot": frame["slot_start"].max().isoformat(),
        "training_rows": str(len(frame)),
        "git_sha": code_sha(),
    }
    lineage |= {f"feature_run.{key}": str(value) for key, value in build.items()}
    return Snapshot(frame=frame, lineage=lineage)


def load_snapshot(features_parquet: str | None, max_slot: datetime | None) -> Snapshot:
    """Read the training set from the feature store, or replay a logged one."""
    if features_parquet:
        frame = pd.read_parquet(features_parquet)
        frame["slot_start"] = pd.to_datetime(frame["slot_start"], utc=True)
        if max_slot is not None:
            frame = frame[frame["slot_start"] <= max_slot]
        return freeze(frame, build={})

    # Imported here so the module stays importable without a database driver
    # being configured, as in features/compute.py.
    from skyjam.common.db import get_engine, read_feature_run, read_features

    engine = get_engine()
    frame = read_features(engine, max_slot=max_slot)
    if frame.empty:
        raise RuntimeError("the feature store is empty; has the features cron run?")
    return freeze(frame, build=read_feature_run(engine, str(frame["feature_run_id"].iloc[0])))


def design_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Model input: the shared feature columns as floats, missing values kept."""
    return frame[columns].astype("float64")


def fit_model(split: Split, columns: list[str]) -> lgb.LGBMClassifier:
    """Train on the training part; the validation part only stops the boosting."""
    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        design_matrix(split.train, columns),
        split.train[TARGET_COLUMN],
        eval_X=design_matrix(split.val, columns),
        eval_y=split.val[TARGET_COLUMN],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def production_pr_auc(client: MlflowClient, test: pd.DataFrame) -> float | None:
    """PR-AUC of the current production model on these test rows.

    None when there is no production model yet, or when it needs features
    that this build no longer has. Its training data is older than the test
    part, so it has not seen these rows either.
    """
    try:
        client.get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)
    except MlflowException as exc:
        if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise
    champion = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@{PRODUCTION_ALIAS}")
    columns = list(champion.feature_name_)
    if not set(columns) <= set(test.columns):
        return None
    score = champion.predict_proba(design_matrix(test, columns))[:, 1]
    return float(average_precision_score(test[TARGET_COLUMN], score))


def promotion_decision(
    model_pr_auc: float,
    baseline_pr_auc: dict[str, float],
    production: float | None,
) -> tuple[bool, bool, str]:
    """Return (register, promote, reason) from test PR-AUC values."""
    not_beaten = [name for name, value in baseline_pr_auc.items() if not model_pr_auc > value]
    if not_beaten:
        return False, False, f"not registered: does not beat {' and '.join(not_beaten)}"
    if production is not None and model_pr_auc < production:
        return (
            True,
            False,
            f"registered, not promoted: the production model scores {production:.3f} "
            "on the same test rows",
        )
    if production is None:
        return True, True, "promoted: beats both baselines, no comparable production model"
    return True, True, f"promoted: beats both baselines and production ({production:.3f})"


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: object) -> str:
        if isinstance(value, float):
            return "n/a" if np.isnan(value) else f"{value:.3f}"
        return str(value)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + " --- |" * len(frame.columns)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def _summary(
    snapshot: Snapshot, split: Split, metrics: pd.DataFrame, reason: str, run_id: str
) -> str:
    is_headline = metrics["slice"].isin(HEADLINE_SLICES)
    lineage = pd.DataFrame(sorted(snapshot.lineage.items()), columns=["key", "value"])
    named = {"train": split.train, "validation": split.val, "test": split.test}
    parts = pd.DataFrame(
        {
            "part": list(named),
            "rows": [len(p) for p in named.values()],
            "positives": [int(p[TARGET_COLUMN].sum()) for p in named.values()],
            "first slot": [str(p["slot_start"].min()) for p in named.values()],
            "last slot": [str(p["slot_start"].max()) for p in named.values()],
        }
    )
    return "\n\n".join(
        [
            f"## skyjam training run `{run_id}`",
            f"**Decision:** {reason}",
            "### Test metrics",
            _markdown_table(metrics[is_headline]),
            "### Test metrics by region",
            _markdown_table(metrics[~is_headline]),
            "### Labelled rows per UTC hour of the day",
            _markdown_table(rows_per_hour(split)),
            "### Split",
            _markdown_table(parts),
            "### Training set lineage",
            _markdown_table(lineage),
        ]
    )


def run(
    snapshot: Snapshot, experiment: str = DEFAULT_EXPERIMENT, register: bool = True
) -> TrainingResult:
    """Train, evaluate, track and (if it earns it) register one model."""
    frame = snapshot.frame
    columns = feature_columns(frame)
    split = chronological_split(frame)
    logger.info(
        "split: %d train, %d validation, %d test rows",
        len(split.train), len(split.val), len(split.test),
    )

    model = fit_model(split, columns)
    climatology = Climatology.fit(split.train)

    def model_score(part: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(design_matrix(part, columns))[:, 1]

    # Thresholds for the hard predictions come from validation, never test.
    val_y = split.val[TARGET_COLUMN].to_numpy(dtype=int)
    model_threshold = best_f1_threshold(val_y, model_score(split.val))
    climatology_threshold = best_f1_threshold(val_y, climatology.score(split.val))

    test = split.test
    test_model = model_score(test)
    test_climatology = climatology.score(test)
    metrics = evaluate(
        test,
        {
            "model": (test_model, (test_model >= model_threshold).astype(int)),
            "persistence": (persistence_score(test), persistence_prediction(test)),
            "climatology": (
                test_climatology,
                (test_climatology >= climatology_threshold).astype(int),
            ),
        },
    )
    overall = metrics[metrics["slice"] == "overall"].set_index("predictor")["pr_auc"]

    mlflow.set_experiment(experiment)
    client = MlflowClient()
    with mlflow.start_run(run_name=f"train-{snapshot.lineage['feature_run_id']}") as active:
        run_id = active.info.run_id
        production = production_pr_auc(client, test) if register else None
        do_register, promote, reason = promotion_decision(
            float(overall["model"]),
            {"persistence": float(overall["persistence"]),
             "climatology": float(overall["climatology"])},
            production,
        )
        if not register:
            do_register, promote = False, False
            reason = f"dry run (--no-register); would be: {reason}"

        mlflow.set_tags(
            snapshot.lineage
            | {
                "trigger": os.environ.get("GITHUB_EVENT_NAME", "local"),
                "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
                "decision": reason,
            }
        )
        mlflow.log_params(
            LGBM_PARAMS
            | {
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                "best_iteration": model.best_iteration_,
                "n_features": len(columns),
                "train_fraction": TRAIN_FRACTION,
                "validation_fraction": VALIDATION_FRACTION,
                "val_start": split.val_start.isoformat(),
                "test_start": split.test_start.isoformat(),
                "model_threshold": model_threshold,
                "climatology_threshold": climatology_threshold,
                # Label semantics from schema.py, so a run records what
                # "degraded" meant when it was trained.
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "h3_resolution": H3_RESOLUTION,
                "nic_degraded_threshold": NIC_DEGRADED_THRESHOLD,
                "min_altitude_ft": MIN_ALTITUDE_FT,
                "min_aircraft_per_cell": MIN_AIRCRAFT_PER_CELL,
                "cell_degraded_share_threshold": CELL_DEGRADED_SHARE_THRESHOLD,
            }
        )
        # The model is logged before the metrics. MLflow 3 attaches a run's
        # metrics to its logged model; logging the model last makes the client
        # send every metric a second time, which the 3.3 server rejects as
        # duplicate rows.
        sample = design_matrix(test.head(5), columns)
        info = mlflow.lightgbm.log_model(
            model, name="model", signature=infer_signature(sample, model_score(test.head(5)))
        )
        flat = {
            f"test_{row.slice}_{metric}_{row.predictor}": getattr(row, metric)
            for row in metrics.itertuples(index=False)
            for metric in ("pr_auc", "recall", "precision")
            if not np.isnan(getattr(row, metric))
        }
        flat["val_pr_auc_model"] = float(model.best_score_["valid_0"]["average_precision"])
        if production is not None:
            flat["test_overall_pr_auc_production"] = production
        mlflow.log_metrics(flat)

        summary = _summary(snapshot, split, metrics, reason, run_id)
        importance = pd.DataFrame(
            {"feature": columns, "gain": model.booster_.feature_importance("gain")}
        ).sort_values("gain", ascending=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # E1: the exact rows this model saw, keyed by the feature build.
            training_set = out / f"{snapshot.lineage['feature_run_id']}.parquet"
            frame.to_parquet(training_set, index=False)
            mlflow.set_tag(
                "training_set_sha256", hashlib.sha256(training_set.read_bytes()).hexdigest()
            )
            mlflow.log_artifact(str(training_set), artifact_path="training_set")
            metrics.to_csv(out / "test_metrics.csv", index=False)
            rows_per_hour(split).to_csv(out / "rows_per_hour.csv", index=False)
            importance.to_csv(out / "feature_importance.csv", index=False)
            (out / "summary.md").write_text(summary)
            for name in ("test_metrics.csv", "rows_per_hour.csv", "feature_importance.csv",
                         "summary.md"):
                mlflow.log_artifact(str(out / name), artifact_path="evaluation")

        version = None
        if do_register:
            registered = mlflow.register_model(info.model_uri, MODEL_NAME)
            version = str(registered.version)
            for key in ("feature_run_id", "feature_version", "git_sha"):
                client.set_model_version_tag(MODEL_NAME, version, key, snapshot.lineage[key])
            client.set_model_version_tag(
                MODEL_NAME, version, "test_pr_auc", f"{float(overall['model']):.4f}"
            )
            if promote:
                client.set_registered_model_alias(MODEL_NAME, PRODUCTION_ALIAS, version)
        mlflow.set_tag("registered_version", version or "")

    logger.info("run %s: %s", run_id, reason)
    return TrainingResult(
        run_id=run_id,
        metrics=metrics,
        registered_version=version,
        promoted=promote,
        reason=reason,
        summary=summary,
    )


def feature_build_history(shown: int = 12) -> str:
    """Excerpt of `feature_runs` as Markdown.

    Railway has no public cron history (MS2 review E2). Printing the newest
    builds into every training run shows on the public Actions page that the
    hourly feature cron is running, and with which commit.
    """
    from skyjam.common.db import get_engine, read_feature_runs

    runs = read_feature_runs(get_engine(), limit=168)
    week_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=168)
    recent = int((pd.to_datetime(runs["built_at"], utc=True) > week_ago).sum())
    columns = ["run_id", "status", "last_slot", "raw_last_slot", "labelled_rows",
               "feature_version", "code_sha"]
    return "\n\n".join(
        [
            "### Feature store builds",
            f"{recent} builds in the last 168 hours (one per hour is expected). "
            f"Newest {shown}:",
            _markdown_table(runs[columns].head(shown).astype(str)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate and register the model.")
    parser.add_argument(
        "--max-slot",
        type=datetime.fromisoformat,
        help="newest slot_start to train on (ISO 8601, inclusive); default: all",
    )
    parser.add_argument(
        "--features-parquet",
        help="replay a training set logged by an earlier run instead of reading the store",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="track the run but leave the model registry untouched",
    )
    parser.add_argument(
        "--experiment",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    snapshot = load_snapshot(args.features_parquet, args.max_slot)
    result = run(snapshot, experiment=args.experiment, register=not args.no_register)
    summary = result.summary
    if not args.features_parquet:
        summary += "\n\n" + feature_build_history()
    print(summary)
    # GitHub Actions shows this file on the run page, which makes the result
    # of every scheduled retrain readable without access to MLflow.
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as handle:
            handle.write(summary + "\n")


if __name__ == "__main__":
    main()
