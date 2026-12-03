"""Inference pipeline: newest captured hour -> production model -> forecast file.

    skyjam-predict --out ui/src/data/forecasts.json

The features come from the same `aggregate_cells` and `build_features` that
build the training table, so training and serving cannot disagree about what
a feature means. Only the last days of raw data are read: no feature looks
further back than 169 hours.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import h3
import lightgbm as lgb
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sqlalchemy import text
from sqlalchemy.engine import Engine

from skyjam.common.schema import FORECAST_HORIZON_HOURS, LABEL_COLUMN
from skyjam.features.compute import build_features
from skyjam.training.evaluate import nearest_region
from skyjam.training.train import MODEL_NAME, PRODUCTION_ALIAS, design_matrix

logger = logging.getLogger(__name__)

# The longest look-back of any feature is the 168 h rolling mean, which ends
# one hour before the row: 169 hours. Eight days leave a margin.
HISTORY_HOURS = 8 * 24


def latest_features(cells: pd.DataFrame) -> pd.DataFrame:
    """Feature rows of the newest slot: one per cell that was observed in it.

    A cell without enough traffic in that hour gets no row and therefore no
    forecast. It is unknown, not quiet.
    """
    features = build_features(cells, labelled_only=False)
    return features[features["slot_start"] == features["slot_start"].max()].reset_index(drop=True)


def score(model: lgb.LGBMClassifier, features: pd.DataFrame) -> pd.DataFrame:
    """One forecast row per cell, with what the UI needs to draw it."""
    probability = model.predict_proba(design_matrix(features, list(model.feature_name_)))[:, 1]
    regions = nearest_region(features["h3_cell"])
    return pd.DataFrame(
        {
            "h3_cell": features["h3_cell"],
            "probability": probability,
            "degraded_now": features[LABEL_COLUMN].astype(bool),
            "degraded_share_now": features["degraded_share"],
            "aircraft_count": features["aircraft_count"].astype(int),
            "region": regions["region"].to_numpy(),
            "lat": features["cell_lat"],
            "lon": features["cell_lon"],
            # Corner points as (lat, lon), so the page needs no H3 library.
            "boundary": [h3.cell_to_boundary(cell) for cell in features["h3_cell"]],
        }
    )


def read_recent_cells(engine: Engine) -> pd.DataFrame:
    """Cell-hours of the last `HISTORY_HOURS` before the newest captured slot."""
    from skyjam.common.db import read_cell_hourly

    with engine.connect() as conn:
        newest = conn.execute(text("SELECT MAX(slot_start) FROM observations")).scalar()
    if newest is None:
        raise RuntimeError("no observations in the database; is the ingest service running?")
    return read_cell_hourly(
        engine, start=newest - timedelta(hours=HISTORY_HOURS), keep_thin=True
    )


def production_model() -> tuple[lgb.LGBMClassifier, dict[str, object]]:
    """The model behind the `production` alias and the facts shown next to it."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)
    run = client.get_run(version.run_id)
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@{PRODUCTION_ALIAS}")
    card = {
        "name": MODEL_NAME,
        "alias": PRODUCTION_ALIAS,
        "version": str(version.version),
        "run_id": version.run_id,
        "feature_run_id": version.tags.get("feature_run_id"),
        "feature_version": version.tags.get("feature_version"),
        "git_sha": version.tags.get("git_sha"),
        "trained_at": datetime.fromtimestamp(run.info.start_time / 1000, UTC).isoformat(),
        # The alert threshold was chosen on validation rows during training.
        "threshold": float(run.data.params["model_threshold"]),
        "test_pr_auc": {
            name: run.data.metrics.get(f"test_overall_pr_auc_{name}")
            for name in ("model", "persistence", "climatology")
        },
    }
    return model, card


def build_payload(forecasts: pd.DataFrame, slot: pd.Timestamp, card: dict[str, object]) -> dict:
    """The document the UI is built from."""
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "slot": slot.isoformat(),
        "target_slot": (slot + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)).isoformat(),
        "horizon_hours": FORECAST_HORIZON_HOURS,
        "model": card,
        "cells": json.loads(forecasts.to_json(orient="records")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the newest hour with the production model.")
    parser.add_argument("--out", required=True, help="path of the forecast JSON to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from skyjam.common.db import get_engine

    features = latest_features(read_recent_cells(get_engine()))
    model, card = production_model()
    forecasts = score(model, features)
    slot = features["slot_start"].iloc[0]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_payload(forecasts, slot, card)))
    logger.info(
        "slot %s: %d cells scored with %s v%s, %d at or above the threshold",
        slot,
        len(forecasts),
        MODEL_NAME,
        card["version"],
        int((forecasts["probability"] >= card["threshold"]).sum()),
    )


if __name__ == "__main__":
    main()
