"""Tests for the training pipeline.

The split and the baselines are where a training pipeline leaks, so they are
tested on features built by the production `build_features`. The full run
goes against a throwaway MLflow store and checks what a later reader relies
on: the frozen training set, the registered model and its alias.
"""

from __future__ import annotations

import h3
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from skyjam.common.schema import FORECAST_HORIZON_HOURS, LABEL_COLUMN, TARGET_COLUMN
from skyjam.features.compute import build_features, feature_columns
from skyjam.training import train
from skyjam.training.baselines import Climatology, persistence_prediction, persistence_score
from skyjam.training.evaluate import (
    best_f1_threshold,
    evaluate,
    nearest_region,
    rows_per_hour,
    slice_masks,
)
from skyjam.training.split import chronological_split

HORIZON = pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
EAST = h3.latlng_to_cell(59.4, 24.8, 2)  # Gulf of Finland
EAST_NEIGHBOUR = sorted(h3.grid_ring(EAST, 1))[0]
WEST = h3.latlng_to_cell(47.0, 8.3, 2)  # Switzerland


def make_features(days: int = 40, seed: int = 0) -> pd.DataFrame:
    """Features for three cells: jammed every afternoon, jammed at random, quiet."""
    rng = np.random.default_rng(seed)
    slots = pd.date_range("2026-09-01", periods=days * 24, freq="h", tz="UTC")
    afternoon = (slots.hour >= 10) & (slots.hour < 18)
    chance = {
        EAST: np.where(afternoon, 0.8, 0.05),
        EAST_NEIGHBOUR: np.full(len(slots), 0.3),
        WEST: np.full(len(slots), 0.01),
    }
    cells = []
    for cell, p in chance.items():
        degraded = rng.random(len(slots)) < p
        cells.append(
            pd.DataFrame(
                {
                    "h3_cell": cell,
                    "slot_start": slots,
                    "aircraft_count": 20,
                    "degraded_share": np.where(degraded, 0.6, 0.05),
                    "median_nic": np.where(degraded, 4, 8),
                    "p25_nic": np.where(degraded, 3, 7),
                    "mean_nac_p": 9.0,
                    "is_degraded": degraded.astype(int),
                }
            )
        )
    features = build_features(pd.concat(cells, ignore_index=True))
    features["feature_version"] = "test"
    features["feature_run_id"] = "features-test"
    return features


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return make_features()


class TestSplit:
    def test_parts_are_in_time_order_with_a_horizon_gap(self, features):
        split = chronological_split(features)

        # The newest training label is older than the first validation row,
        # and the newest validation label is older than the first test row.
        assert split.train["slot_start"].max() + HORIZON < split.val["slot_start"].min()
        assert split.val["slot_start"].max() + HORIZON < split.test["slot_start"].min()
        assert split.val["slot_start"].min() == split.val_start
        assert split.test["slot_start"].min() == split.test_start

    def test_no_row_is_used_twice_and_only_the_gap_is_dropped(self, features):
        split = chronological_split(features)
        used = pd.concat([split.train, split.val, split.test])

        assert not used.duplicated(["h3_cell", "slot_start"]).any()
        dropped = features.drop(used.index)
        gap_hours = dropped["slot_start"].nunique()
        assert gap_hours == 2 * FORECAST_HORIZON_HOURS
        assert len(split.train) > len(split.test) > 0 and len(split.val) > 0


class TestBaselines:
    def test_climatology_is_the_training_rate_of_that_cell_and_hour(self, features):
        split = chronological_split(features)
        scores = Climatology.fit(split.train).score(split.test)

        row = split.test.reset_index(drop=True).iloc[0]
        same = split.train[
            (split.train["h3_cell"] == row["h3_cell"])
            & (split.train["hour_utc"] == row["hour_utc"])
        ]
        assert scores[0] == pytest.approx(same[TARGET_COLUMN].mean())

    def test_climatology_ignores_rows_outside_training(self, features):
        split = chronological_split(features)
        flipped = split.test.assign(**{TARGET_COLUMN: 1 - split.test[TARGET_COLUMN]})

        np.testing.assert_array_equal(
            Climatology.fit(split.train).score(split.test),
            Climatology.fit(split.train).score(flipped),
        )

    def test_climatology_falls_back_to_cell_then_overall(self, features):
        train_rows = features[features["hour_utc"] < 12]
        climatology = Climatology.fit(train_rows)
        unseen_hour = features[(features["h3_cell"] == EAST) & (features["hour_utc"] == 15)]
        unseen_cell = unseen_hour.assign(h3_cell="not-a-training-cell")

        east_rate = train_rows.loc[train_rows["h3_cell"] == EAST, TARGET_COLUMN].mean()
        assert climatology.score(unseen_hour.head(1))[0] == pytest.approx(east_rate)
        assert climatology.score(unseen_cell.head(1))[0] == pytest.approx(climatology.overall)

    def test_persistence_never_predicts_an_onset(self, features):
        test_rows = chronological_split(features).test
        result = evaluate(
            test_rows,
            {"persistence": (persistence_score(test_rows), persistence_prediction(test_rows))},
        ).set_index("slice")

        assert result.loc["clean_now", "positives"] > 0
        assert result.loc["clean_now", "recall"] == 0.0


class TestEvaluate:
    def test_transitions_are_the_rows_whose_state_changes(self, features):
        masks = slice_masks(features)
        changes = features[LABEL_COLUMN] != features[TARGET_COLUMN]

        np.testing.assert_array_equal(masks["transitions"], changes.to_numpy())
        np.testing.assert_array_equal(masks["clean_now"] | masks["degraded_now"], masks["overall"])

    def test_slice_with_one_class_has_no_pr_auc_instead_of_failing(self, features):
        quiet = features[features["h3_cell"] == WEST]
        quiet = quiet.assign(**{TARGET_COLUMN: 0})
        result = evaluate(quiet, {"p": (persistence_score(quiet), persistence_prediction(quiet))})

        overall = result[result["slice"] == "overall"].iloc[0]
        assert np.isnan(overall["pr_auc"]) and np.isnan(overall["recall"])

    def test_cells_map_to_the_nearest_sampling_region(self):
        regions = nearest_region([EAST, WEST])

        assert regions.loc[EAST, "region"] == "gulf_of_finland"
        assert not regions.loc[EAST, "control"]
        assert regions.loc[WEST, "region"] == "alps_switzerland"
        assert regions.loc[WEST, "control"]

    def test_threshold_is_taken_where_f1_peaks(self):
        y = np.array([0, 0, 0, 1, 1])
        score = np.array([0.1, 0.2, 0.7, 0.8, 0.9])

        assert best_f1_threshold(y, score) == pytest.approx(0.8)

    def test_rows_per_hour_counts_every_row_once(self, features):
        split = chronological_split(features)
        table = rows_per_hour(split)

        assert len(table) == 24
        assert table["train_rows"].sum() == len(split.train)
        assert table["test_positives"].sum() == split.test[TARGET_COLUMN].sum()


class TestPromotionDecision:
    @pytest.mark.parametrize(
        ("model", "production", "register", "promote"),
        [
            (0.50, None, False, False),  # worse than climatology
            (0.60, None, False, False),  # a tie with a baseline is not a win
            (0.70, None, True, True),  # first model
            (0.70, 0.65, True, True),  # better than production
            (0.70, 0.70, True, True),  # as good as production: newer data wins
            (0.70, 0.75, True, False),  # production is still better
        ],
    )
    def test_gate(self, model, production, register, promote):
        decision = train.promotion_decision(
            model, {"persistence": 0.30, "climatology": 0.60}, production
        )

        assert decision[:2] == (register, promote)


class TestFreeze:
    def test_rows_of_two_feature_builds_are_refused(self, features):
        mixed = features.copy()
        mixed.loc[mixed.index[:10], "feature_run_id"] = "features-other"

        with pytest.raises(RuntimeError, match="one feature build"):
            train.freeze(mixed, build={})

    def test_row_order_of_the_read_does_not_matter(self, features):
        shuffled = features.sample(frac=1.0, random_state=1)

        pd.testing.assert_frame_equal(
            train.freeze(shuffled, build={}).frame, train.freeze(features, build={}).frame
        )

    def test_lineage_names_the_build_and_its_audit_row(self, features):
        snapshot = train.freeze(features, build={"built_at": "2026-12-03", "code_sha": "abc"})

        assert snapshot.lineage["feature_run_id"] == "features-test"
        assert snapshot.lineage["feature_run.code_sha"] == "abc"
        assert snapshot.lineage["training_rows"] == str(len(features))


@pytest.fixture
def tracking(tmp_path, monkeypatch) -> MlflowClient:
    """A throwaway MLflow tracking store and registry."""
    monkeypatch.chdir(tmp_path)  # artifacts default to ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    return MlflowClient()


class TestFullRun:
    def test_no_production_model_is_not_an_error(self, tracking, features):
        assert train.production_pr_auc(tracking, features) is None

        tracking.create_registered_model(train.MODEL_NAME)  # exists, but no alias yet
        assert train.production_pr_auc(tracking, features) is None

    def test_run_freezes_its_rows_and_serves_the_model_by_alias(
        self, tracking, features, monkeypatch, tmp_path
    ):
        # The gate itself is tested above; here it is forced open so the
        # registry path runs whatever the synthetic scores turn out to be.
        monkeypatch.setattr(train, "promotion_decision", lambda *_: (True, True, "forced"))
        snapshot = train.freeze(features, build={})

        first = train.run(snapshot, experiment="test")

        run = tracking.get_run(first.run_id)
        assert run.data.tags["feature_run_id"] == "features-test"
        assert run.data.tags["git_sha"]
        assert "test_overall_pr_auc_model" in run.data.metrics
        # E1: the logged Parquet is exactly the table the model was trained on.
        logged = mlflow.artifacts.download_artifacts(
            run_id=first.run_id,
            artifact_path="training_set/features-test.parquet",
            dst_path=str(tmp_path / "download"),
        )
        pd.testing.assert_frame_equal(pd.read_parquet(logged), snapshot.frame)

        version = tracking.get_model_version_by_alias(train.MODEL_NAME, train.PRODUCTION_ALIAS)
        assert str(version.version) == first.registered_version
        assert version.tags["feature_run_id"] == "features-test"
        served = mlflow.lightgbm.load_model(f"models:/{train.MODEL_NAME}@{train.PRODUCTION_ALIAS}")
        assert list(served.feature_name_) == feature_columns(features)

        # Same frozen rows, same code: the second run must score identically,
        # and it now finds a production model to compare against.
        second = train.run(snapshot, experiment="test")
        pd.testing.assert_frame_equal(first.metrics, second.metrics)
        metrics = tracking.get_run(second.run_id).data.metrics
        assert metrics["test_overall_pr_auc_production"] == pytest.approx(
            metrics["test_overall_pr_auc_model"]
        )

    def test_dry_run_leaves_the_registry_alone(self, tracking, features):
        result = train.run(train.freeze(features, build={}), experiment="test", register=False)

        assert result.registered_version is None and not result.promoted
        assert tracking.search_registered_models() == []
