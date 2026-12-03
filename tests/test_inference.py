"""Tests for the inference path.

The risk here is training-serving skew: inference reads only the last days of
raw data and keeps rows without a label, and both must leave the feature
values exactly as training saw them.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from skyjam.common.schema import FORECAST_HORIZON_HOURS, TARGET_COLUMN
from skyjam.features.compute import build_features, feature_columns
from skyjam.inference.predict import HISTORY_HOURS, build_payload, latest_features, score
from skyjam.training.train import design_matrix
from test_training import EAST, EAST_NEIGHBOUR, WEST


def make_cells(days: int = 20, seed: int = 3) -> pd.DataFrame:
    """Cell-hours for three cells with a random on/off pattern."""
    rng = np.random.default_rng(seed)
    slots = pd.date_range("2026-11-01", periods=days * 24, freq="h", tz="UTC")
    cells = []
    for cell, chance in ((EAST, 0.5), (EAST_NEIGHBOUR, 0.3), (WEST, 0.02)):
        degraded = rng.random(len(slots)) < chance
        cells.append(
            pd.DataFrame(
                {
                    "h3_cell": cell,
                    "slot_start": slots,
                    "aircraft_count": rng.integers(6, 40, len(slots)),
                    "degraded_share": np.where(degraded, 0.6, 0.05),
                    "median_nic": np.where(degraded, 4, 8),
                    "p25_nic": np.where(degraded, 3, 7),
                    "mean_nac_p": 9.0,
                    "is_degraded": degraded.astype(int),
                }
            )
        )
    return pd.concat(cells, ignore_index=True)


def test_unlabelled_rows_do_not_change_the_labelled_ones():
    cells = make_cells()
    labelled = build_features(cells)
    everything = build_features(cells, labelled_only=False)

    known = everything[everything[TARGET_COLUMN].notna()].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        known[feature_columns(known)], labelled[feature_columns(labelled)]
    )
    newest = everything["slot_start"].max()
    assert newest == cells["slot_start"].max()
    assert labelled["slot_start"].max() == newest - pd.Timedelta(hours=FORECAST_HORIZON_HOURS)


def test_newest_hour_from_recent_history_equals_the_full_history():
    cells = make_cells()
    newest = cells["slot_start"].max()
    recent = cells[cells["slot_start"] >= newest - pd.Timedelta(hours=HISTORY_HOURS)]

    from_window = latest_features(recent)
    from_everything = latest_features(cells)

    columns = feature_columns(from_everything)
    pd.testing.assert_frame_equal(from_window[columns], from_everything[columns])


def test_cell_without_traffic_in_the_newest_hour_gets_no_forecast():
    cells = make_cells()
    newest = cells["slot_start"].max()
    cells.loc[(cells["h3_cell"] == WEST) & (cells["slot_start"] == newest), "aircraft_count"] = 2

    assert set(latest_features(cells)["h3_cell"]) == {EAST, EAST_NEIGHBOUR}


def test_forecast_payload_is_what_the_page_reads():
    cells = make_cells()
    train_rows = build_features(cells)
    columns = feature_columns(train_rows)
    model = lgb.LGBMClassifier(n_estimators=5, min_child_samples=5, verbose=-1).fit(
        design_matrix(train_rows, columns), train_rows[TARGET_COLUMN]
    )

    features = latest_features(cells)
    forecasts = score(model, features)
    slot = features["slot_start"].iloc[0]
    payload = build_payload(forecasts, slot, {"version": "1", "threshold": 0.5})

    assert pd.Timestamp(payload["target_slot"]) - pd.Timestamp(payload["slot"]) == pd.Timedelta(
        hours=FORECAST_HORIZON_HOURS
    )
    assert {c["h3_cell"] for c in payload["cells"]} == {EAST, EAST_NEIGHBOUR, WEST}
    east = next(c for c in payload["cells"] if c["h3_cell"] == EAST)
    assert 0.0 <= east["probability"] <= 1.0
    assert east["region"] == "gulf_of_finland"
    assert len(east["boundary"]) == 6 and len(east["boundary"][0]) == 2
    # Same model, same row: the page shows what the model returns.
    expected = model.predict_proba(design_matrix(features, columns))[:, 1]
    np.testing.assert_allclose(forecasts["probability"], expected)
