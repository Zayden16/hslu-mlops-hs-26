"""Build the modelling table: lagged features and the forward-looking target.

Leakage rules enforced here:

1. Every feature for slot *t* is derived from slots <= *t*. The target is the
   cell state at *t + horizon*, produced by shifting backwards in time.
2. Lags are computed on a *complete* hourly index per cell. A positional shift
   would be wrong whenever the ingest cron skipped a run, silently turning a
   "1 hour ago" feature into "3 hours ago". Reindexing onto a regular grid makes
   gaps explicit as NaN instead of quietly mislabelling them.
3. Missing slots are never forward-filled into the target. If we did not observe
   t+horizon, that row simply has no label and is dropped.
"""

from __future__ import annotations

import argparse
import logging
import sys

import h3
import pandas as pd

from skyjam.common.schema import (
    BASE_COLUMNS,
    FORECAST_HORIZON_HOURS,
    LABEL_COLUMN,
    LAG_HOURS,
    MIN_AIRCRAFT_PER_CELL,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)


def _regular_hourly_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Reindex each cell onto a gap-free hourly grid.

    Rows that did not exist become NaN, which is what we want: an unobserved
    hour is unknown, not quiet.
    """
    frame = frame.sort_values(["h3_cell", "slot_start"])
    full_range = pd.date_range(
        frame["slot_start"].min(), frame["slot_start"].max(), freq="h", tz="UTC"
    )
    cells = frame["h3_cell"].unique()
    index = pd.MultiIndex.from_product([cells, full_range], names=["h3_cell", "slot_start"])
    return (
        frame.set_index(["h3_cell", "slot_start"])
        .reindex(index)
        .reset_index()
    )


NEIGHBOUR_LAG_HOURS: tuple[int, ...] = (1, 3, 6)


def _neighbour_state(frame: pd.DataFrame, thin: pd.DataFrame) -> pd.DataFrame:
    """Same-slot state of the six adjacent H3 cells (ring 1).

    Interference regions grow and shrink as a whole (MS1 review A3 / E1), so a
    cell's neighbours carry the onset before the cell itself flips. Only
    neighbours observed in the same slot contribute: an unobserved neighbour
    is unknown, never counted as clean. Values at slot *t* use slot *t* only,
    so the result obeys the same leakage rule as the per-cell columns.

    `thin` lists the cell-slots that had traffic below the floor. They have no
    state of their own, but they are counted: aircraft avoid a jammed area, so
    neighbours whose traffic has thinned out are a signal (MS1 review A1).
    """
    observed = frame.loc[
        frame["degraded_share"].notna(),
        ["h3_cell", "slot_start", "degraded_share", LABEL_COLUMN],
    ]
    pairs = pd.DataFrame(
        [
            (cell, nbr)
            for cell in frame["h3_cell"].unique()
            for nbr in h3.grid_ring(cell, 1)
        ],
        columns=["h3_cell", "nbr_cell"],
    )
    keys = ["h3_cell", "slot_start"]
    state = (
        pairs.merge(observed.rename(columns={"h3_cell": "nbr_cell"}), on="nbr_cell")
        .groupby(keys, as_index=False)
        .agg(
            nbr_observed=("nbr_cell", "size"),
            nbr_degraded_share_mean=("degraded_share", "mean"),
            nbr_degraded_share_max=("degraded_share", "max"),
            nbr_degraded_count=(LABEL_COLUMN, "sum"),
        )
    )
    thin_count = (
        pairs.merge(thin.rename(columns={"h3_cell": "nbr_cell"}), on="nbr_cell")
        .groupby(keys, as_index=False)
        .agg(nbr_thin_count=("nbr_cell", "size"))
    )
    return state.merge(thin_count, on=keys, how="outer")


def build_features(cells: pd.DataFrame, labelled_only: bool = True) -> pd.DataFrame:
    """Turn per-cell hourly observations into a supervised learning table."""
    if cells.empty:
        return pd.DataFrame()

    frame = cells.copy()
    frame["slot_start"] = pd.to_datetime(frame["slot_start"], utc=True)

    # Several ingest runs land in the same hour; collapse them per cell-slot.
    frame = (
        frame.groupby(["h3_cell", "slot_start"], as_index=False)
        .agg(
            aircraft_count=("aircraft_count", "max"),
            degraded_share=("degraded_share", "mean"),
            median_nic=("median_nic", "median"),
            p25_nic=("p25_nic", "min"),
            mean_nac_p=("mean_nac_p", "mean"),
            is_degraded=("is_degraded", "max"),
        )
    )

    # Cell-slots below the traffic floor are neither examples nor labels: one
    # bad airframe would make a 100 % outage. Only their position is kept, for
    # the count of thin neighbours.
    is_thin = frame["aircraft_count"] < MIN_AIRCRAFT_PER_CELL
    thin = frame.loc[is_thin, ["h3_cell", "slot_start"]]
    frame = frame[~is_thin]
    if frame.empty:
        return pd.DataFrame()

    frame = _regular_hourly_index(frame)
    grouped = frame.groupby("h3_cell", sort=False)

    # --- Temporal lags, computed on the regular grid ---
    for lag in LAG_HOURS:
        frame[f"degraded_share_lag_{lag}h"] = grouped["degraded_share"].shift(lag)
        frame[f"is_degraded_lag_{lag}h"] = grouped[LABEL_COLUMN].shift(lag)

    # --- Rolling context, strictly backward looking ---
    for window in (6, 24, 168):
        frame[f"degraded_share_mean_{window}h"] = grouped["degraded_share"].transform(
            lambda s, w=window: s.shift(1).rolling(w, min_periods=1).mean()
        )
    frame["aircraft_count_mean_24h"] = grouped["aircraft_count"].transform(
        lambda s: s.shift(1).rolling(24, min_periods=1).mean()
    )
    frame["is_degraded_mean_168h"] = grouped[LABEL_COLUMN].transform(
        lambda s: s.shift(1).rolling(168, min_periods=1).mean()
    )

    # --- History of the hour that is being predicted ---
    # What this cell did at the target's hour of day on each of the last seven
    # days. Seen from t these are lags of 24*d - horizon hours (18, 42, ...
    # 162 h for a 6 h horizon), so every value lies in the past. This is the
    # climatology baseline as a feature, but rolling and without future rows.
    first_day = FORECAST_HORIZON_HOURS // 24 + 1
    days = range(first_day, first_day + 7)
    target_hour_lags = [24 * day - FORECAST_HORIZON_HOURS for day in days]
    frame["is_degraded_at_target_hour_7d"] = pd.concat(
        [grouped[LABEL_COLUMN].shift(lag) for lag in target_hour_lags], axis=1
    ).mean(axis=1)
    frame["degraded_share_at_target_hour_7d"] = pd.concat(
        [grouped["degraded_share"].shift(lag) for lag in target_hour_lags], axis=1
    ).mean(axis=1)

    # --- Neighbour-cell context, same slot plus lags on the regular grid ---
    frame = frame.merge(_neighbour_state(frame, thin), on=["h3_cell", "slot_start"], how="left")
    frame[["nbr_observed", "nbr_thin_count"]] = frame[["nbr_observed", "nbr_thin_count"]].fillna(0)
    frame = frame.sort_values(["h3_cell", "slot_start"]).reset_index(drop=True)
    grouped = frame.groupby("h3_cell", sort=False)
    for lag in NEIGHBOUR_LAG_HOURS:
        frame[f"nbr_degraded_share_mean_lag_{lag}h"] = grouped[
            "nbr_degraded_share_mean"
        ].shift(lag)
    # Spreading front: neighbours getting worse while the cell is still clean.
    frame["nbr_degraded_share_delta_3h"] = (
        frame["nbr_degraded_share_mean"] - frame["nbr_degraded_share_mean_lag_3h"]
    )

    # --- Calendar features: interference has a strong daily rhythm ---
    frame["hour_utc"] = frame["slot_start"].dt.hour
    frame["day_of_week"] = frame["slot_start"].dt.dayofweek

    # --- Position: where the cell is, so the model can learn regional rates ---
    centres = {cell: h3.cell_to_latlng(cell) for cell in frame["h3_cell"].unique()}
    frame["cell_lat"] = frame["h3_cell"].map(lambda cell: centres[cell][0])
    frame["cell_lon"] = frame["h3_cell"].map(lambda cell: centres[cell][1])

    # --- Target: the cell state `horizon` hours into the future ---
    frame[TARGET_COLUMN] = grouped[LABEL_COLUMN].shift(-FORECAST_HORIZON_HOURS)

    # Rows without an observed future state cannot be trained on. Inference
    # asks for them (`labelled_only=False`): the newest hours are exactly the
    # rows whose future is not known yet.
    if labelled_only:
        frame = frame[frame[TARGET_COLUMN].notna()].copy()
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)

    # The current slot must itself have been observed to be a valid example.
    frame = frame[frame["degraded_share"].notna()].copy()
    return frame.reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns the model may consume. Excludes keys and anything future-derived."""
    # Lineage columns are added by the feature store on write; they identify
    # the build, carry no signal, and would leak the build time into a model.
    forbidden = {TARGET_COLUMN, "h3_cell", "slot_start", "feature_version", "feature_run_id"}
    return [c for c in frame.columns if c not in forbidden]


def validate_features(features: pd.DataFrame) -> list[str]:
    """Data-quality gate run before the feature store is overwritten.

    Returns a list of human-readable problems; empty means the table is safe
    to publish. Each check guards a failure mode that would otherwise reach
    training silently.
    """
    problems: list[str] = []
    if features.duplicated(["h3_cell", "slot_start"]).any():
        problems.append("duplicate (h3_cell, slot_start) keys")
    if not set(features[TARGET_COLUMN].unique()) <= {0, 1}:
        problems.append("target is not binary")
    share_cols = [c for c in features.columns if "degraded_share" in c and "delta" not in c]
    for col in share_cols:
        s = features[col].dropna()
        if len(s) and (s.min() < 0 or s.max() > 1):
            problems.append(f"{col} outside [0, 1]")
    if features["degraded_share"].isna().any():
        problems.append("current-slot degraded_share missing on a training row")
    if (features["aircraft_count"] < MIN_AIRCRAFT_PER_CELL).any():
        problems.append("row below the traffic floor")
    rate = features[TARGET_COLUMN].mean()
    if not 0.005 <= rate <= 0.5:
        problems.append(f"positive rate {rate:.3f} outside the plausible 0.5-50% band")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the modelling table.")
    parser.add_argument(
        "--out",
        help="optional Parquet path to also write the table to",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="build and summarise only, do not write the feature store table",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from skyjam.common import alerts

    try:
        _run(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            alerts.send(
                "skyjam features FAILED",
                "The hourly feature build exited with an error; the previous "
                "feature table is still in place. Check: railway logs -s features",
                priority="high",
                tags="rotating_light",
            )
        raise
    except Exception as exc:
        alerts.send(
            "skyjam features CRASHED",
            f"{type(exc).__name__}: {exc}",
            priority="high",
            tags="rotating_light",
        )
        raise


def _run(args: argparse.Namespace) -> None:
    # Imported here so `build_features` stays importable, and unit-testable,
    # without a database or a configured DATABASE_URL.
    from datetime import UTC, datetime

    from skyjam.common import alerts
    from skyjam.common.db import get_engine, read_cell_hourly, write_features

    engine = get_engine()

    # Watchdog for the ingestor, which cannot report its own death. Runs before
    # the build and does not stop it: stale features are still valid features.
    stale = alerts.check_capture(engine)
    if stale:
        logger.error("capture watchdog: %s", stale)
        alerts.send("skyjam capture STALE", stale, priority="urgent", tags="warning,satellite")

    # Thin cell-slots are read too: they are not examples, but the build
    # counts them as neighbours.
    cells = read_cell_hourly(engine, keep_thin=True)
    if cells.empty:
        logger.error("no observations in the feature store; is the ingest service running?")
        sys.exit(1)

    features = build_features(cells)
    if features.empty:
        logger.error(
            "no rows survived: %d cell-slots exist but none have an observed "
            "state %d hours later yet",
            len(cells),
            FORECAST_HORIZON_HOURS,
        )
        sys.exit(1)

    problems = validate_features(features)
    if problems:
        # Fail the cron run (non-zero exit shows as failed on Railway) and keep
        # the previous table: a bad build must never replace a good one.
        for p in problems:
            logger.error("validation failed: %s", p)
        sys.exit(1)

    logger.info(
        "built %d rows over %d cells, positive rate %.3f, base columns %s",
        len(features),
        features["h3_cell"].nunique(),
        features[TARGET_COLUMN].mean(),
        list(BASE_COLUMNS),
    )

    if not args.no_store:
        run_id = datetime.now(UTC).strftime("features-%Y%m%dT%H%M%SZ")
        usable = cells["aircraft_count"] >= MIN_AIRCRAFT_PER_CELL
        write_features(
            engine,
            features,
            run_id=run_id,
            cell_slots=int(usable.sum()),
            raw_last_slot=cells["slot_start"].max(),
        )
        logger.info("feature store updated, run %s", run_id)

    if args.out:
        features.to_parquet(args.out, index=False)
        logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
