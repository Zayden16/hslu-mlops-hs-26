"""Evaluation on slices where the overall score hides the answer.

Most cell-hours keep their state for six hours, so persistence looks good on
the whole test set while being useless for the cases an operator cares about:
a clean cell that turns degraded. Every metric is therefore reported overall
and on slices: transitions, currently clean cells, regions, and the afternoon
hours that the October quota outage thinned out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import h3
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from skyjam.common.grid import SAMPLE_POINTS
from skyjam.common.schema import LABEL_COLUMN, TARGET_COLUMN
from skyjam.training.split import Split

# UTC hours of the day that were lost almost daily from 17.10. to 25.10.
# (docs/ingestion-gaps-2026-10.md), so these hours have fewer rows.
AFTERNOON_HOURS = tuple(range(14, 24))


def nearest_region(cells: Iterable[str]) -> pd.DataFrame:
    """Map each H3 cell to the sampling disc whose centre is closest.

    Returns one row per cell with `region` (disc name) and `control` (True for
    the western discs that are expected to be quiet).
    """
    cells = list(cells)
    centres = np.radians([h3.cell_to_latlng(c) for c in cells])
    points = np.radians([(p.lat, p.lon) for p in SAMPLE_POINTS])
    lat, lon = centres[:, :1], centres[:, 1:]
    plat, plon = points[:, 0], points[:, 1]
    # Haversine distance on the unit sphere; only the ordering is needed.
    a = np.sin((plat - lat) / 2) ** 2 + np.cos(lat) * np.cos(plat) * np.sin((plon - lon) / 2) ** 2
    nearest = np.argmin(a, axis=1)
    return pd.DataFrame(
        {
            "region": [SAMPLE_POINTS[i].name for i in nearest],
            "control": [SAMPLE_POINTS[i].control for i in nearest],
        },
        index=pd.Index(cells, name="h3_cell"),
    )


def slice_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean row masks, one per evaluation slice."""
    now = frame[LABEL_COLUMN].to_numpy(dtype=int)
    target = frame[TARGET_COLUMN].to_numpy(dtype=int)
    afternoon = frame["hour_utc"].isin(AFTERNOON_HOURS).to_numpy()
    regions = nearest_region(frame["h3_cell"].unique())
    region = frame["h3_cell"].map(regions["region"]).to_numpy()
    control = frame["h3_cell"].map(regions["control"]).to_numpy(dtype=bool)

    masks = {
        "overall": np.ones(len(frame), dtype=bool),
        # The state changes within the horizon: onsets and recoveries.
        "transitions": now != target,
        # Positives in this slice are onsets, which persistence never predicts.
        "clean_now": now == 0,
        "degraded_now": now == 1,
        "afternoon": afternoon,
        "other_hours": ~afternoon,
        "group_interference": ~control,
        "group_control": control,
    }
    for name in sorted(set(region)):
        masks[f"region_{name}"] = region == name
    return masks


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """The score threshold with the highest F1, chosen on validation rows."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # The last precision/recall pair has no threshold.
    return float(thresholds[np.argmax(f1[:-1])])


def score_rows(y: np.ndarray, score: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """PR-AUC of the score, recall and precision of the hard prediction."""
    rows, positives = len(y), int(y.sum())
    hits = int((prediction[y == 1] == 1).sum())
    predicted = int((prediction == 1).sum())
    return {
        "rows": rows,
        "positives": positives,
        # Undefined when a slice has one class only.
        "pr_auc": float(average_precision_score(y, score)) if 0 < positives < rows else np.nan,
        "recall": hits / positives if positives else np.nan,
        "precision": hits / predicted if predicted else np.nan,
    }


def evaluate(
    frame: pd.DataFrame,
    predictors: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """One row per (slice, predictor).

    `predictors` maps a name to `(score, hard prediction)`, both aligned with
    the rows of `frame`.
    """
    y = frame[TARGET_COLUMN].to_numpy(dtype=int)
    records = []
    for slice_name, mask in slice_masks(frame).items():
        for name, (score, prediction) in predictors.items():
            records.append(
                {"slice": slice_name, "predictor": name}
                | score_rows(y[mask], score[mask], prediction[mask])
            )
    return pd.DataFrame.from_records(records)


def rows_per_hour(split: Split) -> pd.DataFrame:
    """Labelled rows and positives per UTC hour of the day, for each part."""
    parts = {"train": split.train, "val": split.val, "test": split.test}
    table = pd.DataFrame(index=pd.RangeIndex(24, name="hour_utc"))
    for name, part in parts.items():
        by_hour = part.groupby("hour_utc")[TARGET_COLUMN]
        table[f"{name}_rows"] = by_hour.size()
        table[f"{name}_positives"] = by_hour.sum()
    return table.fillna(0).astype(int).reset_index()
