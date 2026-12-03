"""Chronological train / validation / test split.

The target of a row at slot *t* is the cell state at *t + horizon*. A random
split would put that future state into training while its neighbours in time
sit in the test set, so the split is by time only. Each earlier part also
stops one horizon before the next part starts: without that gap the last
training labels would be states that the first validation rows carry as
features.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from skyjam.common.schema import FORECAST_HORIZON_HOURS

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    #: First slot of the validation and of the test part.
    val_start: pd.Timestamp
    test_start: pd.Timestamp


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VALIDATION_FRACTION,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> Split:
    """Split by `slot_start`: oldest rows train, newest rows test.

    The boundaries are the slots at 70 % and 85 % of the rows in time order,
    so all rows of one hour always land in the same part.
    """
    slots = frame["slot_start"].sort_values(ignore_index=True)
    val_start = slots.iloc[int(len(slots) * train_fraction)]
    test_start = slots.iloc[int(len(slots) * (train_fraction + val_fraction))]

    slot = frame["slot_start"]
    label_time = slot + pd.Timedelta(hours=horizon_hours)
    return Split(
        train=frame[label_time < val_start],
        val=frame[(slot >= val_start) & (label_time < test_start)],
        test=frame[slot >= test_start],
        val_start=val_start,
        test_start=test_start,
    )
