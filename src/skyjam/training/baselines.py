"""The two baselines a model has to beat before it is registered.

Persistence says the cell stays as it is now. Climatology says the cell does
what it usually does at that hour of the day. Neither is trained, so neither
can overfit, and together they cover the two cheap explanations for a good
score: "interference lasts for hours" and "interference follows a daily
pattern".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from skyjam.common.schema import LABEL_COLUMN, TARGET_COLUMN


def persistence_score(frame: pd.DataFrame) -> np.ndarray:
    """Current degraded share, used as the score for the state 6 h later."""
    return frame["degraded_share"].to_numpy(dtype=float)


def persistence_prediction(frame: pd.DataFrame) -> np.ndarray:
    """Current state, used as the prediction for the state 6 h later."""
    return frame[LABEL_COLUMN].to_numpy(dtype=int)


@dataclass(frozen=True)
class Climatology:
    """Share of degraded targets per cell and hour of day, from training rows only."""

    by_cell_hour: pd.Series
    by_cell: pd.Series
    overall: float

    @classmethod
    def fit(cls, train: pd.DataFrame) -> Climatology:
        return cls(
            by_cell_hour=train.groupby(["h3_cell", "hour_utc"])[TARGET_COLUMN].mean(),
            by_cell=train.groupby("h3_cell")[TARGET_COLUMN].mean(),
            overall=float(train[TARGET_COLUMN].mean()),
        )

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Look up each row; fall back to the cell mean, then the overall mean.

        The fallbacks matter because the October gaps removed whole hours of
        the day for some cells, and a cell can appear after training ended.
        """
        keys = pd.MultiIndex.from_frame(frame[["h3_cell", "hour_utc"]])
        score = self.by_cell_hour.reindex(keys).to_numpy(dtype=float)
        cell_mean = self.by_cell.reindex(frame["h3_cell"]).to_numpy(dtype=float)
        score = np.where(np.isnan(score), cell_mean, score)
        return np.where(np.isnan(score), self.overall, score)
