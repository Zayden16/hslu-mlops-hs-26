"""Tests for the PostgreSQL read path.

The SQL-touching tests need a database and are skipped without one, so the
suite still runs anywhere. The important property they protect is that the
*semantics* live on the read side: raw storage is unfiltered, and the altitude
floor / H3 resolution / thresholds are applied here from `schema.py`.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy import text

from skyjam.common.db import (
    _normalise_url,
    get_engine,
    read_cell_hourly,
    read_observations,
    slot_coverage,
)
from skyjam.common.schema import H3_RESOLUTION, MIN_ALTITUDE_FT

DDL = """
CREATE TABLE IF NOT EXISTS observations (
    observed_at   TIMESTAMPTZ  NOT NULL,
    slot_start    TIMESTAMPTZ  NOT NULL,
    hex           TEXT         NOT NULL,
    lat           DOUBLE PRECISION NOT NULL,
    lon           DOUBLE PRECISION NOT NULL,
    altitude_ft   DOUBLE PRECISION,
    nic           SMALLINT     NOT NULL,
    nac_p         SMALLINT,
    sil           SMALLINT,
    aircraft_type TEXT,
    sample_point       TEXT    NOT NULL,
    is_control_region  BOOLEAN NOT NULL,
    ingest_run_id TEXT NOT NULL,
    PRIMARY KEY (slot_start, hex, sample_point, observed_at)
);
"""


def test_normalise_url_handles_railway_scheme():
    """Railway hands out `postgres://`, which SQLAlchemy 2 does not register."""
    assert _normalise_url("postgres://u:p@h:5432/d").startswith("postgresql+psycopg://")


def test_normalise_url_pins_psycopg3():
    """A bare postgresql:// would load psycopg2, which is not a dependency."""
    assert _normalise_url("postgresql://u:p@h:5432/d").startswith("postgresql+psycopg://")


def test_normalise_url_leaves_explicit_driver_alone():
    url = "postgresql+psycopg://u:p@h:5432/d"
    assert _normalise_url(url) == url


@pytest.fixture
def engine():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    eng = get_engine(url)
    with eng.begin() as conn:
        conn.execute(text(DDL))
        conn.execute(text("TRUNCATE observations"))
    return eng


def _insert(engine, rows: list[dict]):
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO observations
                (observed_at, slot_start, hex, lat, lon, altitude_ft, nic,
                 nac_p, sil, aircraft_type, sample_point, is_control_region,
                 ingest_run_id)
                VALUES (:observed_at, :slot_start, :hex, :lat, :lon,
                        :altitude_ft, :nic, :nac_p, :sil, :aircraft_type,
                        :sample_point, :is_control_region, :ingest_run_id)
                """
            ),
            rows,
        )


def _row(hex_id: str, slot: datetime, *, alt: float | None, nic: int = 8, lat=54.7, lon=20.5):
    return {
        "observed_at": slot + timedelta(seconds=37),
        "slot_start": slot,
        "hex": hex_id,
        "lat": lat,
        "lon": lon,
        "altitude_ft": alt,
        "nic": nic,
        "nac_p": 9,
        "sil": 3,
        "aircraft_type": "A320",
        "sample_point": "baltic_kaliningrad",
        "is_control_region": False,
        "ingest_run_id": "test-run",
    }


def test_cruise_filter_is_applied_on_read(engine):
    """The floor lives in schema.py, not in stored data."""
    slot = datetime(2026, 9, 20, 14, tzinfo=UTC)
    _insert(
        engine,
        [
            _row("low", slot, alt=MIN_ALTITUDE_FT - 1),
            _row("high", slot, alt=MIN_ALTITUDE_FT),
            _row("null", slot, alt=None),
        ],
    )

    cruise = read_observations(engine, cruise_only=True)
    assert set(cruise["hex"]) == {"high"}, "only cruise-altitude aircraft qualify"

    everything = read_observations(engine, cruise_only=False)
    assert len(everything) == 3, "raw storage keeps sub-cruise and ground aircraft"


def test_null_altitude_is_excluded_not_imputed(engine):
    """A missing altitude must not be silently treated as ground or as cruise."""
    slot = datetime(2026, 9, 20, 14, tzinfo=UTC)
    _insert(engine, [_row("null", slot, alt=None)])
    assert read_observations(engine, cruise_only=True).empty


def test_time_bounds_are_inclusive(engine):
    slot1 = datetime(2026, 9, 20, 14, tzinfo=UTC)
    slot2 = slot1 + timedelta(hours=1)
    slot3 = slot1 + timedelta(hours=2)
    _insert(
        engine,
        [
            _row("a", slot1, alt=35000),
            _row("b", slot2, alt=35000),
            _row("c", slot3, alt=35000),
        ],
    )
    got = read_observations(engine, start=slot1, end=slot2)
    assert set(got["hex"]) == {"a", "b"}


def test_read_cell_hourly_applies_configured_resolution(engine):
    """Cells are derived at read time, so the resolution comes from schema.py."""
    import h3

    slot = datetime(2026, 9, 20, 14, tzinfo=UTC)
    # Enough aircraft in one place to clear the traffic floor.
    _insert(engine, [_row(f"ac{i}", slot, alt=35000) for i in range(8)])

    cells = read_cell_hourly(engine)
    assert not cells.empty
    assert {h3.get_resolution(c) for c in cells["h3_cell"]} == {H3_RESOLUTION}


def test_slot_coverage_exposes_gaps(engine):
    """A missed hour must appear as a zero row, not vanish.

    Gaps are the defining risk of this project, so they have to be visible
    rather than implied by an absent row.
    """
    slot1 = datetime(2026, 9, 20, 14, tzinfo=UTC)
    slot3 = slot1 + timedelta(hours=2)
    _insert(engine, [_row("a", slot1, alt=35000), _row("c", slot3, alt=35000)])

    cov = slot_coverage(engine)
    assert len(cov) == 3, "the missing middle hour must still be a row"
    gap = cov[cov["slot_start"] == slot1 + timedelta(hours=1)]
    assert len(gap) == 1
    assert int(gap.iloc[0]["observations"]) == 0


def test_empty_database_returns_empty_frame(engine):
    assert read_observations(engine).empty
    assert read_cell_hourly(engine).empty


def test_timestamps_are_utc_aware(engine):
    slot = datetime(2026, 9, 20, 14, tzinfo=UTC)
    _insert(engine, [_row("a", slot, alt=35000)])
    got = read_observations(engine)
    assert isinstance(got["slot_start"].dtype, pd.DatetimeTZDtype)
    assert got["slot_start"].iloc[0] == slot


def test_feature_store_roundtrip_replaces_previous_build(engine):
    from skyjam.common.db import (
        FEATURE_RUNS_DDL,
        FEATURE_VERSION,
        read_features,
        write_features,
    )

    # Re-runnable against a persistent local database, not just fresh CI.
    with engine.begin() as conn:
        conn.execute(text(FEATURE_RUNS_DDL))
        conn.execute(text("TRUNCATE feature_runs"))

    slots = pd.date_range("2026-10-01", periods=3, freq="h", tz="UTC")
    feats = pd.DataFrame(
        {"h3_cell": "x", "slot_start": slots, "degraded_share": [0.1, 0.2, 0.3],
         "target_is_degraded": [0, 1, 0]}
    )
    write_features(engine, feats, run_id="r1", cell_slots=3)
    write_features(engine, feats.iloc[:2], run_id="r2", cell_slots=2)

    stored = read_features(engine)
    assert len(stored) == 2, "a rebuild replaces the table instead of appending"
    assert set(stored["feature_run_id"]) == {"r2"}
    assert set(stored["feature_version"]) == {FEATURE_VERSION}
    with engine.begin() as conn:
        runs = conn.execute(text("SELECT run_id FROM feature_runs ORDER BY run_id")).all()
    assert [r[0] for r in runs] == ["r1", "r2"], "every build is recorded"


def test_read_features_can_cut_history_and_every_build_names_its_code_and_raw_cutoff(engine):
    from skyjam.common.db import (
        FEATURE_RUNS_DDL,
        read_feature_run,
        read_feature_runs,
        read_features,
        write_features,
    )

    with engine.begin() as conn:
        conn.execute(text(FEATURE_RUNS_DDL))
        conn.execute(text("TRUNCATE feature_runs"))

    slots = pd.date_range("2026-10-01", periods=4, freq="h", tz="UTC")
    feats = pd.DataFrame(
        {"h3_cell": "x", "slot_start": slots, "degraded_share": 0.1, "target_is_degraded": 0}
    )
    raw_last = slots[-1] + timedelta(hours=6)
    write_features(engine, feats.iloc[:2], run_id="older", cell_slots=2)
    write_features(engine, feats, run_id="newer", cell_slots=4, raw_last_slot=raw_last)

    # A training set that ended at 01:00 can be read again from the later build.
    cut = read_features(engine, max_slot=slots[1])
    assert list(cut["slot_start"]) == list(slots[:2])
    assert set(cut["feature_run_id"]) == {"newer"}

    build = read_feature_run(engine, "newer")
    assert build["raw_last_slot"] == raw_last
    assert build["code_sha"], "the build records which commit produced it"
    assert list(read_feature_runs(engine, limit=1)["run_id"]) == ["newer"]
    assert read_feature_run(engine, "no-such-build") == {}
