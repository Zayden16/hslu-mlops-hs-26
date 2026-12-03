# skyjam — Forecasting GNSS Interference over European Airspace

Module: **I.BA_MLOPS.H2601 · Machine Learning Operations** · Bachelor Informatik, Hochschule Luzern · Autumn Semester 2026.

**The prediction.** For every H3 resolution-2 airspace cell (~180 km edge) over Europe and
adjacent regions, skyjam predicts the probability that the cell will be
**interference-affected 6 hours ahead**. A cell-hour counts as affected when at least 30 %
of the cruise-altitude aircraft in it broadcast a degraded navigation integrity category
(`NIC < 7`) over ADS-B — i.e. the aircraft themselves report that GNSS is not to be
trusted. Success means beating persistence and per-cell hourly climatology on a strictly
out-of-time split (target: PR-AUC ≥ 0.10 above persistence).

There is no historical download for this data: **the feature pipeline is the only source of
history**, which is why a Go service polls the feed continuously from MS1 onwards.

| | |
| --- | --- |
| Proposal (MS1) | [`docs/proposal.pdf`](docs/proposal.pdf) |
| MS2 summary | [`docs/ms2_summary.pdf`](docs/ms2_summary.pdf) |
| MS3 summary | [`docs/ms3_summary.pdf`](docs/ms3_summary.pdf) |
| Retrain runs | [Actions · retrain](https://github.com/Zayden16/hslu-mlops-hs-26/actions/workflows/retrain.yml) |
| Live URL | <https://zayden16.github.io/hslu-mlops-hs-26/> (preview: hourly forecast map) |
| Video pitch | _by MS4_ |
| Status | MS3 · capture (Go) and feature build (Python) run hourly on Railway; training runs weekly on GitHub Actions and registers the model in MLflow on Railway; a first version of inference and the UI runs hourly on GitHub Actions and Pages |

## Clone and run

```bash
git clone https://github.com/Zayden16/hslu-mlops-hs-26.git
cd hslu-mlops-hs-26
uv sync --locked --all-extras        # pinned via uv.lock
uv run pytest                        # 87 tests (13 need TEST_DATABASE_URL, else skipped)
cp .env.example .env
```

Reading the feature store needs `DATABASE_URL` pointing at the Postgres instance:

```bash
export DATABASE_URL=postgres://...
uv run python -c "from skyjam.common.db import *; print(slot_coverage(get_engine()).tail())"
```

Building the feature store (what the hourly Railway cron runs):

```bash
export DATABASE_URL=postgres://...
uv run skyjam-features                 # rebuild cell_hourly_features + log to feature_runs
uv run skyjam-features --no-store --out features.parquet   # local copy only
docker build -t skyjam-features . && docker run -e DATABASE_URL skyjam-features
```

Training (what the weekly `retrain` workflow runs):

```bash
export DATABASE_URL=postgres://...         # a read-only role is enough
export MLFLOW_TRACKING_URI=https://...     # plus MLFLOW_TRACKING_USERNAME / _PASSWORD
uv run skyjam-train                        # train on the current feature build, register if it earns it
uv run skyjam-train --no-register          # track the run, leave the registry alone
uv run skyjam-train --max-slot 2026-11-30T00:00+00:00
uv run skyjam-train --features-parquet features-20261203T162947Z.parquet --no-register
```

Without `MLFLOW_TRACKING_URI` the run is tracked in a local `./mlruns`. The last line
replays a training set that an earlier run uploaded to MLflow.

Inference and the page (what the hourly `forecast` workflow runs, same variables):

```bash
uv run skyjam-predict --out ui/src/data/forecasts.json   # score the newest hour
cd ui && npm ci && npm run dev                            # Astro page on localhost:4321
```

Deploying (Railway CLI). Each service must be uploaded from its own root, otherwise
the root `railway.json` (Python image, cron) is applied to the Go service:

```bash
railway variable set SKYJAM_GIT_SHA=$(git rev-parse HEAD) --service features --skip-deploys
railway up --service features --detach                                   # repo root: Python image
railway up services/ingestor --path-as-root --service ingestor --detach  # Go image
```

`SKYJAM_GIT_SHA` is what the feature build writes into `feature_runs.code_sha`, because
a `railway up` upload carries no git metadata.

The `features` cron (`20 * * * *`, start command `skyjam-features`, restart `NEVER`)
is set in the Railway environment config, mirrored in `railway.json` for reference.

The capture service is Go and lives in [`services/ingestor/`](services/ingestor):

```bash
cd services/ingestor
go test ./...                                  # unit tests, no database needed
DATABASE_URL=postgres://... SKYJAM_RUN_ONCE=true go run .   # one sweep
docker build -t skyjam-ingestor .              # the image Railway deploys
```

One sweep takes about 7 minutes and yields roughly 12 000 observations across 18 discs.
Requests are paced at 12 s because the public feed is rate-limited (see below). Data lives
in Postgres and is **not** committed.

Rebuild the milestone PDFs (needs pandoc, xelatex, npx): `./docs/build.sh`

## FTI architecture

![FTI architecture](docs/architecture.png)

| Pipeline | Trigger | Responsibility | State |
| --- | --- | --- | --- |
| Ingest | Go service on Railway, hourly (`:00`) | poll 18 ADS-B discs, capture **unfiltered** observations to Postgres `observations` | **running** |
| Feature | Railway cron `20 * * * *` (Python, root `Dockerfile` + `railway.json`) | raw -> H3 cell-hours -> lags, rolling, neighbour-cell features, 6 h target -> `cell_hourly_features`, audit row in `feature_runs` | **running** |
| Training | GitHub Actions, Mondays 03:17 UTC + manual (`.github/workflows/retrain.yml`) | freeze one feature build, chronological split, LightGBM vs. two baselines, track in MLflow, register and promote if it earns it | **running** |
| Inference | GitHub Actions, hourly at `:35` (`.github/workflows/forecast.yml`) | load `models:/skyjam@production`, build features for the newest captured hour with the training code, score every observed cell, write `forecasts.json` | **running** (preview) |
| Serving | static Astro page on GitHub Pages, rebuilt with every forecast | map of the 6 h probability per cell, highest-risk cells, model card | **running** (preview); forecast table in Postgres and Go API are MS4 |

**Language split:** Go wherever a process runs continuously in production (capture,
serving API), Python only where the ML ecosystem is (features, LightGBM training,
MLflow, batch inference). The request path never touches Python.

### Why a Go service instead of a GitHub Actions cron

The first implementation used a scheduled workflow. Measured over 74 h, four staggered
hourly crons captured only **39 distinct hours (53 %)**: GitHub drops scheduled triggers
under load and never retries. For a dataset whose source has no history endpoint, every
missed hour is gone permanently. Snapshots also lived in Actions artifacts capped at 90
days, so the earliest data would have expired on 16.12.2026, before MS4 is graded on
10.01.2027.

A long-lived process with a wall-clock-aligned ticker does not drop ticks, and Postgres
does not expire. The ingest workflow was therefore removed (`746aba3`); the Railway
service is the only capture path.

### Capture stores raw, semantics are applied on read

The Go service stores **every aircraft with a position and a NIC**: raw coordinates, a
nullable altitude, no H3 column, no label. The altitude floor, H3 resolution, NIC
threshold and traffic floor all live in `src/skyjam/common/schema.py` and are applied
when reading, so training and serving cannot drift apart and a threshold can still be
revisited against the whole history.

This was a correction, not just a preference: the previous Parquet layer filtered to
FL200+ and wrote H3 res 3 while the feature store used res 2, which made its documented
"backfill from immutable raw" guarantee impossible to honour.

**Backfill.** The feed has no history endpoint, so backfill means *recomputing*, not
re-downloading: every feature run rebuilds the whole table from the immutable raw
`observations`, so a changed threshold or a new feature is applied to all history at
once (about 40 s for 3.3 M cruise rows). `skyjam-import-legacy` loaded the pre-Postgres
Parquet snapshots.

### Alerting (ntfy)

Both services push to an ntfy topic set in `SKYJAM_NTFY_URL` (a Railway variable, never
committed). Subscribe to the topic in the ntfy app to get phone notifications.

| Alert | Sent by | When | Priority |
| --- | --- | --- | --- |
| `skyjam ingest degraded` | ingestor | first sweep with fewer than 18/18 discs or a failed write | high, **urgent** if 0/18 |
| `skyjam ingest recovered` | ingestor | first fully healthy sweep after that | default |
| `skyjam capture STALE` | features cron | newest captured hour older than 2 h (ingestor down or stuck) | urgent |
| `skyjam features FAILED` / `CRASHED` | features cron | build exits non-zero or raises (previous table kept) | high |

The ingestor alerts only on a state change, so a ten-hour outage gives one alert and one
recovery, not ten. The features cron runs in a separate container and acts as a watchdog
for the ingestor, which cannot report its own death. It repeats every hour while capture
stays stale.

### The feed is rate-limited

`api.adsb.lol` limits via nginx with no `Retry-After`, and documents the limit as
*dynamic based on environment load*. Measured: a burst is cut off after 2-3
requests and recovers after ~15 s. At the original 2 s spacing only 10-12 of 18 discs
completed per sweep; at 12 s spacing with a 16 s base backoff a sweep returns 18/18.
On top of that there is a **500 requests/day** per-IP quota: 30-minute sweeps (864
requests/day) exhausted it every afternoon in October, so sweeps are now hourly
(see [`docs/ingestion-gaps-2026-10.md`](docs/ingestion-gaps-2026-10.md)). The feed
reports the quota in `x-ratelimit-remaining` and `x-ratelimit-reset`; once it is used
up the ingestor stops retrying and ends the sweep instead of waiting out its deadline.

### Feature store: `cell_hourly_features`

One row per (H3 res-2 cell, UTC hour) that was observed with at least 5 cruise aircraft
and whose state 6 h later was also observed. Rebuilt every hour from raw by
`skyjam-features`; every build is logged in `feature_runs` (`run_id`, `feature_version`,
slot range, row count, positive rate, `code_sha` of the build's commit and
`raw_last_slot`, the newest raw hour it read).

| Group | Columns | Definition (all computed from slots ≤ t) |
| --- | --- | --- |
| Keys | `h3_cell`, `slot_start` | cell id, start of the UTC hour |
| Current state | `aircraft_count`, `degraded_share`, `median_nic`, `p25_nic`, `mean_nac_p`, `is_degraded` | each aircraft counted once per hour at its worst NIC; `is_degraded` = share ≥ 0.30 |
| Own lags | `degraded_share_lag_{1,2,3,6,12,24,168}h`, `is_degraded_lag_…` | value exactly *k* hours earlier on a gap-free grid; NaN if that hour was not observed |
| Rolling | `degraded_share_mean_{6,24,168}h`, `is_degraded_mean_168h`, `aircraft_count_mean_24h` | mean over the previous window, **excluding** hour t |
| Target-hour history | `is_degraded_at_target_hour_7d`, `degraded_share_at_target_hour_7d` | mean state of the cell at the hour of day that is being predicted, on the 7 previous days (lags 18, 42, … 162 h) |
| Neighbours | `nbr_observed`, `nbr_degraded_share_{mean,max}`, `nbr_degraded_count`, `nbr_degraded_share_mean_lag_{1,3,6}h`, `nbr_degraded_share_delta_3h`, `nbr_thin_count` | the 6 adjacent cells in the same hour; unobserved neighbours are ignored, never counted as clean; `nbr_thin_count` counts neighbours that had traffic below the floor |
| Position | `cell_lat`, `cell_lon` | centre of the H3 cell |
| Calendar | `hour_utc`, `day_of_week` | from `slot_start` |
| Target | `target_is_degraded` | `is_degraded` of the same cell at t + 6 h. Not a feature |
| Lineage | `feature_version`, `feature_run_id` | which code and which build produced the row |

**Quality gate.** Before the table is replaced, `validate_features` checks unique keys,
binary target, every share within [0, 1], no row below the traffic floor, and a plausible
positive rate. A failing build exits non-zero (shown as a failed cron run on Railway)
and the previous table stays in place.

### Training pipeline: `skyjam-train`

| Step | What happens | Code |
| --- | --- | --- |
| Freeze | reads one feature build; the exact rows are uploaded to MLflow as Parquet, and the run is tagged with `feature_run_id`, `feature_version`, the build's `code_sha` and `raw_last_slot`, the training commit and a sha256 of the file | `training/train.py`, `common/db.py` |
| Split | 70 / 15 / 15 by time; each part ends 6 h before the next starts, so no training label is a state that validation sees as a feature | `training/split.py` |
| Baselines | persistence (current state) and climatology (rate per cell and hour of day, from training rows only) | `training/baselines.py` |
| Model | one LightGBM, fixed seed and thread count, boosting stopped on validation | `training/train.py` |
| Evaluate | PR-AUC, recall, precision on the test part: overall, on transitions, on currently clean cells, per region, afternoon vs. other hours | `training/evaluate.py` |
| Register | registered as `skyjam` only if test PR-AUC beats both baselines; alias `production` moves only if it is at least as good as the current production model on the same test rows | `training/train.py` |

First registered model (version 1, [retrain run 47152037080](https://github.com/Zayden16/hslu-mlops-hs-26/actions/runs/47152037080),
feature build `features-20261203T162947Z`, test part 19.11. to 03.12.), PR-AUC:

| Test slice | Rows | Positives | Model | Persistence | Climatology |
| --- | --- | --- | --- | --- | --- |
| Overall | 11 290 | 636 | **0.666** | 0.301 | 0.632 |
| Currently clean cells (onsets) | 10 692 | 400 | **0.527** | 0.133 | 0.486 |
| Transitions only | 762 | 400 | 0.679 | 0.349 | **0.705** |
| Afternoon, 14 to 23 UTC | 3 723 | 314 | **0.704** | 0.377 | 0.679 |
| Other hours | 7 567 | 322 | **0.618** | 0.299 | 0.577 |

The model beats persistence by 0.36 overall (the proposal asked for 0.10). Climatology
is the harder baseline and is still ahead on the transitions-only slice. A local run
and the GitHub Actions run on the same feature build give the same numbers.

One caveat: the feature set was chosen by comparing variants on this test part, so the
model's numbers are somewhat optimistic. The weeks collected after 03.12. are untouched
and will be the next test.

**Retraining** is a GitHub Actions workflow, unlike capture. A dropped hourly sweep is
lost for good; a dropped weekly retrain only leaves the production model a week older,
and the run history is public. Each run page lists the test metrics, the lineage of the
training set and the newest `feature_runs` rows, which is also the visible record that
the hourly feature cron runs. The workflow reads the feature store with a read-only
Postgres role (`DATABASE_URL` secret) through Railway's TCP proxy.

### Model registry: MLflow on Railway

| Service | Role |
| --- | --- |
| `MLFlow` | tracking server and registry (3.3), serves artifacts itself so clients never talk to the bucket |
| `Postgres-5Eh7` | MLflow backend store, separate from the feature store database |
| `Minio` | S3-compatible artifact store on a Railway volume: models, training sets, evaluation files |
| `Caddy` | the only public entry, HTTPS with basic auth in front of MLflow |

Inference (MS4) loads `models:/skyjam@production` from this server. Every registered
version carries the feature build, the feature version and the commit it was trained with.

## Repository layout

```
├── README.md            prediction · FTI diagram · clone-and-run steps · live URL · video link (by MS4)
├── docs/                proposal.pdf, ms2_summary.pdf, ms3_summary.pdf, architecture.png
├── services/ingestor/   Go capture service (Railway): ADS-B client, sampling grid, Postgres store, migrations
├── src/skyjam/
│   ├── common/          shared code (schema, config, db read path, grid, alerts, code version)
│   ├── features/        feature pipeline (aggregate, build features, quality gate, write)
│   ├── training/        training pipeline (split, baselines, evaluate, train and register)
│   └── inference/       inference pipeline (newest hour -> production model -> forecasts.json)
├── ui/                  Astro page: forecast map, built from forecasts.json
├── tests/               unit tests, run in CI
├── .github/workflows/   ci.yml (Python + Go against a real Postgres), retrain.yml (weekly training), forecast.yml (hourly inference + page)
├── Dockerfile           (+ services/ingestor/Dockerfile for the Go service)
├── railway.json         cron and start command of the features service
├── pyproject.toml + uv.lock
├── .env.example
└── .gitignore
```

Keep feature definitions in one place shared by training and inference to avoid training–serving skew.
