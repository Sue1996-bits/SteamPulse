"""Shared settings, paths and schema v1 for the SteamPulse pipeline.

The column lists are the shared data contract for the pipeline, model and app.
Changing one is a contract change: open an issue and get it reviewed.
"""
import os
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"                 # git-ignored
RAW_DIR = DATA / "raw"
QUARANTINE_DIR = DATA / "quarantine"
STAGING_DIR = DATA / "staging"       # outputs land here until checks pass
PUBLISH_DIR = DATA / "published"
PROFILE_DIR = DATA / "profile"

HF_DATASET = "adde023/steam-reviews"
# Hugging Face commit hash; every download is pinned to it.
SNAPSHOT_ID = "d0ec12b33dffb8109b683b2e07780e2fc6b97187"

# Raw columns the pipeline reads. Author/user columns are deliberately excluded.
RAW_COLUMNS = [
    "recommendationid", "appid", "game", "language", "review",
    "timestamp_created", "timestamp_updated", "voted_up",
]

# Analysis window (docs/temporal_policy.md). The snapshot ends 2023-11-03 and its
# last days are incomplete, so the window stops at 2023-10-31.
WINDOW_START = "2022-11-01"
WINDOW_END = "2023-10-31"
# End of the training period (~60% of the window). Game selection only looks
# at data up to here.
TRAIN_END = "2023-05-31"
# End of the validation period (~80%). Forecast origins are split by their target
# week: train ends by TRAIN_END, validation by VAL_END, test after (pipeline/train.py).
VAL_END = "2023-08-15"

# Games to model (see docs/temporal_policy.md, "Chosen games"). Apex is built first.
GAMES = {
    "1172470": "Apex Legends",
    "1517290": "Battlefield 2042",
    "1811260": "FIFA 23",
    "1085660": "Destiny 2",
    "359550": "Rainbow Six Siege",
}

LANGUAGE = "english"
# Complaint taxonomy. "unclassified" is a coverage status, not a modeled category.
CATEGORIES = ["crash", "performance", "match_server", "monetization"]

# Versions are tracked independently.
COHORT_POLICY = "strict_unedited"  # created_at == updated_at
COHORT_VERSION = "v1"
LABEL_VERSION = "rules_v2"  # rules in pipeline/labels.py; bump on any rule change
FEATURE_VERSION = "v1"
MODEL_VERSION = "gbt_v2"  # pipeline/train.py: residual over share_28d; bump when the model design changes

# Detection and forecast thresholds. MIN_N7 and MIN_N28 define eligibility; MIN_C7 and MIN_LIFT
# define an alert. Frozen on validation on 2026-11-28 (docs/analysis_ml.md, section 6.2); don't change
# them after looking at the test period.
HISTORY_DAYS = 35
MIN_N7 = 50
MIN_N28 = 100
MIN_C7 = 10        # observed alerts only; forecasting does not require it
MIN_LIFT = 0.05    # S7 - S28 as a share (= 5 percentage points)

# --- Schema v1 ----------------------------------------------------------------
# reviews_clean, key: review_id
REVIEWS_CLEAN_COLS = [
    "review_id", "app_id", "text_raw", "text_normalized",
    "created_at", "updated_at", "available_at", "review_date",
    "language", "voted_up", "snapshot_id", "cohort_policy",
]
# daily_negative, key: app_id + date + cohort_version.
# One row per game per day, from the game's first review date to the window end.
# A day with no reviews in any language is a gap (null counts), not a zero.
DAILY_NEGATIVE_COLS = [
    "app_id", "date", "cohort_version", "negative_total", "coverage_status", "snapshot_id",
]
# daily_category, key: app_id + date + category + versions; 4 rows per game-day.
# Gap days keep their rows with null counts, and coverage_status repeats the
# daily_negative value so window code doesn't need a join.
DAILY_CATEGORY_COLS = [
    "app_id", "date", "category", "category_count", "negative_total", "share",
    "coverage_status", "label_version", "cohort_version",
]
# forecast_features, key: app_id + as_of_date + category + feature_version
FORECAST_FEATURES_KEY = ["app_id", "as_of_date", "category", "feature_version"]
FORECAST_FEATURES_META = ["eligibility", "feature_max_date", "source_snapshot", "label_version"]
# Fixed order, exported as feature_manifest.json. Every feature uses dates <= as_of_date.
# Windows end on as_of_date t: 1d = t, 7d = t-6..t, 14d = t-13..t, 28d = t-27..t,
# prior7d = t-13..t-7, baseline = t-34..t-7. Shares are ratios of sums.
FEATURE_COLS = [
    "c_1d", "c_7d", "c_14d", "c_28d",           # category counts
    "n_1d", "n_7d", "n_14d", "n_28d",           # English negative totals
    "share_7d", "share_14d", "share_28d", "share_prior7d", "baseline_share",
    "week_change_pp",                           # 100 x (share_7d - share_prior7d)
    "lift_pp",                                  # 100 x (share_7d - baseline_share)
    "count_std_28d", "zero_day_rate_28d",       # spread of daily category counts, t-27..t
    "weekday",                                  # 1 = Monday .. 7 = Sunday
    "prior7d_missing",                          # 1 when share_prior7d is null (no negatives that week)
]
LABEL_COL = "target_share_next7"  # never a feature: sum C / sum N over t+1..t+7
# Target-side columns, also never features. target_n_next7 is the future denominator,
# so rows with a null target can be counted and explained.
TARGET_COLS = [LABEL_COL, "target_n_next7"]
FORECAST_FEATURES_COLS = [*FORECAST_FEATURES_KEY, *FEATURE_COLS,
                          *FORECAST_FEATURES_META, *TARGET_COLS]
# eligibility values, checked in this order
ELIGIBILITY_VALUES = ["insufficient_history", "gap_in_window", "low_volume", "eligible"]

# review_labels (labeling step), key: review_id + category + label_version.
# One row per assigned label. No row means the category was not assigned, and the
# review still counts in negative_total (unclassified).
REVIEW_LABELS_KEY = ["review_id", "category", "label_version"]
REVIEW_LABELS_COLS = ["review_id", "category", "is_match", "rule_id", "evidence", "label_version"]

# forecast_results (trained model and baselines), key: app_id + as_of_date + category + method_version
FORECAST_RESULTS_KEY = ["app_id", "as_of_date", "category", "method_version"]
FORECAST_RESULTS_COLS = [
    *FORECAST_RESULTS_KEY,
    "recent_share", "baseline_share", "observed_lift_pp", "observed_status",
    "predicted_share", "predicted_change_pp", "forecast_status", "eligibility_reason",
    "model_version", "training_label_end", "feature_version",
]

# Keys for the other tables (used by quality checks)
REVIEWS_CLEAN_KEY = ["review_id"]
DAILY_NEGATIVE_KEY = ["app_id", "date", "cohort_version"]
DAILY_CATEGORY_KEY = ["app_id", "date", "category", "label_version", "cohort_version"]

# Allowed values
COVERAGE_STATUSES = ["covered", "gap"]
OBSERVED_STATUSES = ["emerging", "not_flagged", "insufficient_data"]
FORECAST_STATUSES = ["ok", "insufficient_data"]


def get_spark(app_name: str = "steampulse") -> SparkSession:
    """Spark session with UTC day boundaries (see docs/temporal_policy.md)."""
    os.environ.setdefault("PYARROW_IGNORE_TIMEZONE", "1")
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        # Read partition folders like app_id=1172470 back as strings, matching the schema.
        .config("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
