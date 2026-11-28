"""Baseline segment features and the rolling experiment's CatBoost feature set."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .prepare_data import PANEL_KEY

ACTIVITY = ["log_spend", "log_purchases", "active_categories"]
USER_BEHAVIOR = ["month_hhi", "q4_share", "refund_ratio"]
CATEGORY_BEHAVIOR = [
    "category_log_count",
    "category_active_months",
    "category_q4_share",
]
MODEL_FEATURES = [
    "category",
    "month_number",
    "has_baseline",
    *ACTIVITY,
    "spend_share",
    "log_category_2024",
    "log_same_month_2024",
    *USER_BEHAVIOR,
    *CATEGORY_BEHAVIOR,
    "rate_pct",
]
USER_CATEGORY = ["user_id", "category_id"]
N_SEGMENTS = 10
SEED = 42


def wide_shares(history, shares, category_ids):
    return (
        history.filter(pl.col("has_baseline"))
        .join(
            shares.group_by("user_id").agg(
                pl.col("spend_share")
                .filter(pl.col("category_id") == cat)
                .sum()
                .alias(f"share_{cat}")
                for cat in category_ids
            ),
            on="user_id",
        )
        .sort("user_id")
        .collect()
    )


def segment_matrix(rows, bundle):
    activity = rows.select(ACTIVITY).to_numpy()
    activity = np.clip(activity, bundle["clip_low"], bundle["clip_high"])
    activity = (
        bundle["activity_scaler"].transform(activity) / bundle["activity_divisor"]
    )
    shares = np.sqrt(rows.select(bundle["share_columns"]).to_numpy())
    shares = (shares - bundle["share_mean"]) / bundle["share_divisor"]
    return np.ascontiguousarray(np.column_stack((activity, shares)))


def fit_segments(rows, category_ids):
    if rows.height < N_SEGMENTS:
        raise ValueError(
            f"Для {N_SEGMENTS} сегментов недостаточно клиентов с историей."
        )
    share_columns = [f"share_{cat}" for cat in category_ids]
    shares = rows.select(share_columns).to_numpy()
    if not np.allclose(shares.sum(axis=1), 1):
        raise ValueError("Доли покупок клиента должны суммироваться в единицу.")
    sqrt_shares = np.sqrt(shares)
    activity = rows.select(ACTIVITY).to_numpy()
    low, high = np.quantile(activity, [0.01, 0.99], axis=0)
    scaler = StandardScaler().fit(np.clip(activity, low, high))
    bundle = {
        "share_columns": share_columns,
        "clip_low": low,
        "clip_high": high,
        "activity_scaler": scaler,
        "activity_divisor": float(np.sqrt(np.count_nonzero(scaler.var_))) or 1.0,
        "share_mean": sqrt_shares.mean(axis=0),
        "share_divisor": float(np.sqrt(sqrt_shares.var(axis=0).sum())) or 1.0,
    }
    with threadpool_limits(limits=4):
        model = KMeans(n_clusters=N_SEGMENTS, n_init=20, random_state=SEED).fit(
            segment_matrix(rows, bundle)
        )
    if np.unique(model.labels_).size != N_SEGMENTS:
        raise ValueError("KMeans не нашёл 10 различных групп.")
    members = rows.select("user_id").with_columns(
        pl.Series("segment_id", model.labels_, dtype=pl.Int32)
    )
    return members, bundle | {"kmeans": model}


def feature_builder(prepared: Path, history_months, category_ids):
    def scan(name):
        return pl.scan_parquet(prepared / f"{name}.parquet")

    history = scan("features_2024")
    shares = scan("category_features_2024")
    organic = scan("baseline_budget")
    monthly = scan("monthly").filter(pl.col("month").is_in(history_months))
    same_month = monthly.select(
        *USER_CATEGORY,
        pl.col("month").str.slice(5, 2).cast(pl.Int8).alias("month_number"),
        pl.col("gross_rub").alias("same_month_rub"),
    )
    eligible = monthly.filter(pl.col("category_id").is_in(category_ids))
    q4 = pl.col("month").str.slice(5, 2) >= "10"
    category_behavior = (
        eligible.filter(pl.col("n_clean_purchases") > 0)
        .group_by(*USER_CATEGORY)
        .agg(
            pl.sum("n_clean_purchases").log1p().alias("category_log_count"),
            pl.len().alias("category_active_months"),
            (
                pl.col("clean_gross_rub").filter(q4).sum()
                / pl.col("clean_gross_rub").sum()
            ).alias("category_q4_share"),
        )
    )
    user_behavior = (
        eligible.group_by("user_id", "month")
        .agg(pl.sum("clean_gross_rub", "refund_rub", "gross_rub"))
        .group_by("user_id")
        .agg(
            (
                pl.col("clean_gross_rub").pow(2).sum()
                / pl.col("clean_gross_rub").sum().pow(2)
            ).alias("month_hhi"),
            (
                pl.col("clean_gross_rub").filter(q4).sum()
                / pl.col("clean_gross_rub").sum()
            ).alias("q4_share"),
            (pl.col("refund_rub").sum() / pl.col("gross_rub").sum()).alias(
                "refund_ratio"
            ),
        )
    )

    def build(rows):
        frame = (
            rows.with_columns(
                pl.col("month").str.slice(5, 2).cast(pl.Int8).alias("month_number")
            )
            .join(history, on="user_id", how="inner")
            .join(shares, on=USER_CATEGORY, how="left")
            .join(organic, on=USER_CATEGORY, how="left")
            .join(same_month, on=[*USER_CATEGORY, "month_number"], how="left")
            .join(user_behavior, on="user_id", how="left")
            .join(category_behavior, on=USER_CATEGORY, how="left")
            .with_columns(
                pl.col("category_id").cast(pl.String).alias("category"),
                pl.col("has_baseline").cast(pl.Int8),
                pl.col("spend_share", *CATEGORY_BEHAVIOR).fill_null(0),
                pl.col(USER_BEHAVIOR).fill_nan(0).fill_null(0),
                pl.col("mean_monthly_gross_rub")
                .fill_null(0)
                .log1p()
                .alias("log_category_2024"),
                pl.col("same_month_rub")
                .fill_null(0)
                .log1p()
                .alias("log_same_month_2024"),
            )
            .sort(PANEL_KEY)
            .collect(engine="streaming")
        )
        return pd.DataFrame(frame.to_dict(as_series=False))

    return build
