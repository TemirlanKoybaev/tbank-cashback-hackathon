import json
import math
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from data import PROJECT_ROOT


TEAM_DIR = PROJECT_ROOT / "data" / "dashboard_team"
PIPELINE_DIR = PROJECT_ROOT / "data" / "prepared"
SUBMISSION_COLUMNS = ["user_id", "category_id", "rate_pct"]


@dataclass(frozen=True)
class TeamData:
    history: pl.DataFrame
    offers: pl.DataFrame
    user_count: int
    budget: float
    submission: pl.DataFrame


def results_directory(directory: Path) -> Path:
    return PIPELINE_DIR.parent / "results" if directory == PIPELINE_DIR else directory


def default_team_directory() -> Path:
    results = results_directory(PIPELINE_DIR)
    if all(path.is_file() for path in (PIPELINE_DIR / "monthly.parquet", results / "segments.parquet",
                                      results / "offers.parquet", PROJECT_ROOT / "submission.csv")):
        return PIPELINE_DIR
    return TEAM_DIR


def quarterly_submission(submission: pl.DataFrame, rules: dict) -> pl.DataFrame:
    missing = set(SUBMISSION_COLUMNS) - set(submission.columns)
    if missing or any(submission.null_count().row(0)):
        raise ValueError("В CSV рекомендаций отсутствуют обязательные колонки или есть пустые значения.")

    if "month" in submission.columns:
        start, end = rules["months"]["evaluation"]
        months = submission["month"].unique().sort().to_list()
        year, month = map(int, start.split("-"))
        expected = [f"{year + offset // 12:04d}-{offset % 12 + 1:02d}"
                    for offset in range(month - 1, month - 1 + rules["evaluation_horizon_months"])]
        if months != expected or expected[-1] != end:
            raise ValueError("Месяцы в рекомендациях не совпадают с кварталом из правил.")
        first_month = submission.filter(pl.col("month") == start).select(SUBMISSION_COLUMNS).sort(SUBMISSION_COLUMNS)
        for month in months[1:]:
            current = submission.filter(pl.col("month") == month).select(SUBMISSION_COLUMNS).sort(SUBMISSION_COLUMNS)
            if not current.equals(first_month):
                raise ValueError("Рекомендации различаются по месяцам. Свернуть их в квартальный CSV нельзя.")
        submission = first_month

    submission = submission.select(SUBMISSION_COLUMNS).sort("user_id", "category_id")
    if submission.select("user_id", "category_id").is_duplicated().any():
        raise ValueError("В квартальном CSV повторяются пары клиента и категории.")
    if submission.group_by("user_id").len().filter(pl.col("len") > rules["max_categories_per_client_month"]).height:
        raise ValueError("У клиента больше категорий, чем разрешено правилами.")
    return submission


def read_team_data(directory: Path, rules: dict) -> TeamData:
    users = pl.read_parquet(directory / "features_2024.parquet", columns=["user_id"])
    categories = pl.read_parquet(directory / "categories.parquet").select(
        "category_id", pl.col("name").alias("category_label"), "eligible", "r_max_pct",
    )
    baseline = pl.read_parquet(directory / "baseline_budget.parquet")
    history = (
        pl.scan_parquet(directory / "monthly.parquet")
        .group_by("month", "category_id")
        .agg(pl.col("gross_rub").sum().alias("turnover_rub"),
             pl.col("cashback_rub").sum().alias("cashback_paid_rub"),
             pl.col("n_purchases").sum().alias("n_tx"))
        .join(categories.lazy(), on="category_id", how="left")
        .with_columns(pl.lit("Все клиенты").alias("segment_label"))
        .collect()
    )
    results = results_directory(directory)
    segment_path = results / "segments.parquet"
    offer_path = results / "offers.parquet"
    if segment_path.is_file() and offer_path.is_file():
        members = pl.read_parquet(segment_path).select("user_id", "segment_id")
        selected = pl.read_parquet(offer_path).filter(pl.col("is_selected").cast(pl.Boolean))
        cost_column = "budget_cost" if "budget_cost" in selected.columns else "budget_cost_rub"
        selected = selected.select("segment_id", "category_id", "rate_pct", pl.col(cost_column).alias("budget_cost"))
        if selected.join(members.select("segment_id").unique(), on="segment_id", how="anti").height:
            raise ValueError("В выбранных предложениях есть неизвестные сегменты.")
        raw_submission = members.join(selected.drop("budget_cost"), on="segment_id").select(SUBMISSION_COLUMNS)
    else:
        selected = None
        raw_submission = pl.read_csv(directory / "submission.csv", separator=";")
    submission = quarterly_submission(raw_submission, rules)
    if directory == PIPELINE_DIR:
        exported = quarterly_submission(pl.read_csv(PROJECT_ROOT / "submission.csv", separator=";"), rules)
        if not exported.equals(submission):
            raise ValueError("CSV пайплайна и выбранные им ставки содержат разные назначения.")
    if submission.join(users, on="user_id", how="anti").height:
        raise ValueError("В рекомендациях есть клиенты, отсутствующие в данных команды.")

    offers = submission.join(categories, on="category_id", how="left", validate="m:1")
    invalid = ((pl.col("eligible").fill_null(0) != 1)
               | ~pl.col("rate_pct").is_in(rules["rate_grid_pct"])
               | (pl.col("rate_pct") > pl.col("r_max_pct")))
    if offers.filter(invalid).height:
        raise ValueError("В рекомендациях есть запрещённые категории или ставки.")

    horizon = rules["evaluation_horizon_months"]
    offers = offers.join(baseline, on=["user_id", "category_id"], how="left", validate="m:1").with_columns(
        (pl.col("mean_monthly_gross_rub").fill_null(0) * horizon * pl.col("rate_pct") / 100).alias("budget_cost_rub"),
    )
    if selected is not None and not math.isclose(offers["budget_cost_rub"].sum(), selected["budget_cost"].sum(), abs_tol=0.01):
        raise ValueError("Стоимость финальных предложений отличается от расчёта по базовым расходам клиентов.")
    eligible_baseline = baseline.join(categories.filter(pl.col("eligible") == 1), on="category_id", how="semi")
    budget = eligible_baseline["mean_monthly_gross_rub"].sum() * horizon * rules["budget_share_of_organic_spend"]
    declared = json.loads((directory / "budget.json").read_text(encoding="utf-8-sig"))["budget_rub"]
    if not math.isclose(budget, declared, rel_tol=1e-8, abs_tol=0.01):
        raise ValueError("Расчётный лимит из расходов за 2024 год отличается от budget.json.")
    return TeamData(history, offers, users["user_id"].n_unique(), budget, submission)
