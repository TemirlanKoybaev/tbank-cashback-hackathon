"""Validate the monthly submission and independently recalculate nominal budget."""

import argparse
import json
from pathlib import Path

import polars as pl

from .optimize_cashback import SUBMISSION_COLUMNS, SUBMISSION_KEY, allowed_rates
from .prepare_data import ROOT, month_range, scan, scan_transactions


def validate_submission(submission, users, rates, organic, rules, budget):
    months = month_range(rules["months"]["evaluation"])
    if (
        submission.columns != SUBMISSION_COLUMNS
        or submission.height < 300
        or submission.null_count().row(0) != (0,) * len(SUBMISSION_COLUMNS)
        or submission.select(SUBMISSION_KEY).unique().height != submission.height
        or not submission["month"].is_in(months).all()
    ):
        raise ValueError(
            "Проверьте схему CSV, месяцы, минимум 300 строк и уникальность ключей."
        )
    if (
        submission.group_by("user_id", "month").len()["len"].max()
        > rules["max_categories_per_client_month"]
    ):
        raise ValueError("Превышено число категорий на клиента и месяц.")
    if not submission.join(users, on="user_id", how="anti").is_empty():
        raise ValueError("В посылке неизвестный user_id.")
    if not submission.join(
        rates, on=["category_id", "rate_pct"], how="anti"
    ).is_empty():
        raise ValueError("В посылке недопустимая категория или ставка.")
    cost = (
        submission.lazy()
        .join(organic, on=["user_id", "category_id"], how="left")
        .select(
            (
                pl.col("mean_monthly_gross_rub").fill_null(0) * pl.col("rate_pct") / 100
            ).sum()
        )
        .collect()
        .item()
    )
    if cost > budget + max(1e-6, budget * 1e-9):
        raise ValueError(f"Превышен бюджет: {cost:.2f} ₽ из {budget:.2f} ₽.")
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "submission", type=Path, nargs="?", default=ROOT / "submission.csv"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--rules", type=Path, default=ROOT / "offer_rules.json")
    args = parser.parse_args()
    try:
        rules = json.loads(args.rules.read_text(encoding="utf-8"))
        categories = scan(args.data, "categories", {"category_id": pl.Int64}).collect()
        rates = allowed_rates(categories, rules["rate_grid_pct"])
        users = (
            scan(args.data, "users", {"user_id": pl.Int64}).select("user_id").collect()
        )
        months = month_range(rules["months"]["history_free"])
        organic = (
            scan_transactions(args.data)
            .filter(pl.col("month").is_in(months) & (pl.col("amount_rub") > 0))
            .join(
                categories.filter(pl.col("eligible") == 1).select("category_id").lazy(),
                on="category_id",
                how="semi",
            )
            .group_by("user_id", "category_id")
            .agg(
                (pl.col("amount_rub").sum() / len(months)).alias(
                    "mean_monthly_gross_rub"
                )
            )
            .collect(engine="streaming")
        )
        budget = (
            organic["mean_monthly_gross_rub"].sum()
            * rules["evaluation_horizon_months"]
            * rules["budget_share_of_organic_spend"]
        )
        submission = pl.read_csv(args.submission, separator=";")
        cost = validate_submission(
            submission, users, rates, organic.lazy(), rules, budget
        )
    except (ValueError, OSError, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"{error}\n")
    print(
        f"Проверено {submission.height:,} строк. Бюджет {cost:,.2f} ₽ из {budget:,.2f} ₽."
    )


if __name__ == "__main__":
    main()
