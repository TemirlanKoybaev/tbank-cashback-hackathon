import json
from pathlib import Path

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJECT_ROOT / "data" / "dashboard_demo"
RULES_PATH = PROJECT_ROOT / "offer_rules.json"
REQUIRED_COLUMNS = {
    "segments.parquet": {"user_id", "segment_id", "age", "annual_income_rub", "monthly_spend_rub"},
    "offers.parquet": {
        "segment_id", "category_id", "rate_pct", "spend_without_cashback_rub",
        "spend_with_cashback_rub", "incremental_profit_rub", "budget_cost_rub",
        "cashback_payout_rub", "is_selected",
    },
    "history.parquet": {"month", "segment_id", "category_id", "turnover_rub", "cashback_paid_rub", "n_tx"},
}


def read_rules() -> dict:
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def read_table(directory: Path, filename: str) -> pl.DataFrame:
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    table = pl.read_parquet(path)
    missing = REQUIRED_COLUMNS[filename] - set(table.columns)
    if missing:
        raise ValueError(f"{filename}: отсутствуют колонки {', '.join(sorted(missing))}")
    return table


def baseline_history(history: pl.DataFrame, rules: dict) -> pl.DataFrame:
    first_month, last_month = rules["months"]["history_free"]
    month = pl.col("month").cast(pl.String).str.slice(0, 7)
    return history.filter(month.is_between(pl.lit(first_month), pl.lit(last_month)))


def budget_limit(history: pl.DataFrame, eligible_categories: pl.Series, rules: dict) -> float:
    eligible = (
        pl.col("eligible") == 1
        if "eligible" in history.columns
        else pl.col("category_id").is_in(eligible_categories.implode())
    )
    annual_turnover = baseline_history(history, rules).filter(eligible)["turnover_rub"].sum()
    return annual_turnover / 12 * rules["evaluation_horizon_months"] * rules["budget_share_of_organic_spend"]
