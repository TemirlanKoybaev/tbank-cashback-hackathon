"""Build purchase history, baseline features, budget inputs, and campaign data."""

import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
PANEL_KEY = ["user_id", "month", "category_id"]
METRICS = [
    "n_operations",
    "n_purchases",
    "n_clean_purchases",
    "n_refunds",
    "gross_rub",
    "clean_gross_rub",
    "refund_rub",
    "cashback_rub",
]
TX_SCHEMA = {
    "tx_id": pl.Int64,
    "user_id": pl.Int64,
    "card_index": pl.Int64,
    "ts": pl.String,
    "amount_rub": pl.Float64,
    "cashback_rub": pl.Float64,
    "mcc": pl.Int64,
    "category_id": pl.Int64,
    "error": pl.String,
}


def scan(data_dir: Path, name: str, schema: dict) -> pl.LazyFrame:
    return pl.scan_csv(data_dir / f"{name}.csv", separator=";", schema_overrides=schema)


def month_range(bounds: list[str]) -> list[str]:
    start, end = (date.fromisoformat(f"{month}-01") for month in bounds)
    return (
        pl.date_range(start, end, interval="1mo", eager=True)
        .dt.strftime("%Y-%m")
        .to_list()
    )


def require_empty(query: pl.LazyFrame, message: str) -> None:
    if not query.limit(1).collect(engine="streaming").is_empty():
        raise ValueError(message)


def check_key(frame: pl.LazyFrame, keys: list[str], table: str) -> None:
    invalid = (
        frame.group_by(keys)
        .len()
        .filter((pl.col("len") != 1) | pl.any_horizontal(pl.col(keys).is_null()))
    )
    require_empty(invalid, f"{table}: пустой или повторяющийся ключ {keys}")


def scan_transactions(data_dir: Path) -> pl.LazyFrame:
    return scan(data_dir, "transactions", TX_SCHEMA).with_columns(
        pl.col("ts")
        .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M")
        .dt.strftime("%Y-%m")
        .alias("month"),
        pl.col("error").fill_null("").str.strip_chars().ne("").alias("has_error"),
    )


def validate_transactions(
    tx: pl.LazyFrame,
    users: pl.LazyFrame,
    categories: pl.LazyFrame,
    data_dir: Path,
    months: list[str],
) -> int:
    card_key = ["user_id", "card_index"]
    cards = scan(data_dir, "cards", {name: pl.Int64 for name in card_key}).select(
        card_key
    )
    mcc = scan(
        data_dir, "mcc_catalog", {"mcc": pl.Int64, "category_id": pl.Int64}
    ).select("mcc", "category_id")
    check_key(cards, card_key, "cards")
    check_key(mcc, ["mcc"], "mcc_catalog")
    require_empty(
        cards.join(users, on="user_id", how="anti"), "В cards есть неизвестный клиент"
    )
    require_empty(
        mcc.join(categories, on="category_id", how="anti"),
        "В mcc_catalog есть неизвестная категория",
    )

    audit = (
        tx.join(
            cards.with_columns(pl.lit(True).alias("known_card")),
            on=card_key,
            how="left",
        )
        .join(
            categories.select("category_id").with_columns(
                pl.lit(True).alias("known_category")
            ),
            on="category_id",
            how="left",
        )
        .join(mcc.rename({"category_id": "mcc_category"}), on="mcc", how="left")
        .select(
            pl.len().alias("rows"),
            pl.col("tx_id").drop_nulls().n_unique().alias("unique_ids"),
            (~pl.col("month").is_in(months).fill_null(False))
            .sum()
            .alias("invalid_month"),
            (~pl.col("amount_rub").is_finite().fill_null(False))
            .sum()
            .alias("invalid_amount"),
            (~pl.col("cashback_rub").is_finite().fill_null(False))
            .sum()
            .alias("invalid_cashback"),
            pl.col("known_card").null_count().alias("unknown_card"),
            pl.col("known_category").null_count().alias("unknown_category"),
            pl.col("mcc_category").null_count().alias("unknown_mcc"),
            (pl.col("category_id") != pl.col("mcc_category"))
            .sum()
            .alias("mcc_mismatch"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    rows = audit.pop("rows")
    audit["invalid_ids"] = rows - audit.pop("unique_ids")
    invalid = {name: count for name, count in audit.items() if count}
    if invalid:
        raise ValueError(f"transactions: {invalid}")
    return rows


def aggregate_monthly(tx: pl.LazyFrame) -> pl.LazyFrame:
    amount = pl.col("amount_rub")
    purchase = amount > 0
    refund = amount < 0
    clean_purchase = purchase & ~pl.col("has_error")
    return tx.group_by(PANEL_KEY).agg(
        pl.len().alias("n_operations"),
        purchase.sum().alias("n_purchases"),
        clean_purchase.sum().alias("n_clean_purchases"),
        refund.sum().alias("n_refunds"),
        amount.filter(purchase).sum().alias("gross_rub"),
        amount.filter(clean_purchase).sum().alias("clean_gross_rub"),
        (-amount.filter(refund)).sum().alias("refund_rub"),
        pl.col("cashback_rub").sum(),
    )


def baseline_tables(
    history: pl.LazyFrame,
    users: pl.LazyFrame,
    n_months: int,
) -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    user_category = ["user_id", "category_id"]
    budget = (
        history.filter(pl.col("n_purchases") > 0)
        .group_by(user_category)
        .agg(
            (pl.col("gross_rub").sum() / n_months).alias("mean_monthly_gross_rub"),
        )
    )
    clean = (
        history.filter(pl.col("n_clean_purchases") > 0)
        .group_by(user_category)
        .agg(
            pl.sum("clean_gross_rub", "n_clean_purchases"),
        )
    )
    activity = clean.group_by("user_id").agg(
        pl.col("clean_gross_rub").sum().log1p().alias("log_spend"),
        pl.col("n_clean_purchases").sum().log1p().alias("log_purchases"),
        pl.len().alias("active_categories"),
    )
    features = (
        users.join(activity, on="user_id", how="left")
        .with_columns(
            pl.col("active_categories").is_not_null().alias("has_baseline"),
            pl.col("log_spend", "log_purchases", "active_categories").fill_null(0),
        )
        .select(
            "user_id", "has_baseline", "log_spend", "log_purchases", "active_categories"
        )
    )
    category_features = clean.select(
        *user_category,
        (
            pl.col("clean_gross_rub") / pl.col("clean_gross_rub").sum().over("user_id")
        ).alias("spend_share"),
    )
    return budget, features, category_features


def campaign_panel(
    monthly: pl.LazyFrame,
    users: pl.LazyFrame,
    eligible: pl.LazyFrame,
    offers: pl.LazyFrame,
    months: list[str],
) -> pl.LazyFrame:
    user_months = users.join(pl.LazyFrame({"month": months}), how="cross")
    return (
        user_months.join(eligible, how="cross")
        .join(monthly.filter(pl.col("month").is_in(months)), on=PANEL_KEY, how="left")
        .join(offers, on=PANEL_KEY, how="left")
        .with_columns(pl.col("rate_pct", *METRICS).fill_null(0))
        .with_columns(
            (pl.col("rate_pct") > 0)
            .sum()
            .over("user_id", "month")
            .alias("n_offered_categories"),
        )
        .with_columns(
            (
                pl.col("n_offered_categories")
                - (pl.col("rate_pct") > 0).cast(pl.UInt32)
            ).alias("n_other_offers"),
        )
        .drop("n_offered_categories")
    )


def prepare(data_dir: Path, rules_path: Path, output_dir: Path) -> dict:
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    history_months = month_range(rules["months"]["history_free"])
    campaign_months = month_range(rules["months"]["campaigns"])
    if (
        not history_months
        or not campaign_months
        or not (
            history_months[-1]
            < campaign_months[0]
            <= campaign_months[-1]
            < rules["months"]["evaluation"][0]
        )
    ):
        raise ValueError(
            "Периоды в offer_rules.json должны идти в порядке истории, кампаний и оценки"
        )

    users = scan(data_dir, "users", {"user_id": pl.Int64}).select("user_id")
    categories = scan(
        data_dir,
        "categories",
        {
            "category_id": pl.Int64,
            "name": pl.String,
            "slug": pl.String,
            "eligible": pl.Int64,
            "m_c": pl.Float64,
            "r_max_pct": pl.Int64,
        },
    ).select("category_id", "slug", "name", "eligible", "m_c", "r_max_pct")
    eligible = categories.filter(pl.col("eligible") == 1)
    offers = scan(
        data_dir,
        "offers_log",
        {
            "user_id": pl.Int64,
            "month": pl.String,
            "category_id": pl.Int64,
            "rate_pct": pl.Int64,
        },
    ).select(*PANEL_KEY, "rate_pct")
    check_key(users, ["user_id"], "users")
    check_key(categories, ["category_id"], "categories")
    check_key(offers, PANEL_KEY, "offers_log")
    invalid_offers = offers.join(
        eligible.select("category_id", "r_max_pct"),
        on="category_id",
        how="left",
    ).filter(
        pl.col("r_max_pct").is_null()
        | ~pl.col("month").is_in(campaign_months)
        | ~pl.col("rate_pct").is_in(rules["rate_grid_pct"]).fill_null(False)
        | (pl.col("rate_pct") > pl.col("r_max_pct"))
    )
    require_empty(
        invalid_offers, "offers_log: недопустимая категория, месяц или ставка"
    )
    require_empty(
        offers.join(users, on="user_id", how="anti"),
        "В offers_log есть неизвестный клиент",
    )
    require_empty(
        offers.group_by("user_id", "month")
        .len()
        .filter(pl.col("len") > rules["max_categories_per_client_month"]),
        "offers_log: превышен лимит категорий на клиента и месяц",
    )

    tx = scan_transactions(data_dir)
    n_transactions = validate_transactions(
        tx, users, categories, data_dir, history_months + campaign_months
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".prepare-") as staging:
        prepared = Path(staging) / "prepared"
        prepared.mkdir()
        aggregate_monthly(tx).sink_parquet(
            prepared / "monthly.parquet", engine="streaming"
        )
        monthly = pl.scan_parquet(prepared / "monthly.parquet")
        counts = (
            monthly.select(
                pl.col("n_operations").cast(pl.UInt64).sum().alias("rows"),
                pl.col("cashback_rub")
                .filter(pl.col("month").is_in(history_months))
                .sum()
                .alias("baseline_cashback"),
            )
            .collect(engine="streaming")
            .row(0, named=True)
        )
        if counts["rows"] != n_transactions or counts["baseline_cashback"] != 0:
            raise ValueError(
                "В агрегатах потеряны операции или найден кешбэк в базовом периоде"
            )

        history = monthly.filter(pl.col("month").is_in(history_months)).join(
            eligible.select("category_id"),
            on="category_id",
            how="semi",
        )
        budget, features, category_features = baseline_tables(
            history, users, len(history_months)
        )
        panel = campaign_panel(monthly, users, eligible, offers, campaign_months)
        for name, frame in {
            "categories": categories,
            "baseline_budget": budget,
            "features_2024": features,
            "category_features_2024": category_features,
            "campaign_panel": panel,
        }.items():
            frame.sink_parquet(prepared / f"{name}.parquet", engine="streaming")

        monthly_base = (
            pl.scan_parquet(prepared / "baseline_budget.parquet")
            .select(pl.col("mean_monthly_gross_rub").sum())
            .collect(engine="streaming")
            .item()
        )
        horizon = rules["evaluation_horizon_months"]
        share = rules["budget_share_of_organic_spend"]
        summary = {
            "history_months": history_months,
            "campaign_months": campaign_months,
            "n_transactions": n_transactions,
            "baseline_eligible_gross_rub": monthly_base * len(history_months),
            "mean_monthly_eligible_gross_rub": monthly_base,
            "evaluation_horizon_months": horizon,
            "budget_share": share,
            "budget_rub": monthly_base * horizon * share,
        }
        (prepared / "budget.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        prepared.rename(output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--rules", type=Path, default=ROOT / "offer_rules.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Новый каталог (по умолчанию prepared внутри data-dir)",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or args.data_dir / "prepared"
    if output_dir.exists() or output_dir.is_symlink():
        parser.error(f"Выберите новый --output-dir: {output_dir} уже существует")
    try:
        summary = prepare(args.data_dir, args.rules, output_dir)
    except (ValueError, OSError, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"{error}\n")
    print(
        f"Операций: {summary['n_transactions']:,}. Бюджет: {summary['budget_rub']:,.2f} ₽."
    )
    print(f"Результаты: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
