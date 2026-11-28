import argparse
import math
import random
from pathlib import Path

import polars as pl

from data import DEMO_DIR, baseline_history, budget_limit, read_rules


CATEGORIES = [
    (1, "Супермаркеты", 5, 0.045),
    (2, "Топливо", 5, 0.065),
    (3, "Маркетплейсы", 7, 0.090),
    (4, "Кафе и рестораны", 10, 0.125),
    (5, "Транспорт", 3, 0.086),
    (6, "Аптеки", 5, 0.085),
]
SEGMENTS = [
    (1, "Автомобилисты", 86, 42, 1_320_000, 46_000, (0.36, 0.20, 0.16, 0.10, 0.08, 0.10)),
    (2, "Покупатели онлайн", 68, 30, 1_050_000, 34_000, (0.34, 0.07, 0.22, 0.17, 0.10, 0.10)),
    (3, "Семейные покупатели", 60, 39, 980_000, 30_000, (0.43, 0.13, 0.16, 0.07, 0.07, 0.14)),
    (4, "Городские клиенты", 28, 27, 840_000, 25_000, (0.36, 0.05, 0.16, 0.19, 0.15, 0.09)),
]
AVERAGE_PURCHASES_RUB = (950, 2_300, 1_850, 1_100, 220, 720)
MONTHLY_FACTORS = (0.91, 0.92, 0.98, 1.00, 1.01, 1.02, 1.03, 1.00, 1.02, 1.00, 1.02, 1.09)
SENSITIVITY = {
    1: (0.05, 0.24, 0.10, 0.12, 0.10, 0.12),
    2: (0.07, 0.11, 0.23, 0.15, 0.10, 0.13),
    3: (0.08, 0.11, 0.10, 0.11, 0.10, 0.22),
    4: (0.08, 0.10, 0.13, 0.25, 0.21, 0.12),
}
DEMO_SELECTION = {(1, 2): 1, (2, 3): 1, (3, 6): 1, (4, 4): 2, (4, 5): 1}


def generate_clients() -> pl.DataFrame:
    randomizer = random.Random(2025)
    rows = []
    for segment_id, name, count, age, income, spend, _ in SEGMENTS:
        for _ in range(count):
            rows.append({
                "user_id": len(rows) + 1,
                "segment_id": segment_id,
                "segment_name": name,
                "age": max(18, round(randomizer.gauss(age, 6))),
                "annual_income_rub": max(300_000, round(randomizer.gauss(income, income * 0.18))),
                "monthly_spend_rub": max(8_000, round(randomizer.gauss(spend, spend * 0.15))),
            })
    return pl.DataFrame(rows)


def generate_history(clients: pl.DataFrame) -> pl.DataFrame:
    monthly_spend = dict(clients.group_by("segment_id").agg(pl.col("monthly_spend_rub").sum()).iter_rows())
    rows = []
    for year, last_month in [(2024, 12), (2025, 9)]:
        for month in range(1, last_month + 1):
            for segment_id, _, _, _, _, _, weights in SEGMENTS:
                for index, (category_id, name, _, _) in enumerate(CATEGORIES):
                    organic = monthly_spend[segment_id] * weights[index] * MONTHLY_FACTORS[month - 1]
                    has_campaign = year == 2025 and (month + segment_id + category_id) % 4 == 0
                    turnover = round(organic * (1.10 if has_campaign else 1.0), 2)
                    rows.append({
                        "month": f"{year}-{month:02d}",
                        "segment_id": segment_id,
                        "category_id": category_id,
                        "category_name": name,
                        "eligible": 1,
                        "turnover_rub": turnover,
                        "cashback_paid_rub": round(turnover * 0.006, 2) if has_campaign else 0.0,
                        "n_tx": round(turnover / AVERAGE_PURCHASES_RUB[index]),
                    })
    return pl.DataFrame(rows)


def generate_offers(history: pl.DataFrame, rules: dict) -> pl.DataFrame:
    horizon = rules["evaluation_horizon_months"]
    organic_by_pair = {
        (segment_id, category_id): total
        for segment_id, category_id, total in baseline_history(history, rules)
        .group_by(["segment_id", "category_id"]).agg(pl.col("turnover_rub").sum()).iter_rows()
    }
    rows = []
    for segment_id, _, _, _, _, _, _ in SEGMENTS:
        for index, (category_id, name, max_rate, margin) in enumerate(CATEGORIES):
            pair = (segment_id, category_id)
            baseline = round(organic_by_pair[pair] / 12 * horizon, 2)
            for rate_pct in rules["rate_grid_pct"]:
                if rate_pct > max_rate:
                    continue
                # Deterministic demo values. The team's forecast and selected rates can replace these rows.
                uplift = SENSITIVITY[segment_id][index] * math.log2(1 + rate_pct)
                with_cashback = round(baseline * (1 + uplift), 2)
                incremental_turnover = round(with_cashback - baseline, 2)
                incremental_revenue = round(incremental_turnover * margin, 2)
                payout = round(with_cashback * rate_pct / 100, 2)
                profit = round(incremental_revenue - payout, 2)
                rows.append({
                    "segment_id": segment_id,
                    "category_id": category_id,
                    "category_name": name,
                    "rate_pct": rate_pct,
                    "r_max_pct": max_rate,
                    "spend_without_cashback_rub": baseline,
                    "spend_with_cashback_rub": with_cashback,
                    "incremental_turnover_rub": incremental_turnover,
                    "incremental_bank_revenue_rub": incremental_revenue,
                    "incremental_profit_rub": profit,
                    "budget_cost_rub": round(baseline * rate_pct / 100, 2),
                    "cashback_payout_rub": payout,
                    "roi": round(profit / payout, 4),
                    "is_selected": DEMO_SELECTION.get(pair) == rate_pct,
                })
    return pl.DataFrame(rows)


def generate(directory: Path) -> None:
    rules = read_rules()
    clients = generate_clients()
    history = generate_history(clients)
    offers = generate_offers(history, rules)
    selected = offers.filter(pl.col("is_selected"))
    limit = budget_limit(history, offers["category_id"].unique(), rules)
    cost = selected["budget_cost_rub"].sum()
    if cost > limit or (selected.group_by("segment_id").len()["len"] > rules["max_categories_per_client_month"]).any():
        raise ValueError("Демонстрационные предложения нарушают ограничения задания")

    submission = (
        clients.select("user_id", "segment_id")
        .join(selected.select("segment_id", "category_id", "rate_pct"), on="segment_id", how="inner")
        .select("user_id", "category_id", "rate_pct")
        .sort("user_id", "category_id")
    )
    directory.mkdir(parents=True, exist_ok=True)
    clients.write_parquet(directory / "segments.parquet")
    offers.write_parquet(directory / "offers.parquet")
    history.write_parquet(directory / "history.parquet")
    submission.write_csv(directory / "submission.csv", separator=";")
    print(f"{directory}: {clients.height} клиентов, {selected.height} условий, {submission.height} строк сдачи")
    print(f"Бюджет: {cost:,.2f} из {limit:,.2f} ₽ ({cost / limit:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сгенерировать четыре файла для демоверсии дашборда")
    parser.add_argument("--output-dir", type=Path, default=DEMO_DIR)
    generate(parser.parse_args().output_dir)
