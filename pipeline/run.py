"""Train KMeans and CatBoost, optimize the offer portfolio, and build submission.csv."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import polars as pl
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from .check_submission import validate_submission
from .features import (
    MODEL_FEATURES,
    N_SEGMENTS,
    SEED,
    feature_builder,
    fit_segments,
    segment_matrix,
    wide_shares,
)
from .optimize_cashback import (
    ACTION_KEY,
    allowed_rates,
    build_candidates,
    make_submission,
    optimize,
)
from .prepare_data import PANEL_KEY, ROOT, month_range, prepare

TARGET_SCALE = 1000.0
CASHBACK_WEIGHT = 0.7
MIN_ROWS = 300
MODEL_PARAMS = {
    "iterations": 121,
    "depth": 6,
    "learning_rate": 0.10,
    "random_seed": SEED,
    "thread_count": 4,
    "verbose": False,
    "allow_writing_files": False,
    "loss_function": "Tweedie:variance_power=1.5",
}


def predict(model, rows):
    values = (
        model.predict(
            rows[MODEL_FEATURES],
            prediction_type="Exponent",
            thread_count=MODEL_PARAMS["thread_count"],
        )
        * TARGET_SCALE
    )
    if not np.isfinite(values).all():
        raise ValueError("CatBoost выдал некорректный прогноз.")
    return np.maximum(values, 0.0)


def forecast(model, grid, members, allowed):
    baseline = predict(model, grid)
    actions = []
    for rate in sorted(allowed["rate_pct"].unique()):
        categories = allowed.filter(pl.col("rate_pct") == rate)["category_id"].to_list()
        mask = grid.category_id.isin(categories)
        rows = grid.loc[mask].assign(rate_pct=rate)
        actions.append(
            pl.DataFrame(
                {
                    "user_id": rows.user_id.to_numpy(),
                    "category_id": rows.category_id.to_numpy(),
                    "rate_pct": np.full(rows.shape[0], rate),
                    "spend_without_rub": baseline[mask],
                    "spend_with_rub": predict(model, rows),
                }
            )
            .join(members, on="user_id")
            .group_by(*ACTION_KEY)
            .agg(pl.sum("spend_without_rub", "spend_with_rub"))
        )
    if not actions:
        raise ValueError("Нет разрешённых комбинаций категории и ставки.")
    return pl.concat(actions)


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run():
    data = ROOT / "data"
    rules_path = ROOT / "offer_rules.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    months = month_range(rules["months"]["evaluation"])
    with TemporaryDirectory(prefix=".cashback-run-", dir=ROOT) as stage:
        stage = Path(stage)
        prepared, models, results = (
            stage / name for name in ("prepared", "models", "results")
        )
        models.mkdir()
        results.mkdir()
        print("Подготовка данных из CSV", flush=True)
        summary = prepare(data, rules_path, prepared)
        categories = pl.read_parquet(prepared / "categories.parquet")
        rates = allowed_rates(categories, rules["rate_grid_pct"])
        category_ids = (
            categories.filter(pl.col("eligible") == 1)["category_id"].sort().to_list()
        )
        history = pl.scan_parquet(prepared / "features_2024.parquet")
        shares = pl.scan_parquet(prepared / "category_features_2024.parquet")
        organic = pl.scan_parquet(prepared / "baseline_budget.parquet")

        segment_rows = wide_shares(history, shares, category_ids)
        members, kmeans_bundle = fit_segments(segment_rows, category_ids)
        panel = pl.scan_parquet(prepared / "campaign_panel.parquet").join(
            members.select("user_id").lazy(), on="user_id", how="semi"
        )
        supported = (
            panel.filter(pl.col("rate_pct") > 0)
            .group_by("category_id", "rate_pct")
            .agg(pl.len().alias("assigned"), pl.col("month").n_unique().alias("months"))
            .filter((pl.col("assigned") >= 15) & (pl.col("months") >= 3))
            .select("category_id", "rate_pct")
            .collect()
        )
        build_features = feature_builder(
            prepared, summary["history_months"], category_ids
        )
        train = build_features(panel.select(*PANEL_KEY, "rate_pct", "gross_rub"))
        if (
            train.empty
            or train.duplicated(PANEL_KEY).any()
            or train[MODEL_FEATURES].isna().any().any()
        ):
            raise ValueError("Некорректная панель обучения CatBoost.")
        print(
            f"Обучение Tweedie на {len(train):,} строках, KMeans на {members.height:,} клиентах",
            flush=True,
        )
        model = CatBoostRegressor(cat_features=["category"], **MODEL_PARAMS).fit(
            train[MODEL_FEATURES],
            train.gross_rub.to_numpy() / TARGET_SCALE,
        )
        grid = build_features(
            members.select("user_id")
            .lazy()
            .join(pl.LazyFrame({"category_id": category_ids}), how="cross")
            .join(pl.LazyFrame({"month": months}), how="cross")
        ).assign(rate_pct=0)
        print("Прогноз по всем разрешённым ставкам и оптимизация", flush=True)
        predictions = forecast(model, grid, members, rates)
        candidates = build_candidates(
            predictions,
            members,
            organic,
            rates,
            len(months),
            cashback_weight=CASHBACK_WEIGHT,
        )
        allowed_for_optimizer = candidates.join(
            supported, on=["category_id", "rate_pct"], how="semi"
        )
        budget = summary["budget_rub"]
        max_categories = rules["max_categories_per_client_month"]
        policy = optimize(
            allowed_for_optimizer,
            budget=budget,
            max_categories=max_categories,
            min_rows=MIN_ROWS,
        )
        submission = make_submission(
            policy, members, months, min_rows=MIN_ROWS, max_categories=max_categories
        )
        users = history.select("user_id").collect()
        cost = validate_submission(submission, users, rates, organic, rules, budget)
        if not np.isclose(cost, policy["budget_cost_rub"].sum(), rtol=0, atol=1e-5):
            raise RuntimeError("Бюджет портфеля не совпал с бюджетом посылки.")

        model_path = models / "tweedie.cbm"
        kmeans_path = models / "kmeans.joblib"
        model.save_model(str(model_path))
        joblib.dump(kmeans_bundle, kmeans_path)
        reloaded = CatBoostRegressor().load_model(str(model_path))
        sample = grid.head(100)
        np.testing.assert_allclose(
            predict(reloaded, sample), predict(model, sample), rtol=0, atol=0
        )
        restored = joblib.load(kmeans_path)
        with threadpool_limits(limits=4):
            labels = restored["kmeans"].predict(segment_matrix(segment_rows, restored))
        np.testing.assert_array_equal(labels, members["segment_id"].to_numpy())
        write_json(
            models / "metadata.json",
            {
                "segment_count": N_SEGMENTS,
                "segment_seed": SEED,
                "catboost_features": MODEL_FEATURES,
                "catboost_categorical_features": ["category"],
                "catboost_prediction_type": "Exponent",
                "catboost_target_scale": TARGET_SCALE,
                "catboost_parameters": MODEL_PARAMS,
                "campaign_months": summary["campaign_months"],
                "evaluation_months": months,
            },
        )

        segments = (
            users.join(members, on="user_id", how="left", validate="1:1")
            .with_columns(pl.col("segment_id").fill_null(-1))
            .with_columns(
                pl.when(pl.col("segment_id") == -1)
                .then(pl.lit("Без покупательской истории"))
                .otherwise(pl.format("Сегмент {}", pl.col("segment_id")))
                .alias("segment_name")
            )
            .sort("user_id")
        )
        offers = (
            candidates.join(
                policy.select(*ACTION_KEY).with_columns(
                    pl.lit(True).alias("is_selected")
                ),
                on=ACTION_KEY,
                how="left",
                validate="1:1",
            )
            .select(
                *ACTION_KEY,
                pl.col("spend_without_rub").alias("baseline_spend"),
                pl.col("spend_with_rub").alias("predicted_spend"),
                pl.col("incremental_profit_rub").alias("incremental_profit"),
                pl.col("budget_cost_rub").alias("budget_cost"),
                pl.col("expected_cashback_rub").alias("expected_cashback"),
                pl.col("is_selected").fill_null(False),
            )
            .sort(ACTION_KEY)
        )
        if (
            offers.height != N_SEGMENTS * rates.height
            or offers["is_selected"].sum() != policy.height
        ):
            raise RuntimeError("Экспорт предложений неполный.")
        segments.write_parquet(results / "segments.parquet")
        offers.write_parquet(results / "offers.parquet")
        metrics = {
            "evaluation_months": months,
            "segments": N_SEGMENTS,
            "clients_without_history": users.height - members.height,
            "training_rows": len(train),
            "submission_rows": submission.height,
            "clients_with_offers": submission["user_id"].n_unique(),
            "candidate_actions": candidates.height,
            "selected_actions": policy.height,
            "budget_limit_rub": budget,
            "budget_cost_rub": cost,
            "predicted_score_rub": policy["expected_score_rub"].sum(),
            "predicted_profit_rub": policy["incremental_profit_rub"].sum(),
            "expected_cashback_rub": policy["expected_cashback_rub"].sum(),
        }
        write_json(results / "metrics.json", metrics)
        submission.write_csv(stage / "submission.csv", separator=";")

        for source, target in (
            (prepared, data / "prepared"),
            (models, ROOT / "models"),
            (results, data / "results"),
        ):
            target.mkdir(parents=True, exist_ok=True)
            for artifact in source.iterdir():
                artifact.replace(target / artifact.name)
        (stage / "submission.csv").replace(ROOT / "submission.csv")
    return metrics


def main():
    metrics = run()
    print(
        f"submission.csv: {metrics['submission_rows']:,} строк. "
        f"Score {metrics['predicted_score_rub']:,.2f} ₽. "
        f"Полная прибыль {metrics['predicted_profit_rub']:,.2f} ₽."
    )


if __name__ == "__main__":
    main()
