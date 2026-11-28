from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from data import DEMO_DIR, read_table
from team_data import PIPELINE_DIR, TeamData, results_directory


SEGMENT_PROFILES = {
    "0": (237, "Путешествия и связь", "Путешествия и связь при невысоком обороте."),
    "1": (272, "Путешествия и услуги", "Путешествия и услуги, широкий набор категорий."),
    "2": (171, "Розница и аптеки · высокий оборот", "Розница и аптеки, самый высокий оборот среди сегментов."),
    "3": (123, "Платные дороги", "Платные дороги составляют 33,8% оборота."),
    "4": (71, "Низкая активность", "Самая низкая покупательская активность среди сегментов."),
    "5": (179, "Путешествия, ЖКХ и медицина", "Путешествия, ЖКХ и медицинские услуги."),
    "6": (87, "Такси", "Такси составляет 24,2% оборота."),
    "7": (108, "Рестораны и фастфуд", "Покупки в ресторанах и фастфуде."),
    "8": (50, "АЗС и городской транспорт", "АЗС, магазины у дома и общественный транспорт."),
    "9": (220, "Розница и аптеки · умеренный оборот", "Розница и аптеки при умеренном обороте."),
}


@dataclass(frozen=True)
class Groups:
    members: pl.DataFrame
    history: pl.DataFrame
    assigned: pl.DataFrame
    confirmed: bool
    profiles: dict[str, str] = field(default_factory=dict)

    @property
    def names(self) -> dict[str, str]:
        groups = self.members.select("group_id", "group_name").unique().sort("group_id")
        if self.confirmed:
            groups = groups.sort(pl.col("group_id") == "-1", maintain_order=True)
        return dict(groups.iter_rows())


def load_groups(directory: Path, team: TeamData) -> Groups:
    users = pl.read_parquet(directory / "features_2024.parquet", columns=["user_id"])
    segment_file = results_directory(directory) / "segments.parquet"
    confirmed = segment_file.is_file()
    profiles = {}
    if confirmed:
        members = pl.read_parquet(segment_file).select(
            "user_id", pl.col("segment_id").cast(pl.String).alias("group_id"), pl.col("segment_name").alias("group_name"),
        )
        if (members["user_id"].is_duplicated().any() or any(members.null_count().row(0))
                or not users.sort("user_id").equals(members.select("user_id").sort("user_id"))
                or members.group_by("group_id").agg(pl.col("group_name").n_unique()).filter(pl.col("group_name") > 1).height):
            raise ValueError("В segments.parquet нужна одна запись с названием сегмента для каждого клиента.")
        if directory == PIPELINE_DIR:
            counts = dict(members.filter(pl.col("group_id") != "-1").group_by("group_id").len().iter_rows())
            if counts == {key: count for key, (count, _, _) in SEGMENT_PROFILES.items()}:
                labels = {key: name for key, (_, name, _) in SEGMENT_PROFILES.items()}
                profiles = {key: detail for key, (_, _, detail) in SEGMENT_PROFILES.items()}
                members = members.with_columns(pl.col("group_id").replace_strict(labels, default=pl.col("group_name")).alias("group_name"))
    else:
        signatures = (
            team.submission.sort("user_id", "category_id", "rate_pct")
            .with_columns(pl.concat_str("category_id", "rate_pct", separator=":").alias("item"))
            .group_by("user_id").agg(pl.col("item").str.join("|").alias("signature"))
        )
        bundles = signatures.group_by("signature").len().sort(["len", "signature"], descending=[True, False]).with_row_index("number", offset=1)
        bundles = bundles.select("signature", pl.col("number").cast(pl.String).alias("group_id"),
                                 (pl.lit("Набор ") + pl.col("number").cast(pl.String)).alias("group_name"))
        members = users.join(signatures, on="user_id", how="left").join(bundles, on="signature", how="left").select(
            "user_id", pl.col("group_id").fill_null("unassigned"), pl.col("group_name").fill_null("Без предложений"),
        )

    labels = team.history.select("category_id", "category_label").drop_nulls().unique("category_id")
    history = (
        pl.scan_parquet(directory / "monthly.parquet").join(members.lazy(), on="user_id")
        .group_by("month", "group_id", "group_name", "category_id")
        .agg(pl.col("gross_rub").sum().alias("turnover_rub"), pl.col("cashback_rub").sum().alias("cashback_paid_rub"),
             pl.col("n_purchases").sum().alias("n_tx"))
        .join(labels.lazy(), on="category_id", how="left")
        .with_columns(pl.col("category_label").fill_null("Без категории"))
        .collect()
    )
    assigned = team.offers.join(members, on="user_id", validate="m:1")
    return Groups(members, history, assigned, confirmed, profiles)


def demo_groups() -> Groups:
    members = read_table(DEMO_DIR, "segments.parquet").select(
        "user_id", pl.col("segment_id").cast(pl.String).alias("group_id"), pl.col("segment_name").alias("group_name"),
    )
    history = (
        read_table(DEMO_DIR, "history.parquet").rename({"category_name": "category_label"})
        .with_columns(pl.col("segment_id").cast(pl.String).alias("group_id"))
        .join(members.select("group_id", "group_name").unique(), on="group_id", validate="m:1")
    )
    selected = read_table(DEMO_DIR, "offers.parquet").filter(pl.col("is_selected")).rename({"category_name": "category_label"})
    assigned = selected.with_columns(pl.col("segment_id").cast(pl.String).alias("group_id"))
    return Groups(members, history, assigned, False)


def baseline_history(groups: Groups) -> pl.DataFrame:
    return groups.history.filter(pl.col("month").str.starts_with("2024"))


def load_candidates(directory: Path, groups: Groups) -> pl.DataFrame | None:
    path = results_directory(directory) / "offers.parquet"
    if not groups.confirmed or not path.is_file():
        return None
    candidates = pl.read_parquet(path)
    synonyms = {"baseline_spend": "spend_without_cashback_rub", "predicted_spend": "spend_with_cashback_rub",
                "incremental_profit": "incremental_profit_rub", "budget_cost": "budget_cost_rub",
                "expected_cashback": "cashback_payout_rub"}
    candidates = candidates.rename({old: new for old, new in synonyms.items() if old in candidates.columns and new not in candidates.columns})
    required = {"segment_id", "category_id", "rate_pct", "spend_without_cashback_rub", "spend_with_cashback_rub",
                "incremental_profit_rub", "budget_cost_rub", "is_selected"}
    if missing := required - set(candidates.columns):
        raise ValueError(f"В offers.parquet отсутствуют колонки: {', '.join(sorted(missing))}")
    labels = groups.history.select("category_id", "category_label").drop_nulls().unique("category_id")
    return candidates.with_columns(pl.col("segment_id").cast(pl.String).alias("group_id")).join(labels, on="category_id", how="left")
