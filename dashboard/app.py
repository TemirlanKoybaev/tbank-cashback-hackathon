import os
from pathlib import Path

import polars as pl
import streamlit as st

from analysis import load_candidates, load_groups
from analyst import scope, show_comparison, show_decisions, show_matrix
from charts import (CASHBACK_ORANGE, SPENDING_GREEN, budget_chart, budget_ring, category_totals_chart, color_map,
                    forecast_chart, history_chart, profiles_chart, rates_chart)
from data import DEMO_DIR, budget_limit, read_rules, read_table
from team_data import default_team_directory, read_team_data
from view_utils import format_number, heading, metrics, rubles, show_chart


def labels_from(table: pl.DataFrame, key: str, label: str) -> dict:
    if label not in table.columns:
        return {}
    return dict(table.select(key, label).drop_nulls().unique(subset=key, maintain_order=True).iter_rows())


def filter_rows(table: pl.DataFrame, segment_id, category_id=None) -> pl.DataFrame:
    if segment_id is not None:
        table = table.filter(pl.col("segment_id") == segment_id)
    if category_id is not None:
        table = table.filter(pl.col("category_id") == category_id)
    return table


def page_heading(title: str, description: str) -> None:
    heading(title, description, demo=data_dir == DEMO_DIR.resolve())


def show_segments() -> None:
    page_heading("Сегменты клиентов", "Покупательская активность и размер клиентских групп")
    metrics(
        ("Клиенты в сегментах", format_number(visible_clients.height)),
        ("Исторический оборот", rubles(visible_history["turnover_rub"].sum())),
        ("Покупки", format_number(visible_history["n_tx"].sum())),
        ("Выплаченный кешбэк", rubles(visible_history["cashback_paid_rub"].sum())),
    )
    profiles = (
        visible_clients.group_by("segment_id").agg(
            pl.len().alias("clients"),
            pl.col("age").mean().alias("average_age"),
            pl.col("annual_income_rub").mean().alias("average_income_rub"),
            pl.col("monthly_spend_rub").mean().alias("average_spend_rub"),
        )
        .with_columns(pl.col("segment_id").replace_strict(segment_names).alias("segment_label"))
    )
    history_panel, profile_panel = st.columns([3, 2], gap="medium")
    with history_panel, st.container(border=True, key="panel_history"):
        st.subheader("Оборот по месяцам")
        if visible_history.is_empty():
            st.info("Для выбранных фильтров нет данных о покупках.")
        else:
            show_chart(history_chart(visible_history, segment_colors))
    with profile_panel, st.container(border=True, key="panel_profiles"):
        st.subheader("Клиенты по сегментам")
        if profiles.is_empty():
            st.info("В выбранных сегментах нет клиентов.")
        else:
            show_chart(profiles_chart(profiles, segment_colors))


def show_offers() -> None:
    page_heading("Предложения кешбэка", "Выбранные категории, ставки и квартальный прогноз")
    without_cashback = visible_selected["spend_without_cashback_rub"].sum()
    with_cashback = visible_selected["spend_with_cashback_rub"].sum()
    metrics(
        ("Выбранные предложения", format_number(visible_selected.height)),
        ("Ожидаемый прирост оборота", rubles(with_cashback - without_cashback)),
        ("Дополнительная прибыль банка", rubles(visible_selected["incremental_profit_rub"].sum())),
    )
    if visible_selected.is_empty():
        st.info("Для выбранных фильтров нет выбранных предложений.")
    else:
        rates_panel, forecast_panel = st.columns([3, 2], gap="medium")
        with rates_panel, st.container(border=True, key="panel_rates"):
            st.subheader("Выбранные ставки")
            show_chart(rates_chart(visible_selected, segment_colors))
        with forecast_panel, st.container(border=True, key="panel_forecast"):
            st.subheader("Прогноз оборота")
            show_chart(forecast_chart(without_cashback, with_cashback))

def show_team_overview() -> None:
    selected_cost = visible_selected["budget_cost_rub"].sum()
    selected_share = f"{format_number(selected_cost / total_budget * 100, 1)}%" if total_budget else "—"
    metrics(
        ("Клиенты с предложениями", format_number(visible_selected["user_id"].n_unique())),
        ("Назначения на квартал", format_number(visible_selected.height)),
        ("Расчётная стоимость", rubles(selected_cost)),
        ("Доля общего лимита", selected_share),
    )
    history_panel, budget_panel = st.columns([1.55, 1], gap="small")
    with history_panel, st.container(border=True, key="panel_overview_history"):
        st.subheader("Оборот по месяцам")
        st.caption(f"{rubles(visible_history['turnover_rub'].sum())} оборота · {format_number(visible_history['n_tx'].sum())} покупок")
        if visible_history.is_empty():
            st.info("За выбранный период нет покупок.")
        else:
            show_chart(history_chart(visible_history, color_map({0: group_names.get(group_id, "Все клиенты")})))
    with budget_panel, st.container(border=True, key="panel_overview_budget"):
        st.subheader("Квартальный бюджет")
        st.caption(f"Вся программа · лимит {rubles(total_budget)}")
        if total_budget > 0:
            share = f"{format_number(overall_cost / total_budget * 100, 1)}%"
            show_chart(budget_ring(overall_cost, total_budget, share))
        if overall_cost > total_budget:
            st.warning("Выбранные предложения превышают общий лимит.")
        used, remaining = st.columns(2)
        used.metric("Использовано", rubles(overall_cost))
        remaining.metric("Доступный остаток", rubles(max(total_budget - overall_cost, 0)))

    st.header("Рекомендации")
    st.caption(f"Категории с предложениями: {format_number(visible_selected['category_id'].n_unique())}")
    if candidates is not None:
        chosen = scope(candidates.filter(pl.col("is_selected").cast(pl.Boolean)), group_id, category)
        metrics(
            ("Прогноз прироста оборота", rubles(chosen["spend_with_cashback_rub"].sum() - chosen["spend_without_cashback_rub"].sum())),
            ("Прогноз выплат кешбэка", rubles(chosen["cashback_payout_rub"].sum())),
            ("Полная дополнительная прибыль", rubles(chosen["incremental_profit_rub"].sum())),
        )
    if not groups.confirmed:
        st.caption("Набор объединяет клиентов с одинаковыми назначенными ставками и категориями.")
    show_matrix(groups, group_id, category)

    st.header("Расходы и стоимость кешбэка")
    metrics(("Клиенты в выбранных группах", format_number(scope(groups.members, group_id).height)),
            ("Выплачено кешбэка за период", rubles(visible_history["cashback_paid_rub"].sum())))
    spending_panel, allocation_panel = st.columns(2, gap="small")
    with spending_panel, st.container(border=True, key="panel_history_categories"):
        st.subheader("Оборот по категориям")
        if visible_history.is_empty():
            st.info("За выбранный период нет покупок.")
        else:
            show_chart(category_totals_chart(visible_history, "turnover_rub", "Оборот", color=SPENDING_GREEN))
    with allocation_panel, st.container(border=True, key="panel_allocation"):
        st.subheader("Стоимость назначений по категориям")
        if visible_selected.is_empty():
            st.info("По выбранным фильтрам нет назначений.")
        else:
            show_chart(category_totals_chart(visible_selected, "budget_cost_rub", "Расчётная стоимость", color=CASHBACK_ORANGE))


def show_team_analysis() -> None:
    show_comparison(groups, group_id, category, candidates)
    show_decisions(data_dir, groups, candidates, group_id, category)


def show_budget() -> None:
    st.header("Бюджет кешбэка")
    st.caption("Расчётная стоимость предложений на квартал и прогноз выплат")
    selected_cost = visible_selected["budget_cost_rub"].sum()
    budget_metrics = [
        ("Стоимость по фильтрам", rubles(selected_cost)),
        ("Доля общего лимита", f"{format_number(selected_cost / total_budget * 100, 1)}%" if total_budget else "—"),
    ]
    budget_metrics.append(("Ожидаемые выплаты по фильтрам", rubles(visible_selected["cashback_payout_rub"].sum())))
    metrics(*budget_metrics)
    if overall_cost > total_budget:
        st.warning("Выбранные предложения превышают общий расчётный бюджет.")

    allocation_panel, limit_panel = st.columns([3, 2], gap="medium")
    with allocation_panel, st.container(border=True, key="panel_allocation"):
        st.subheader("Распределение бюджета")
        if visible_selected.is_empty():
            st.info("Для выбранных фильтров нет расходов по предложениям.")
        else:
            show_chart(budget_chart(visible_selected, category_colors))
    with limit_panel, st.container(border=True, key="panel_limit"):
        st.subheader("Квартальный лимит")
        st.metric("Общая стоимость предложений", rubles(overall_cost))
        st.caption(f"Общий лимит — {rubles(total_budget)}")
        if total_budget > 0:
            used = overall_cost / total_budget
            st.progress(min(max(used, 0.0), 1.0), text=f"{format_number(used * 100, 1)}% лимита использовано")
            if used <= 1:
                st.caption(f"Осталось {rubles(total_budget - overall_cost)}")


def show_demo_overview() -> None:
    show_segments()
    show_budget()


st.set_page_config(page_title="Кешбэк по сегментам", layout="wide", initial_sidebar_state="auto")
st.html(Path(__file__).with_name("style.css"))
team_default = default_team_directory()
default_dir = team_default if team_default.is_dir() else DEMO_DIR
data_dir = Path(os.environ.get("DASHBOARD_DATA_DIR", str(default_dir))).expanduser().resolve()
team_mode = (data_dir / "monthly.parquet").is_file()
if team_mode:
    pages = [
        st.Page(show_team_overview, title="Сводка", default=True, icon=":material/space_dashboard:"),
        st.Page(show_team_analysis, title="Сегменты и решения", url_path="analysis", icon=":material/stacked_bar_chart:"),
    ]
    analysis_paths = ("analysis", "profiles", "comparison", "decisions")
    routes = [*pages,
              *(st.Page(show_team_overview, title=key.title(), url_path=key, visibility="hidden")
                for key in ("budget", "history", "offers")),
              *(st.Page(show_team_analysis, title=key.title(), url_path=key, visibility="hidden")
                for key in analysis_paths[1:])]
else:
    pages = [
        st.Page(show_demo_overview, title="Сводка", default=True, icon=":material/space_dashboard:"),
        st.Page(show_offers, title="Предложения", url_path="offers", icon=":material/stacked_bar_chart:"),
    ]
    routes = [*pages, st.Page(show_demo_overview, title="Бюджет", url_path="budget", visibility="hidden")]
page = st.navigation(routes, position="hidden")

with st.sidebar:
    st.markdown("**Кешбэк**  \nАналитика программы")
    st.divider()
    for destination in pages:
        st.page_link(destination)

try:
    rules = read_rules()
    if team_mode:
        team = read_team_data(data_dir, rules)
        groups = load_groups(data_dir, team)
        candidates = load_candidates(data_dir, groups)
    else:
        clients = read_table(data_dir, "segments.parquet")
        offers = read_table(data_dir, "offers.parquet")
        history = read_table(data_dir, "history.parquet")
except (OSError, ValueError, pl.exceptions.PolarsError) as error:
    st.error(str(error))
    st.stop()

if team_mode:
    history = groups.history
    selected_offers = groups.assigned
    category_ids = sorted(set(history["category_id"].drop_nulls()) | set(selected_offers["category_id"]))
    category_names = labels_from(history, "category_id", "category_label") | labels_from(selected_offers, "category_id", "category_label")
    group_names = groups.names
    analytical_page = page.url_path in analysis_paths
    if analytical_page:
        page_heading("Сегменты и решения", "Сравнение покупательского поведения и вариантов кешбэка")
    else:
        page_heading("Сводка кампании", "Кешбэк на октябрь — декабрь 2025")

    with st.container(border=True, key="panel_controls"):
        control_columns = st.columns([1, 1] if analytical_page else [1, 1, 1.15], vertical_alignment="bottom")
        group_choice = control_columns[0].selectbox(
            "Сегмент" if groups.confirmed else "Группа клиентов", ["__all__", *group_names], key="team_group",
            format_func=lambda key: group_names.get(key, "Все группы"),
        )
        category_choice = control_columns[1].selectbox(
            "Категория", ["__all__", *category_ids], key="team_category",
            format_func=lambda key: category_names.get(key, "Все категории"),
        )
        group_id = None if group_choice == "__all__" else group_choice
        category = None if category_choice == "__all__" else category_choice
        year = None
        if not analytical_page:
            year = control_columns[2].segmented_control("Период истории", ["Весь период", "2024", "2025"], default="Весь период")
    visible_history = scope(history, group_id, category).with_columns(pl.lit(group_names.get(group_id, "Все клиенты")).alias("segment_label"))
    if year in ("2024", "2025"):
        visible_history = visible_history.filter(pl.col("month").str.starts_with(year))
    visible_selected = scope(selected_offers, group_id, category)
    total_budget = team.budget
else:
    segment_ids = sorted(set(clients["segment_id"].drop_nulls()) | set(offers["segment_id"].drop_nulls())
                         | set(history["segment_id"].drop_nulls()))
    category_ids = sorted(set(offers["category_id"].drop_nulls()) | set(history["category_id"].drop_nulls()))
    segment_names = {key: f"Сегмент {key}" for key in segment_ids} | labels_from(clients, "segment_id", "segment_name")
    category_names = (
        {key: f"Категория {key}" for key in category_ids}
        | labels_from(history, "category_id", "category_name")
        | labels_from(offers, "category_id", "category_name")
    )
    segment_colors = color_map(segment_names)
    category_colors = color_map(category_names)
    with st.sidebar:
        st.divider()
        st.header("Фильтры")
        segment = st.selectbox("Сегмент", [None, *segment_ids], format_func=lambda key: segment_names.get(key, "Все сегменты"))
        category = st.selectbox("Категория", [None, *category_ids], format_func=lambda key: category_names.get(key, "Все категории"))
    visible_clients = filter_rows(clients, segment)
    visible_history = filter_rows(history, segment, category).with_columns(
        pl.col("segment_id").replace_strict(segment_names, default="Неизвестный сегмент").alias("segment_label"),
    )
    selected_offers = offers.filter(pl.col("is_selected").cast(pl.Boolean))
    visible_selected = filter_rows(selected_offers, segment, category).with_columns(
        pl.col("segment_id").replace_strict(segment_names, default="Неизвестный сегмент").alias("segment_label"),
        pl.col("category_id").replace_strict(category_names, default="Неизвестная категория").alias("category_label"),
    )
    total_budget = budget_limit(history, offers["category_id"].unique(), rules)

overall_cost = selected_offers["budget_cost_rub"].sum()

page.run()
