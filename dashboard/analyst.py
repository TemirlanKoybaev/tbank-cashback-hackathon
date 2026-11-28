import json
from pathlib import Path
from textwrap import wrap

import plotly.express as px
import polars as pl
import streamlit as st
from plotly import graph_objects as go

from analysis import Groups, baseline_history, demo_groups
from charts import PALETTE, color_map, style_chart
from data import DEMO_DIR, read_table
from team_data import results_directory
from view_utils import format_number, metrics, rubles, show_chart


def scope(rows: pl.DataFrame, group: str | None = None, category: int | None = None) -> pl.DataFrame:
    if group is not None:
        rows = rows.filter(pl.col("group_id") == group)
    if category is not None:
        rows = rows.filter(pl.col("category_id") == category)
    return rows


def profile(groups: Groups, group_id: str | None, category: int | None) -> dict:
    members = scope(groups.members, group_id).height
    base = scope(baseline_history(groups), group_id)
    selected = scope(base, category=category)
    spend = selected["turnover_rub"].sum()
    purchases = selected["n_tx"].sum()
    assigned = scope(groups.assigned, group_id, category)
    return {
        "clients": format_number(members),
        "monthly": rubles(spend / 12 / members) if members else "—",
        "ticket": rubles(spend / purchases) if purchases else "—",
        "budget": rubles(assigned["budget_cost_rub"].sum()),
    }


def spending_mix(groups: Groups, group_ids: list[str], category: int | None) -> pl.DataFrame:
    base = baseline_history(groups).filter(pl.col("group_id").is_in(group_ids))
    totals = base.group_by("group_name").agg(pl.col("turnover_rub").sum().alias("total_rub"))
    displayed = scope(base, category=category)
    if category is None:
        largest = base.group_by("category_label").agg(pl.col("turnover_rub").sum()).top_k(7, by="turnover_rub")
        displayed = displayed.with_columns(
            pl.when(pl.col("category_label").is_in(largest["category_label"].implode()))
            .then(pl.col("category_label")).otherwise(pl.lit("Остальные категории")).alias("category_label"),
        )
    mix = (
        displayed.group_by("group_name", "category_label").agg(pl.col("turnover_rub").sum()).join(totals, on="group_name")
        .with_columns((pl.col("turnover_rub") / pl.col("total_rub")).alias("share"))
    )
    return mix.filter(pl.col("total_rub") > 0).sort("category_label", "group_name")


def show_mix(groups: Groups, group_ids: list[str], category: int | None) -> None:
    mix = spending_mix(groups, group_ids, category)
    if mix.is_empty():
        st.info("Для выбранных групп и категории нет данных о расходах за 2024 год.")
        return
    figure = px.bar(mix, x="share", y="category_label", color="group_name", orientation="h", barmode="group",
                    color_discrete_map=color_map(groups.names), text_auto=".0%", custom_data=["group_name", "turnover_rub"])
    figure.update_traces(hovertemplate="%{customdata[0]} · %{y}<br>%{x:.1%} расходов<br>%{customdata[1]:,.0f} ₽<extra></extra>")
    figure.update_traces(textposition="outside", textfont_size=12, cliponaxis=False)
    figure.update_xaxes(title="Доля оборота группы", tickformat=".0%", range=[0, mix["share"].max() * 1.17])
    figure.update_yaxes(title=None, showgrid=False)
    show_chart(style_chart(figure, max(360, 62 * mix["category_label"].n_unique()), legend=len(group_ids) > 1))


def show_comparison(groups: Groups, group_id: str | None, category: int | None, candidates: pl.DataFrame | None) -> None:
    with st.container(key="comparison_heading"):
        st.header("Сравнение сегментов")
        st.caption("Среднемесячные расходы в 2024 году и назначенный кешбэк на квартал")
    if not groups.confirmed:
        mode = st.segmented_control("Источник групп", ["Группы по назначениям команды", "Демо сегментов"],
                                    default="Группы по назначениям команды", label_visibility="collapsed")
        if mode == "Демо сегментов":
            groups, group_id, category = demo_groups(), None, None
            candidates = read_table(DEMO_DIR, "offers.parquet").with_columns(pl.col("segment_id").cast(pl.String).alias("group_id"))
            st.info("Демо сегментов и прогнозов использует синтетические данные.")
        else:
            st.caption("Группы объединяют клиентов с одинаковыми итоговыми назначениями. Сегменты команды появятся после подключения разметки.")

    names = groups.names
    ids = list(names)
    if len(ids) < 2:
        st.info("Для сравнения нужны две группы.")
        return
    left, right = st.columns(2)
    first = left.selectbox("Первая группа", ids, index=ids.index(group_id) if group_id in ids else 0, format_func=names.get)
    second = right.selectbox("Вторая группа", [key for key in ids if key != first], format_func=names.get)

    for panel, key in zip((left, right), (first, second), strict=True):
        with panel, st.container(border=True, key=f"panel_compare_{key}"):
            values = profile(groups, key, category)
            st.subheader(names[key])
            if profile_description := groups.profiles.get(key):
                st.caption(profile_description)
            metrics(("Клиенты", values["clients"]), ("Траты на клиента", values["monthly"]), ("Средний чек", values["ticket"]))
            budget = values["budget"].replace(" ", "\u00a0")
            details = f"Расчётная стоимость: **{budget}**"
            if candidates is not None:
                chosen = scope(candidates.filter(pl.col("is_selected").cast(pl.Boolean)), key, category)
                profit = rubles(chosen["incremental_profit_rub"].sum()).replace(" ", "\u00a0")
                details += f"\n\nПрогноз доп. прибыли: **{profit}**"
            st.markdown(details)
            offers = scope(groups.assigned, key, category).select("category_label", "rate_pct").unique().sort("category_label", "rate_pct")
            if offers.is_empty():
                st.caption("По выбранным условиям кешбэк не назначен.")
            else:
                st.caption("Назначенные категории и ставки")
                st.write(" · ".join(f"{label} {rate}%" for label, rate in offers.iter_rows()))

    with st.container(border=True, key="panel_compare_mix"):
        st.subheader("Структура расходов")
        show_mix(groups, [first, second], category)


def show_matrix(groups: Groups, group_id: str | None, category: int | None) -> None:
    assigned = scope(groups.assigned, group_id, category)
    if assigned.is_empty():
        st.info("Для выбранной группы и категории нет назначений.")
        return
    names = groups.names
    ids = [group_id] if group_id is not None else [key for key in names if not groups.confirmed or key != "-1"]
    category_labels = assigned["category_label"].unique().sort().to_list()
    items = {(label, key): (rates, count)
             for label, key, rates, count in assigned.group_by("category_label", "group_id").agg(
                 pl.col("rate_pct").unique().sort().alias("rates"), pl.col("user_id").n_unique().alias("clients"),
             ).iter_rows()}
    values, text, hover = [], [], []
    for label in category_labels:
        row = [items.get((label, key), ([], 0)) for key in ids]
        values.append([max(rates, default=0) for rates, _ in row])
        text.append([", ".join(f"{rate}%" for rate in rates) or "—" for rates, _ in row])
        hover.append([f"Получателей: {format_number(count)}" if count else "Кешбэк не назначен" for _, count in row])
    figure = go.Figure(go.Heatmap(
        x=["<br>".join(wrap(names[key], width=14 if len(ids) > 6 else 20, break_long_words=False)) for key in ids],
        y=category_labels, z=values, text=text, customdata=hover, texttemplate="%{text}",
        colorscale=[[0, "#f1f5fb"], [0.001, "#e0ebff"], [1, "#91b5f2"]],
        zmin=0, zmax=max(map(max, values)), showscale=False, xgap=4, ygap=4,
        hovertemplate="%{x} · %{y}<br>%{text}<br>%{customdata}<extra></extra>",
    ))
    figure.update_xaxes(side="top", showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    with st.container(border=True, key="panel_recommendation_matrix"):
        st.subheader("Ставки по сегментам" if groups.confirmed else "Ставки по наборам предложений")
        st.caption("В ячейках — назначенные ставки. Прочерк означает, что кешбэк не назначен.")
        show_chart(style_chart(figure, max(265, 45 * len(category_labels) + 70), legend=False))


def show_candidates(candidates: pl.DataFrame, names: dict, group: str | None, category: int | None) -> None:
    all_groups = sorted(set(candidates["group_id"].drop_nulls()))
    if not all_groups:
        st.info("В файле результатов пока нет вариантов ставок.")
        return
    if group is None:
        group = st.selectbox("Группа для анализа", all_groups, format_func=lambda key: names.get(key, key))
    for_group = scope(candidates, group)
    if for_group.is_empty():
        st.info("Для выбранной группы нет прогнозных вариантов.")
        return
    category_options = dict(for_group.select("category_id", "category_label").unique("category_id").sort("category_id").iter_rows())
    chosen_ids = for_group.filter(pl.col("is_selected").cast(pl.Boolean))["category_id"].to_list()
    ids = sorted(category_options, key=lambda key: (key not in chosen_ids, key))
    if category is None:
        category = st.selectbox("Категория предложения", ids, format_func=lambda key: category_options.get(key) or str(key))
    rows = scope(for_group, category=category).sort("rate_pct")
    if rows.is_empty():
        st.info("Для этой группы и категории нет прогнозных вариантов.")
        return
    st.caption(f"{names.get(group, group)} · {category_options.get(category) or category}")
    chosen = rows.filter(pl.col("is_selected").cast(pl.Boolean))
    best = rows.sort("incremental_profit_rub", descending=True, nulls_last=True).row(0, named=True)
    if chosen.height == 1:
        selected = chosen.row(0, named=True)
        metrics(("Выбранная ставка", f"{selected['rate_pct']}%"),
                ("Прогноз доп. прибыли", rubles(selected["incremental_profit_rub"])),
                ("Расчётная стоимость", rubles(selected["budget_cost_rub"])))
        if selected.get("decision_reason"):
            st.caption(selected["decision_reason"])
        elif best["rate_pct"] != selected["rate_pct"]:
            st.caption(f"Максимум прибыли для этой пары даёт ставка {best['rate_pct']}%. Выбор для всего портфеля учитывает общий бюджет и ограничения.")
        else:
            st.caption("Выбранная ставка даёт максимальную прогнозную прибыль среди показанных вариантов для этой пары.")
    else:
        st.caption("Для этой пары нет единственной выбранной ставки в выгрузке.")

    variants = rows.select("rate_pct", "spend_with_cashback_rub", "incremental_profit_rub", "budget_cost_rub",
                           pl.col("is_selected").cast(pl.Boolean))
    if 0 not in variants["rate_pct"]:
        variants = pl.concat([variants, pl.DataFrame({"rate_pct": [0],
            "spend_with_cashback_rub": [rows["spend_without_cashback_rub"][0]], "incremental_profit_rub": [0],
            "budget_cost_rub": [0], "is_selected": [False]})], how="vertical_relaxed")
    variants = variants.sort("rate_pct").with_columns(
        (pl.col("rate_pct").cast(pl.String) + "%").alias("rate"),
        pl.when(pl.col("is_selected")).then(pl.lit("Выбрано")).otherwise(pl.lit("Вариант")).alias("status"),
    )
    for panel, metric, name in zip(st.columns(2), ("spend_with_cashback_rub", "incremental_profit_rub"),
                                    ("Прогноз оборота", "Прогноз дополнительной прибыли"), strict=True):
        with panel, st.container(border=True, key=f"panel_decision_{metric}"):
            st.subheader(name)
            figure = px.bar(variants, x="rate", y=metric, color="status", custom_data=["budget_cost_rub", "status"],
                            color_discrete_map={"Выбрано": PALETTE[0], "Вариант": "#A7BAD7"},
                            category_orders={"rate": variants["rate"].to_list()})
            figure.update_traces(hovertemplate="Ставка %{x} · %{customdata[1]}<br>%{y:,.0f} ₽<br>Бюджетная стоимость: %{customdata[0]:,.0f} ₽<extra></extra>")
            figure.update_xaxes(title="Ставка", showgrid=False)
            figure.update_yaxes(title=None, ticksuffix=" ₽", tickformat="~s", rangemode="tozero")
            show_chart(style_chart(figure, 330, legend=True))


def show_decisions(directory: Path, groups: Groups, candidates: pl.DataFrame | None, group: str | None,
                   category: int | None) -> None:
    st.header("Альтернативы ставок")
    if candidates is not None:
        pipeline_metrics = results_directory(directory) / "metrics.json"
        if pipeline_metrics.is_file():
            count = json.loads(pipeline_metrics.read_text(encoding="utf-8"))["segments"]
            st.caption(f"KMeans: {count} рабочих сегментов · CatBoost Tweedie · выбор портфеля MILP")
        else:
            summary = directory / "experiment_summary.md"
            if summary.is_file():
                st.download_button("Сводка экспериментов", summary.read_bytes(), file_name=summary.name,
                                   mime="text/markdown", icon=":material/download:")
        show_candidates(candidates, groups.names, group, category)
    else:
        st.info("Демо прогноза. Подсказки и значения ниже рассчитаны на синтетическом наборе.")
        demo = read_table(DEMO_DIR, "offers.parquet").rename({"category_name": "category_label"}).with_columns(
            pl.col("segment_id").cast(pl.String).alias("group_id"),
        )
        show_candidates(demo, demo_groups().names, None, None)
