from datetime import date, timedelta

import plotly.express as px
import polars as pl
from plotly.graph_objects import Figure


SPENDING_GREEN = "#008F36"
CASHBACK_ORANGE = "#E95000"
PALETTE = ["#155FDA", SPENDING_GREEN, "#7040D9", CASHBACK_ORANGE, "#C22269", "#007DAD", "#008273", "#CE2C43", "#9428B6", "#064DA8"]
INK = "#142942"
MUTED = "#52677C"
GRID = "#E6EDF4"
LABELS = {"segment_label": "Сегмент", "category_label": "Категория"}


def color_map(names: dict) -> dict:
    return {name: PALETTE[index % len(PALETTE)] for index, name in enumerate(dict.fromkeys(names.values()))}


def style_chart(figure: Figure, height: int, *, legend: bool = True) -> Figure:
    figure.update_layout(
        template="none",
        height=height,
        margin={"t": 22, "r": 24, "b": 22, "l": 14},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Segoe UI, Arial, sans-serif", "color": INK, "size": 13},
        separators=", ",
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "top", "y": -0.2, "title_text": "", "font": {"size": 12}},
        hoverlabel={"bgcolor": "#142B4A", "font_color": "white", "bordercolor": "#142B4A"},
    )
    figure.update_xaxes(automargin=True, gridcolor=GRID, zeroline=False, ticks="", ticklabelstandoff=9,
                        tickfont={"color": MUTED}, title_standoff=15)
    figure.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False, ticks="", ticklabelstandoff=11,
                        tickfont={"color": MUTED}, title_standoff=15)
    return figure


def history_chart(history: pl.DataFrame, colors: dict) -> Figure:
    by_month = history.group_by("month", "segment_label").agg(pl.col("turnover_rub").sum()).sort("month", "segment_label")
    figure = px.line(
        by_month, x="month", y="turnover_rub", color="segment_label",
        labels=LABELS | {"month": "Месяц", "turnover_rub": "Оборот, ₽"}, color_discrete_map=colors,
    )
    figure.update_traces(line_width=2.8, hovertemplate="%{y:,.0f} ₽")
    if by_month["segment_label"].n_unique() == 1:
        figure.update_traces(mode="lines+markers", marker_size=5, fill="tozeroy", fillcolor="rgba(35, 99, 187, 0.11)")
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(title=None, type="date", dtick="M3", tickformat="%m.%y", hoverformat="%m.%Y", showgrid=False)
    if not by_month.is_empty():
        start, end = (date.fromisoformat(str(value)[:7] + "-01") for value in (by_month["month"].min(), by_month["month"].max()))
        figure.update_xaxes(range=[start - timedelta(days=15), end + timedelta(days=15)])
    figure.update_yaxes(title=None, tickformat="~s", ticksuffix=" ₽", rangemode="tozero")
    return style_chart(figure, 326, legend=by_month["segment_label"].n_unique() > 1)


def profiles_chart(profiles: pl.DataFrame, colors: dict) -> Figure:
    figure = px.bar(
        profiles.sort("clients"), x="clients", y="segment_label", color="segment_label", orientation="h",
        labels=LABELS | {"clients": "Клиенты"}, color_discrete_map=colors,
        custom_data=["average_age", "average_income_rub", "average_spend_rub"],
    )
    figure.update_traces(
        texttemplate="%{x:,d}", textposition="auto",
        hovertemplate=("<b>%{y}</b><br>Клиенты: %{x:,d}"
                       "<br>Средний возраст: %{customdata[0]:.1f}"
                       "<br>Средний доход в год: %{customdata[1]:,.0f} ₽"
                       "<br>Средние траты в месяц: %{customdata[2]:,.0f} ₽<extra></extra>"),
    )
    figure.update_xaxes(title=None, showgrid=False, visible=False)
    figure.update_yaxes(title=None, showgrid=False)
    return style_chart(figure, 340, legend=False)

def rates_chart(selected: pl.DataFrame, colors: dict) -> Figure:
    offers = selected.with_columns(
        pl.when(pl.len().over("category_label") > 1)
        .then(pl.concat_str("category_label", "segment_label", separator=" · "))
        .otherwise(pl.col("category_label"))
        .alias("offer_label")
    )
    figure = px.bar(
        offers.sort("offer_label"), x="rate_pct", y="offer_label", orientation="h",
        color="segment_label", barmode="overlay", labels=LABELS | {"rate_pct": "Ставка"}, color_discrete_map=colors,
        custom_data=["segment_label", "category_label", "spend_without_cashback_rub",
                     "spend_with_cashback_rub", "incremental_profit_rub"],
    )
    figure.update_traces(
        width=0.54, marker_opacity=1, texttemplate="%{x:.0f}%", textposition="inside",
        insidetextanchor="end", textfont_color="white",
        hovertemplate=("<b>%{customdata[1]}</b> · %{customdata[0]}<br>Ставка: %{x:.0f}%"
                       "<br>Траты без кешбэка: %{customdata[2]:,.0f} ₽"
                       "<br>Траты с кешбэком: %{customdata[3]:,.0f} ₽"
                       "<br>Доп. прибыль банка: %{customdata[4]:,.0f} ₽<extra></extra>"),
    )
    figure.update_xaxes(title=None, ticksuffix="%", dtick=1)
    figure.update_yaxes(title=None, showgrid=False, autorange="reversed", categoryorder="category ascending")
    return style_chart(figure, max(340, 52 * selected.height), legend=selected["segment_label"].n_unique() > 1)


def forecast_chart(without_cashback: float, with_cashback: float) -> Figure:
    totals = pl.DataFrame({"scenario": ["Без кешбэка", "С кешбэком"], "turnover": [without_cashback, with_cashback]})
    figure = px.bar(totals, x="scenario", y="turnover", color="scenario", color_discrete_sequence=["#A8BAD5", PALETTE[0]])
    figure.update_traces(hovertemplate="%{x}<br>%{y:,.0f} ₽<extra></extra>")
    figure.update_xaxes(title=None, showgrid=False)
    figure.update_yaxes(title=None, tickformat="~s", ticksuffix=" ₽", rangemode="tozero")
    return style_chart(figure, 340, legend=False)


def budget_chart(selected: pl.DataFrame, colors: dict) -> Figure:
    figure = px.bar(
        selected.sort("segment_label", "category_label"), x="budget_cost_rub", y="segment_label", orientation="h",
        color="category_label", barmode="stack", color_discrete_map=colors,
        labels=LABELS | {"budget_cost_rub": "Расчётная стоимость, ₽"}, custom_data=["category_label", "rate_pct"],
    )
    figure.update_traces(
        hovertemplate="<b>%{y}</b><br>%{customdata[0]} · %{customdata[1]:.0f}%<br>%{x:,.0f} ₽<extra></extra>",
    )
    figure.update_xaxes(title=None, tickformat="~s", ticksuffix=" ₽")
    figure.update_yaxes(title=None, showgrid=False, autorange="reversed")
    return style_chart(figure, 340, legend=selected["category_label"].n_unique() > 1)


def category_totals_chart(table: pl.DataFrame, column: str, label: str, *, color: str = PALETTE[0]) -> Figure:
    ranked = table.group_by("category_label").agg(pl.col(column).sum()).sort(column, descending=True).head(8)
    figure = px.bar(ranked, x=column, y="category_label", orientation="h", labels={column: label})
    figure.update_traces(marker_color=color, hovertemplate=f"%{{y}}<br>{label}: %{{x:,.0f}} ₽<extra></extra>")
    figure.update_xaxes(title=None, tickformat="~s", ticksuffix=" ₽")
    figure.update_yaxes(title=None, showgrid=False, autorange="reversed", categoryorder="array",
                        categoryarray=ranked["category_label"].to_list())
    return style_chart(figure, 340, legend=False)


def budget_ring(used: float, limit: float, percentage: str) -> Figure:
    figure = Figure()
    figure.add_pie(
        labels=["Использовано", "Свободно"], values=[used, max(limit - used, 0)], hole=0.76, sort=False,
        marker={"colors": [PALETTE[0], "#E5EDF7"], "line": {"color": "white", "width": 2}},
        textinfo="none", hovertemplate="%{label}<br>%{value:,.0f} ₽<extra></extra>",
    )
    figure.add_annotation(x=0.5, y=0.55, text=f"<b>{percentage}</b>", font={"size": 29, "color": INK}, showarrow=False)
    figure.add_annotation(x=0.5, y=0.40, text="от лимита", font={"size": 12, "color": MUTED}, showarrow=False)
    return style_chart(figure, 254, legend=False)
