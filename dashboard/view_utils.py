import streamlit as st


def format_number(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def rubles(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"{format_number(value / 1_000_000_000, 1)} млрд ₽"
    if abs(value) >= 1_000_000:
        return f"{format_number(value / 1_000_000, 1)} млн ₽"
    return f"{format_number(value)} ₽"


def heading(title: str, description: str, *, demo: bool = False) -> None:
    with st.container(key="page_heading"):
        st.title(title)
        st.caption(description)
        if demo:
            st.badge("Синтетические данные", color="blue")


def metrics(*values: tuple[str, str]) -> None:
    for column, (label, value) in zip(st.columns(len(values), gap="small"), values, strict=True):
        column.metric(label, value, border=True)


def show_chart(figure) -> None:
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False})
