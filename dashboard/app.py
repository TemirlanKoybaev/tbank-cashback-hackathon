import streamlit as st

from charts import show_chart


st.set_page_config(page_title="Кешбэк по сегментам", layout="wide")


def show_segments() -> None:
    st.header("Сегменты")
    show_chart()


def show_offers() -> None:
    st.header("Предложения")
    show_chart()


def show_budget() -> None:
    st.header("Бюджет")
    show_chart()


st.navigation(
    [
        st.Page(show_segments, title="Сегменты", default=True),
        st.Page(show_offers, title="Предложения", url_path="offers"),
        st.Page(show_budget, title="Бюджет", url_path="budget"),
    ]
).run()
