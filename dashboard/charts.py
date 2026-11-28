import streamlit as st
from plotly.graph_objects import Figure


def show_chart(figure: Figure | None = None) -> None:
    if figure is None:
        figure = Figure()
        figure.update_layout(
            height=280,
            xaxis_visible=False,
            yaxis_visible=False,
            annotations=[{
                "text": "Ожидаем результаты команды",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
            }],
        )
    st.plotly_chart(figure)
