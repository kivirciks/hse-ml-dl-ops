import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


st.set_page_config(
    page_title="Airbnb Price Prediction Dashboard",
    page_icon="🏠",
    layout="wide"
)


def read_predictions(uploaded_file):
    """Чтение и проверка CSV с предсказаниями."""

    df = pd.read_csv(uploaded_file)

    if "prediction" not in df.columns:
        raise ValueError(
            "CSV должен содержать столбец prediction."
        )

    predictions = pd.to_numeric(
        df["prediction"],
        errors="coerce"
    )

    valid_mask = (
        predictions.notna()
        & np.isfinite(predictions)
    )

    valid = predictions.loc[valid_mask].reset_index(
        drop=True
    )

    removed = len(df) - len(valid)

    if valid.empty:
        raise ValueError(
            "Файл не содержит корректных предсказаний."
        )

    return valid, removed


def calculate_statistics(values):
    """Расчет описательных статистик."""

    return {
        "Количество объектов": len(values),
        "Среднее": values.mean(),
        "Медиана": values.median(),
        "Стандартное отклонение": values.std(ddof=0),
        "Минимум": values.min(),
        "25-й процентиль": values.quantile(0.25),
        "75-й процентиль": values.quantile(0.75),
        "95-й процентиль": values.quantile(0.95),
        "Максимум": values.max()
    }


def percent_change(baseline, current):
    """Расчет относительного изменения."""

    if baseline == 0:
        return None

    return (current - baseline) / abs(baseline) * 100


def format_change(value):
    """Форматирование относительного изменения."""

    if value is None:
        return None

    return f"{value:+.2f}%"


def plot_histogram(baseline, current, bins):
    """Сравнение распределений предсказаний."""

    combined = np.concatenate([
        baseline.to_numpy(),
        current.to_numpy()
    ])

    bin_edges = np.histogram_bin_edges(
        combined,
        bins=bins
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        baseline,
        bins=bin_edges,
        density=True,
        alpha=0.55,
        color="#4285D4",
        label="Базовая выборка"
    )

    ax.hist(
        current,
        bins=bin_edges,
        density=True,
        alpha=0.55,
        color="#E89B47",
        label="Новая выборка"
    )

    ax.set_xlabel("Предсказанная стоимость")
    ax.set_ylabel("Плотность")
    ax.set_title("Распределение предсказаний")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig


def plot_boxplot(baseline, current):
    """Сравнение медиан, квартилей и выбросов."""

    fig, ax = plt.subplots(figsize=(10, 4))

    box = ax.boxplot(
        [baseline.to_numpy(), current.to_numpy()],
        tick_labels=[
            "Базовая выборка",
            "Новая выборка"
        ],
        orientation="horizontal",
        patch_artist=True
    )

    colors = ["#4285D4", "#E89B47"]

    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_xlabel("Предсказанная стоимость")
    ax.set_title("Сравнение выборок")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    return fig


st.title("Airbnb Price Prediction Dashboard")

st.markdown(
    """
    Интерактивный дашборд для анализа результатов
    инференса модели прогнозирования стоимости аренды.

    Загрузите два CSV-файла для сравнения распределений
    предсказаний базовой и новой выборок.
    """
)


with st.sidebar:
    st.header("Настройки")

    baseline_file = st.file_uploader(
        "Базовая выборка",
        type=["csv"],
        key="baseline"
    )

    current_file = st.file_uploader(
        "Новая выборка",
        type=["csv"],
        key="current"
    )

    bins = st.slider(
        "Количество интервалов гистограммы",
        min_value=10,
        max_value=100,
        value=30,
        step=5
    )

    st.divider()

    st.caption(
        "Ожидаемый формат CSV: "
        "числовой столбец prediction."
    )


if baseline_file is None or current_file is None:
    st.info(
        "Загрузите базовую и новую выборки "
        "в боковой панели."
    )

    st.subheader("Пример входного файла")

    st.dataframe(
        pd.DataFrame({
            "prediction": [120.5, 150.0, 180.3]
        }),
        hide_index=True
    )

    st.stop()


try:
    baseline, baseline_removed = read_predictions(
        baseline_file
    )

    current, current_removed = read_predictions(
        current_file
    )

except (
    ValueError,
    pd.errors.ParserError,
    pd.errors.EmptyDataError,
    UnicodeDecodeError
) as error:
    st.error(f"Ошибка чтения данных: {error}")
    st.stop()


if baseline_removed > 0 or current_removed > 0:
    st.warning(
        "Некорректные значения исключены. "
        f"Базовая выборка: {baseline_removed}. "
        f"Новая выборка: {current_removed}."
    )


baseline_stats = calculate_statistics(baseline)
current_stats = calculate_statistics(current)

mean_change = percent_change(
    baseline.mean(),
    current.mean()
)

median_change = percent_change(
    baseline.median(),
    current.median()
)


st.header("1. Основные показатели")

st.subheader("Базовая выборка")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Количество объектов",
    len(baseline)
)

col2.metric(
    "Среднее",
    f"{baseline.mean():.2f}"
)

col3.metric(
    "Медиана",
    f"{baseline.median():.2f}"
)


st.subheader("Новая выборка")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Количество объектов",
    len(current),
    delta=len(current) - len(baseline),
    delta_color="off"
)

col2.metric(
    "Среднее",
    f"{current.mean():.2f}",
    delta=format_change(mean_change),
    delta_color="off"
)

col3.metric(
    "Медиана",
    f"{current.median():.2f}",
    delta=format_change(median_change),
    delta_color="off"
)


st.divider()

st.header("2. Распределение предсказаний")

histogram = plot_histogram(
    baseline,
    current,
    bins
)

st.pyplot(histogram)
plt.close(histogram)

st.caption(
    "Гистограммы построены с одинаковыми границами "
    "интервалов и нормированы по плотности. "
    "Это позволяет сравнивать выборки разного размера."
)


st.divider()

st.header("3. Сравнение выборок")

boxplot = plot_boxplot(
    baseline,
    current
)

st.pyplot(boxplot)
plt.close(boxplot)

st.caption(
    "Boxplot позволяет сравнить медианы, "
    "межквартильные размахи и выбросы."
)


st.divider()

st.header("4. Описательные статистики")

comparison = pd.DataFrame({
    "Базовая выборка": baseline_stats,
    "Новая выборка": current_stats
})

comparison["Разница"] = (
    comparison["Новая выборка"]
    - comparison["Базовая выборка"]
)

st.dataframe(
    comparison.round(2),
    use_container_width=True
)


st.download_button(
    label="Скачать сравнительную статистику",
    data=comparison.to_csv().encode("utf-8-sig"),
    file_name="prediction_statistics.csv",
    mime="text/csv"
)


st.divider()

st.header("5. Интерпретация результатов")

if mean_change is not None:
    st.write(
        "Относительное изменение среднего: "
        f"**{mean_change:+.2f}%**"
    )

if median_change is not None:
    st.write(
        "Относительное изменение медианы: "
        f"**{median_change:+.2f}%**"
    )

st.info(
    "Различия в распределениях предсказаний "
    "могут указывать на изменение состава входных данных. "
    "Однако сами по себе они не доказывают ухудшение "
    "качества модели или статистически значимый дрейф."
)

st.caption(
    "Истинные значения целевой переменной не используются. "
    "Метрики MAE, RMSE и R2 не рассчитываются."
)


with st.expander("Просмотр исходных предсказаний"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Базовая выборка")

        st.dataframe(
            baseline.to_frame("prediction"),
            hide_index=True
        )

    with col2:
        st.subheader("Новая выборка")

        st.dataframe(
            current.to_frame("prediction"),
            hide_index=True
        )