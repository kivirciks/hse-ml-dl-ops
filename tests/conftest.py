import numpy as np
import pandas as pd
import pytest

from src.train import prepare_data, build_pipeline


@pytest.fixture
def sample_df():
    """Небольшой искусственный датасет для тестирования."""

    n = 20

    return pd.DataFrame({
        "listing_id": range(1, n + 1),
        "accommodates": [2, 4] * 10,
        "bedrooms": [1, 2, np.nan, 1, 2] * 4,
        "beds": [1, 2] * 10,
        "minimum_nights": [1, 2, 3, 4, 5] * 4,
        "latitude": np.linspace(51.48, 51.54, n),
        "longitude": np.linspace(-0.15, -0.10, n),
        "room_type": [
            "Entire home/apt",
            "Private room"
        ] * 10,
        "property_type": [
            "Entire rental unit",
            "Private room in rental unit"
        ] * 10,
        "neighbourhood_cleansed": [
            "Westminster",
            "Camden"
        ] * 10,
        "price": [
            f"${100 + i * 10:.2f}"
            for i in range(n)
        ]
    })


@pytest.fixture
def prepared_data(sample_df):
    """Подготовленные признаки и целевая переменная."""

    return prepare_data(sample_df)


@pytest.fixture
def fitted_pipeline(prepared_data):
    """Pipeline, обученный на небольшом наборе данных."""

    X, y = prepared_data

    pipeline = build_pipeline()

    pipeline.set_params(
        model__n_estimators=5,
        model__max_depth=3,
        model__min_samples_leaf=1,
        model__n_jobs=1
    )

    pipeline.fit(X, y)

    return pipeline