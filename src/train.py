import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from src.read_data import read_s3_csv


RANDOM_STATE = 42

NUM_FEATURES = [
    "accommodates",
    "bedrooms",
    "beds",
    "minimum_nights",
    "latitude",
    "longitude",
]

CAT_FEATURES = [
    "room_type",
    "property_type",
    "neighbourhood_cleansed",
]

FEATURES = NUM_FEATURES + CAT_FEATURES

TARGET = "price"

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(ROOT_DIR / "artifacts" / "model.pkl")
    )
)


def prepare_data(df):
    """Подготовка исходных данных."""

    required = FEATURES + [TARGET, "listing_id"]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Отсутствуют столбцы: {sorted(missing)}"
        )

    data = df.drop_duplicates().copy()

    if data["listing_id"].isna().any():
        raise ValueError("Обнаружены пропуски listing_id")

    if not data["listing_id"].is_unique:
        raise ValueError("Обнаружены повторяющиеся listing_id")

    price = (
        data[TARGET]
        .astype("string")
        .str.replace(r"[$£€,]", "", regex=True)
        .str.strip()
    )

    data[TARGET] = pd.to_numeric(
        price,
        errors="coerce"
    )

    data = data.loc[
        np.isfinite(data[TARGET])
        & (data[TARGET] > 0)
    ].copy()

    for col in NUM_FEATURES:
        data[col] = (
            pd.to_numeric(data[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

    for col in CAT_FEATURES:
        data[col] = data[col].map(
            lambda x: str(x) if pd.notna(x) else np.nan
        )

    X = data[FEATURES]
    y = data[TARGET].astype(float)

    return X, y


def build_pipeline():
    """Создание единого sklearn Pipeline."""

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__missing__"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5,
                sparse_output=True
            )
        ),
    ])

    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                numeric_pipeline,
                NUM_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CAT_FEATURES
            ),
        ],
        sparse_threshold=1.0
    )

    model = RandomForestRegressor(
        n_estimators=60,
        max_depth=12,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=2
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    return pipeline


def evaluate(y_true, y_pred):
    """Расчёт метрик регрессии."""

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
    }


def save_model(pipeline, path):
    """Сохранение обученного Pipeline."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("wb") as file:
        pickle.dump(
            pipeline,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(f"Модель сохранена: {path}")
    print(f"Размер файла: {path.stat().st_size} байт")


def load_model(path):
    """Загрузка доверенного артефакта Pipeline."""

    with Path(path).open("rb") as file:
        return pickle.load(file)


def main():

    print("=" * 50)
    print("AIRBNB MODEL TRAINING")
    print("=" * 50)

    print(f"scikit-learn: {sklearn.__version__}")

    # 1. Загрузка данных

    df = read_s3_csv()

    # 2. Подготовка данных

    X, y = prepare_data(df)

    print(f"Количество наблюдений: {len(X)}")
    print(f"Количество признаков: {X.shape[1]}")

    # 3. Разделение выборок

    X_train, X_rest, y_train, y_rest = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=RANDOM_STATE
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_rest,
        y_rest,
        test_size=0.5,
        random_state=RANDOM_STATE
    )

    print(f"Train: {len(X_train)}")
    print(f"Validation: {len(X_val)}")
    print(f"Test: {len(X_test)}")

    # 4. Создание и обучение Pipeline

    pipeline = build_pipeline()

    print("Начало обучения...")

    pipeline.fit(X_train, y_train)

    print("Обучение завершено.")

    # 5. Оценка качества

    val_pred = pipeline.predict(X_val)
    test_pred = pipeline.predict(X_test)

    metrics = pd.DataFrame(
        [
            evaluate(y_val, val_pred),
            evaluate(y_test, test_pred),
        ],
        index=["validation", "test"]
    )

    print("\nМетрики качества:")
    print(metrics.round(4))

    # 6. Сохранение модели

    save_model(pipeline, MODEL_PATH)

    # 7. Проверка сохранённой модели

    loaded_pipeline = load_model(MODEL_PATH)

    loaded_pred = loaded_pipeline.predict(X_test)

    np.testing.assert_allclose(
        test_pred,
        loaded_pred,
        rtol=1e-10,
        atol=1e-10
    )

    print("Предсказания после загрузки совпадают.")

    print("=" * 50)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 50)


if __name__ == "__main__":
    main()