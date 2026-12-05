from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.read_data import read_s3_csv
from src.train import (
    prepare_data,
    load_model,
    MODEL_PATH,
    RANDOM_STATE
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def save_predictions(pipeline, X, filename):
    """Получение и сохранение предсказаний."""

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()

    result = pd.DataFrame({
        "prediction": predictions
    })

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DATA_DIR / filename

    result.to_csv(output_path, index=False)

    print(f"Файл сохранен: {output_path}")
    print(f"Количество объектов: {len(result)}")
    print(f"Среднее: {result['prediction'].mean():.2f}")
    print(f"Медиана: {result['prediction'].median():.2f}")
    print()

    return result


def main():
    print("=" * 50)
    print("GENERATING PREDICTIONS")
    print("=" * 50)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. "
            "Сначала выполните python -m src.train"
        )

    df = read_s3_csv()

    X, y = prepare_data(df)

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

    pipeline = load_model(MODEL_PATH)

    print("Модель успешно загружена.")

    save_predictions(
        pipeline,
        X_val,
        "baseline_predictions.csv"
    )

    save_predictions(
        pipeline,
        X_test,
        "current_predictions.csv"
    )

    print("=" * 50)
    print("PREDICTIONS GENERATED SUCCESSFULLY")
    print("=" * 50)


if __name__ == "__main__":
    main()