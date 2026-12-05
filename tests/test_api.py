import math

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src import api
from src.train import save_model


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    """Тестовый клиент FastAPI с временной моделью."""

    model_path = tmp_path / "model.pkl"

    save_model(fitted_pipeline, model_path)

    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    """Корректный JSON для получения предсказания."""

    return {
        "accommodates": 2,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "latitude": 51.5074,
        "longitude": -0.1278,
        "room_type": "Entire home/apt",
        "property_type": "Entire rental unit",
        "neighbourhood_cleansed": "Westminster"
    }


def test_health(client):
    """Проверка доступности API и загрузки модели."""

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_loaded": True
    }


def test_predict(client, valid_payload, fitted_pipeline):
    """Проверка корректного запроса на предсказание."""

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    body = response.json()

    assert "prediction" in body
    assert isinstance(body["prediction"], (int, float))
    assert math.isfinite(body["prediction"])
    assert body["prediction"] > 0

    features = pd.DataFrame(
        [valid_payload],
        columns=api.FEATURES
    )

    expected = fitted_pipeline.predict(features)[0]

    np.testing.assert_allclose(
        body["prediction"],
        expected
    )


def test_predict_missing_fields(client):
    """Проверка запроса без обязательных полей."""

    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_invalid_type(client, valid_payload):
    """Проверка запроса с некорректным типом данных."""

    payload = valid_payload.copy()
    payload["accommodates"] = "invalid"

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_predict_null_values(client, valid_payload):
    """Проверка обработки допустимых пропусков."""

    payload = valid_payload.copy()

    payload["bedrooms"] = None
    payload["property_type"] = None

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200
    assert math.isfinite(response.json()["prediction"])