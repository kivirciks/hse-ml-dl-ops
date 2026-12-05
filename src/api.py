
import os
import pickle
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(ROOT_DIR / "artifacts" / "model.pkl")
    )
)

FEATURES = [
    "accommodates",
    "bedrooms",
    "beds",
    "minimum_nights",
    "latitude",
    "longitude",
    "room_type",
    "property_type",
    "neighbourhood_cleansed",
]


class PredictionRequest(BaseModel):
    """Входные данные для прогнозирования стоимости аренды."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    accommodates: float
    bedrooms: float | None
    beds: float | None
    minimum_nights: float
    latitude: float
    longitude: float
    room_type: str | None
    property_type: str | None
    neighbourhood_cleansed: str | None


class PredictionResponse(BaseModel):
    """Результат предсказания."""

    prediction: float


def load_model(path: Path):
    """Загрузка обученного sklearn Pipeline."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Файл модели не найден: {path}"
        )

    with path.open("rb") as file:
        return pickle.load(file)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузка модели при запуске приложения."""

    print(f"Загрузка модели: {MODEL_PATH}")

    app.state.model = load_model(MODEL_PATH)

    print("Модель успешно загружена.")

    yield

    app.state.model = None


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="API прогнозирования стоимости аренды жилья",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    """Информация о сервисе."""

    return {
        "service": "Airbnb Price Prediction API",
        "status": "running",
    }


@app.get("/health")
def health(request: Request):
    """Проверка доступности модели."""

    return {
        "status": "ok",
        "model_loaded": request.app.state.model is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest, request: Request):
    """Прогнозирование стоимости аренды."""

    features = pd.DataFrame(
        [data.model_dump()],
        columns=FEATURES,
    )

    features = features.replace({None: np.nan})

    prediction = request.app.state.model.predict(features)

    return PredictionResponse(
        prediction=float(prediction[0])
    )
