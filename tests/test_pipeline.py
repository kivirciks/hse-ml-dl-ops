import numpy as np


def test_pipeline_transform(fitted_pipeline, prepared_data):
    """Проверка преобразования входных признаков."""

    X, _ = prepared_data

    preprocessor = fitted_pipeline.named_steps["preprocessor"]

    transformed = preprocessor.transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > 0

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    assert np.isfinite(transformed).all()


def test_pipeline_predictions(fitted_pipeline, prepared_data):
    """Проверка количества и корректности предсказаний."""

    X, _ = prepared_data

    predictions = fitted_pipeline.predict(X)

    assert len(predictions) == len(X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_pipeline_missing_values(
    fitted_pipeline,
    prepared_data
):
    """Проверка обработки пропущенных значений."""

    X, _ = prepared_data

    sample = X.iloc[[0]].copy()

    sample["bedrooms"] = np.nan
    sample["property_type"] = np.nan

    predictions = fitted_pipeline.predict(sample)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()


def test_pipeline_unknown_category(
    fitted_pipeline,
    prepared_data
):
    """Проверка обработки неизвестной категории."""

    X, _ = prepared_data

    sample = X.iloc[[0]].copy()

    sample["room_type"] = "Unknown room type"

    predictions = fitted_pipeline.predict(sample)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()