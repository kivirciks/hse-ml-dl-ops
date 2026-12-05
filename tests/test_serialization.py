import numpy as np

from sklearn.pipeline import Pipeline

from src.train import save_model, load_model


def test_model_serialization(
    fitted_pipeline,
    prepared_data,
    tmp_path
):
    """Проверка сохранения и загрузки Pipeline."""

    X, _ = prepared_data

    predictions_before = fitted_pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    save_model(fitted_pipeline, model_path)

    assert model_path.is_file()
    assert model_path.stat().st_size > 0

    loaded_pipeline = load_model(model_path)

    assert isinstance(loaded_pipeline, Pipeline)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after,
        rtol=1e-10,
        atol=1e-10
    )