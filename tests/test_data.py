from io import BytesIO
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src import read_data
from src.train import prepare_data, FEATURES


def test_read_s3_csv(sample_df, monkeypatch):
    """Проверка чтения CSV без реального доступа к S3."""

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

    mock_s3 = MagicMock()

    mock_s3.get_object.return_value = {
        "Body": BytesIO(csv_bytes)
    }

    monkeypatch.setattr(
        read_data.boto3,
        "client",
        lambda *args, **kwargs: mock_s3
    )

    result = read_data.read_s3_csv()

    assert isinstance(result, pd.DataFrame)
    assert result.shape == sample_df.shape
    assert result.columns.tolist() == sample_df.columns.tolist()

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )


def test_prepare_data(sample_df):
    """Проверка структуры подготовленных данных."""

    X, y = prepare_data(sample_df)

    assert len(X) == len(sample_df)
    assert len(y) == len(sample_df)
    assert X.columns.tolist() == FEATURES
    assert X.shape[1] == 9
    assert pd.api.types.is_numeric_dtype(y)
    assert y.iloc[0] == 100.0
    assert np.isfinite(y).all()
    assert (y > 0).all()


def test_prepare_data_invalid_price(sample_df):
    """Проверка удаления некорректных цен."""

    df = sample_df.copy()

    df.loc[0, "price"] = "invalid"
    df.loc[1, "price"] = "$0.00"
    df.loc[2, "price"] = "-10"

    X, y = prepare_data(df)

    assert len(X) == len(sample_df) - 3
    assert len(y) == len(X)
    assert (y > 0).all()


def test_prepare_data_duplicates(sample_df):
    """Проверка удаления полных дубликатов."""

    df = pd.concat(
        [sample_df, sample_df.iloc[[0]]],
        ignore_index=True
    )

    X, y = prepare_data(df)

    assert len(X) == len(sample_df)
    assert len(y) == len(sample_df)