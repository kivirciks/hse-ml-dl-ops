import os

import boto3
import pandas as pd
from dotenv import load_dotenv


def read_s3_csv() -> pd.DataFrame:
    """Загрузка CSV из S3-совместимого хранилища."""

    load_dotenv()

    required = [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "S3_BUCKET",
        "S3_KEY",
    ]

    missing = [
        name for name in required
        if not os.getenv(name)
    ]

    if missing:
        raise ValueError(
            f"Не заданы переменные окружения: {missing}"
        )

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv(
            "S3_ENDPOINT_URL",
            "https://storage.yandexcloud.net"
        ),
        region_name=os.getenv(
            "AWS_DEFAULT_REGION",
            "ru-central1"
        ),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )

    bucket = os.environ["S3_BUCKET"]
    key = os.environ["S3_KEY"]

    print(f"Загрузка данных: s3://{bucket}/{key}")

    response = s3.get_object(
        Bucket=bucket,
        Key=key
    )

    body = response["Body"]

    try:
        df = pd.read_csv(body, low_memory=False)
    finally:
        body.close()

    print(f"Размер датасета: {df.shape}")

    return df