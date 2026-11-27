from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from block1.api import app


@pytest.mark.slow
def test_real_sentiment_through_api():
    """Проверяет привязку API к настоящей модели, а не к fake registry."""
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        response = client.post("/sentiment", json={"text": "Это отличный товар"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"positive", "negative", "neutral"}
    assert body["model"] == "cointegrated/rubert-tiny-sentiment-balanced"
