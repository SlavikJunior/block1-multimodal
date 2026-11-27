from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from block1.api import app, get_registry


class FakeRegistry:
    llm_url = "http://127.0.0.1:8090"

    def sentiment(self, text: str):
        return {"label": "positive", "score": 0.99, "text": text}

    def transcribe(self, path):
        return {"text": "hello world", "path_suffix": str(path).split(".")[-1]}

    def classify_image(self, path):
        return {"top1": {"label": "dog", "score": 0.8}}

    def detect_video(self, path):
        return {"frames": 3, "dog_detections": 3}

    def generate(self, prompt: str, max_tokens: int):
        return {"text": "Paris", "prompt": prompt, "max_tokens": max_tokens}


@pytest.fixture
def client():
    registry = FakeRegistry()
    app.dependency_overrides[get_registry] = lambda: registry
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def failing_client():
    class Failing(FakeRegistry):
        def generate(self, prompt: str, max_tokens: int):
            raise RuntimeError("LLM offline")

    app.dependency_overrides[get_registry] = lambda: Failing()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
