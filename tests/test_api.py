from __future__ import annotations


def test_health_lists_models_and_frameworks(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "huggingface-transformers" in body["frameworks"]
    assert "tensorflow-keras" in body["frameworks"]
    assert "pytorch-torchvision" in body["frameworks"]


def test_sentiment_returns_label(client):
    response = client.post("/sentiment", json={"text": "Отличный сервис"})
    assert response.status_code == 200
    assert response.json()["label"] == "positive"


def test_sentiment_rejects_empty_text(client):
    response = client.post("/sentiment", json={"text": ""})
    assert response.status_code == 422


def test_transcribe_accepts_upload(client):
    response = client.post(
        "/transcribe", files={"file": ("speech.wav", b"RIFFfake", "audio/wav")}
    )
    assert response.status_code == 200
    assert response.json()["text"] == "hello world"


def test_classify_accepts_upload(client):
    response = client.post("/classify", files={"file": ("dog.jpg", b"\xff\xd8fake", "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["top1"]["label"] == "dog"


def test_detect_accepts_upload(client):
    response = client.post("/detect", files={"file": ("clip.mp4", b"fake", "video/mp4")})
    assert response.status_code == 200
    assert response.json()["frames"] == 3


def test_generate_passes_limits(client):
    response = client.post("/generate", json={"prompt": "Capital of France?", "max_tokens": 8})
    assert response.status_code == 200
    assert response.json() == {"text": "Paris", "prompt": "Capital of France?", "max_tokens": 8}


def test_generate_offline_is_503(failing_client):
    response = failing_client.post("/generate", json={"prompt": "ping"})
    assert response.status_code == 503
    assert "LLM offline" in response.json()["detail"]
