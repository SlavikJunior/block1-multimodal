"""FastAPI-обёртка над моделями части 1.

API принимает только данные, а не пути к файлам: так клиент не может заставить
сервер читать произвольный файл. Размер загрузки ограничен.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from block1.models import ModelRegistry

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
app = FastAPI(
    title="Block 1 multimodal API",
    version="0.1.0",
    description="Текст, аудио, изображение, видео и локальная LLM в одном API.",
)

_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=128, ge=1, le=512)


def _save_upload(file: UploadFile, suffix: str) -> Path:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Имя файла обязательно")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Файл больше 25 MiB")
    if not data:
        raise HTTPException(status_code=400, detail="Пустой файл")
    descriptor, name = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
    return Path(name)


def _run(action, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - внешняя модель может упасть по-разному
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.get("/health")
def health(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> dict[str, object]:
    return {
        "status": "ok",
        "llm_url": registry.llm_url,
        "models": {
            "text": "cointegrated/rubert-tiny-sentiment-balanced",
            "audio": "openai/whisper-tiny",
            "image": "MobileNetV2 (ImageNet)",
            "video": "FasterRCNN ResNet50 FPN v2 (COCO)",
            "llm": "Qwen3-4B-Q4_K_M via llama.cpp",
        },
        "frameworks": ["huggingface-transformers", "tensorflow-keras", "pytorch-torchvision"],
    }


@app.post("/sentiment")
def sentiment(
    request: TextRequest, registry: Annotated[ModelRegistry, Depends(get_registry)]
) -> dict[str, object]:
    return _run(registry.sentiment, request.text)


@app.post("/transcribe")
def transcribe(
    file: Annotated[UploadFile, File()], registry: Annotated[ModelRegistry, Depends(get_registry)]
) -> dict[str, object]:
    path = _save_upload(file, Path(file.filename or "audio.wav").suffix or ".wav")
    try:
        return _run(registry.transcribe, path)
    finally:
        path.unlink(missing_ok=True)


@app.post("/classify")
def classify(
    file: Annotated[UploadFile, File()], registry: Annotated[ModelRegistry, Depends(get_registry)]
) -> dict[str, object]:
    path = _save_upload(file, Path(file.filename or "image.jpg").suffix or ".jpg")
    try:
        return _run(registry.classify_image, path)
    finally:
        path.unlink(missing_ok=True)


@app.post("/detect")
def detect(
    file: Annotated[UploadFile, File()], registry: Annotated[ModelRegistry, Depends(get_registry)]
) -> dict[str, object]:
    path = _save_upload(file, Path(file.filename or "video.mp4").suffix or ".mp4")
    try:
        return _run(registry.detect_video, path)
    finally:
        path.unlink(missing_ok=True)


@app.post("/generate")
def generate(
    request: GenerateRequest, registry: Annotated[ModelRegistry, Depends(get_registry)]
) -> dict[str, object]:
    return _run(registry.generate, request.prompt, request.max_tokens)
