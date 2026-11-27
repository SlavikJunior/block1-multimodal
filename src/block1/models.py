"""Ленивые обёртки над готовыми моделями.

Тяжёлые импорты выполняются только при первом вызове: unit-тесты API и CI не
должны скачивать веса. Каждая обёртка возвращает обычные dict/list, чтобы слой
FastAPI не зависел от типов конкретного фреймворка.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class ModelRegistry:
    """Ленивый реестр моделей. Один экземпляр на процесс."""

    llm_url: str = field(
        default_factory=lambda: os.environ.get("BLOCK1_LLM_URL", "http://127.0.0.1:8090")
    )
    whisper_language: str | None = field(
        default_factory=lambda: os.environ.get("WHISPER_LANGUAGE") or None
    )
    _sentiment: Any = field(default=None, init=False, repr=False)
    _asr: Any = field(default=None, init=False, repr=False)
    _image: Any = field(default=None, init=False, repr=False)
    _detector: Any = field(default=None, init=False, repr=False)
    _detector_categories: list[str] = field(default_factory=list, init=False, repr=False)

    # --- текст: Hugging Face ------------------------------------------------
    def _sentiment_pipeline(self) -> Any:
        if self._sentiment is None:
            # TensorFlow установлен для Keras, но HF-пайплайны должны идти через PyTorch:
            # иначе Transformers пытается импортировать tf-keras и падает на Keras 3.
            os.environ.setdefault("USE_TF", "0")
            from transformers import pipeline

            self._sentiment = pipeline(
                "text-classification",
                model="cointegrated/rubert-tiny-sentiment-balanced",
                tokenizer="cointegrated/rubert-tiny-sentiment-balanced",
                framework="pt",
                top_k=None,
                truncation=True,
            )
        return self._sentiment

    def sentiment(self, text: str) -> dict[str, Any]:
        started = time.perf_counter()
        raw = self._sentiment_pipeline()(text[:4000])
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            raw = raw[0]
        if isinstance(raw, dict):
            raw = [raw]
        best = max(raw, key=lambda item: float(item["score"]))
        return {
            "label": str(best["label"]).lower(),
            "score": round(float(best["score"]), 4),
            "scores": {
                str(item["label"]).lower(): round(float(item["score"]), 4) for item in raw
            },
            "latency_s": round(time.perf_counter() - started, 4),
            "model": "cointegrated/rubert-tiny-sentiment-balanced",
            "framework": "huggingface-transformers",
        }

    # --- аудио: Hugging Face Whisper ---------------------------------------
    def _asr_pipeline(self) -> Any:
        if self._asr is None:
            os.environ.setdefault("USE_TF", "0")
            from transformers import pipeline

            self._asr = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-tiny",
                framework="pt",
                chunk_length_s=30,
            )
        return self._asr

    def transcribe(self, path: str | Path) -> dict[str, Any]:
        import librosa

        started = time.perf_counter()
        audio, sample_rate = librosa.load(str(path), sr=16_000, mono=True)
        kwargs: dict[str, Any] = {}
        if self.whisper_language:
            kwargs["generate_kwargs"] = {"language": self.whisper_language}
        result = self._asr_pipeline()(
            {"raw": audio, "sampling_rate": sample_rate},
            **kwargs,
        )
        return {
            "text": str(result["text"]).strip(),
            "audio_seconds": round(len(audio) / sample_rate, 3),
            "latency_s": round(time.perf_counter() - started, 4),
            "model": "openai/whisper-tiny",
            "framework": "huggingface-transformers",
        }

    # --- изображение: TensorFlow/Keras ------------------------------------
    def _image_model(self) -> Any:
        if self._image is None:
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            import tensorflow as tf

            self._image = tf.keras.applications.MobileNetV2(weights="imagenet")
        return self._image

    def classify_image(self, path: str | Path) -> dict[str, Any]:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        started = time.perf_counter()
        model = self._image_model()
        image = tf.keras.utils.load_img(path, target_size=(224, 224))
        array = tf.keras.utils.img_to_array(image)
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
        predictions = model.predict(array[None, ...], verbose=0)
        decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=5)[0]
        top = [
            {"label": str(label), "name": str(name), "score": round(float(score), 4)}
            for label, name, score in decoded
        ]
        return {
            "top1": top[0],
            "top5": top,
            "latency_s": round(time.perf_counter() - started, 4),
            "model": "MobileNetV2 (ImageNet)",
            "framework": "tensorflow-keras",
        }

    # --- видео: PyTorch/torchvision ---------------------------------------
    def _detection_model(self) -> Any:
        if self._detector is None:
            import torch
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )

            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self._detector = fasterrcnn_resnet50_fpn_v2(
                weights=weights, box_score_thresh=0.5
            ).eval()
            self._detector_categories = list(weights.meta["categories"])
            self._torch = torch  # type: ignore[attr-defined]
        return self._detector

    def detect_video(self, path: str | Path, max_frames: int = 48) -> dict[str, Any]:
        import imageio.v3 as iio
        import torch

        started = time.perf_counter()
        model = self._detection_model()
        categories = self._detector_categories
        detections: list[dict[str, Any]] = []
        frames = 0
        with torch.no_grad():
            for frame in iio.imiter(str(path)):
                if frames >= max_frames:
                    break
                tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
                result = model([tensor])[0]
                frame_items = []
                for label, score, box in zip(
                    result["labels"].tolist(),
                    result["scores"].tolist(),
                    result["boxes"].tolist(),
                    strict=True,
                ):
                    if float(score) < 0.5:
                        continue
                    name = categories[int(label)] if int(label) < len(categories) else str(label)
                    frame_items.append(
                        {
                            "label": name,
                            "score": round(float(score), 4),
                            "box": [round(float(value), 1) for value in box],
                        }
                    )
                detections.append({"frame": frames, "objects": frame_items})
                frames += 1
        seconds = time.perf_counter() - started
        dogs = [
            obj
            for frame in detections
            for obj in frame["objects"]
            if obj["label"].lower() in {"dog", "cat"}
        ]
        return {
            "frames": frames,
            "fps": round(frames / seconds, 2) if seconds else None,
            "dog_detections": len(dogs),
            "mean_dog_score": round(sum(d["score"] for d in dogs) / len(dogs), 4) if dogs else None,
            "frames_with_dog": sum(
                1
                for frame in detections
                if any(obj["label"].lower() in {"dog", "cat"} for obj in frame["objects"])
            ),
            "detections": detections,
            "latency_s": round(seconds, 4),
            "model": "FasterRCNN ResNet50 FPN v2 (COCO)",
            "framework": "pytorch-torchvision",
        }

    # --- локальная LLM: llama.cpp server ----------------------------------
    def generate(self, prompt: str, max_tokens: int = 128) -> dict[str, Any]:
        started = time.perf_counter()
        payload = {
            "model": os.environ.get("BLOCK1_LLM_MODEL", "qwen3-4b"),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            # Qwen3 иначе тратит бюджет на thinking; для коротких проверок он не нужен.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            response = httpx.post(
                f"{self.llm_url.rstrip('/')}/v1/chat/completions",
                json=payload,
                timeout=180,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Локальная LLM недоступна по {self.llm_url}: {exc}. "
                "Запустите scripts/start_llm.sh."
            ) from exc
        data = response.json()
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return {
            "text": str(choice["message"]["content"]).strip(),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(time.perf_counter() - started, 4),
            "model": data.get("model", payload["model"]),
            "framework": "llama.cpp",
        }
