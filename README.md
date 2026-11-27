# block1-multimodal

Блок 1, часть 1: приложение с четырьмя модальностями и локальной LLM.
Готовые модели, без обучения и внешних API.

| Модальность | Задача | Модель | Фреймворк |
|---|---|---|---|
| Текст | тональность | `cointegrated/rubert-tiny-sentiment-balanced` | Hugging Face |
| Аудио | speech-to-text | `openai/whisper-tiny` | Hugging Face |
| Изображение | классификация | MobileNetV2 (ImageNet) | TensorFlow/Keras |
| Видео | детекция объектов | FasterRCNN ResNet50 FPN v2 | PyTorch/torchvision |
| LLM | генерация | Qwen3-4B Q4_K_M | llama.cpp |

## Быстрый старт

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/prepare_samples.py
scripts/start_llm.sh &                 # локальная LLM, :8090
.venv/bin/python scripts/evaluate.py
PYTHONPATH=src .venv/bin/python -m block1 &   # API, :8080
```

Swagger: <http://127.0.0.1:8080/docs>. Локальная LLM должна быть запущена
отдельно; без неё `/generate` возвращает 503, а не фиктивный ответ.

## API

- `POST /sentiment` — `{"text": "..."}`
- `POST /transcribe` — multipart `file`
- `POST /classify` — multipart `file`
- `POST /detect` — multipart `file`
- `POST /generate` — `{"prompt": "...", "max_tokens": 128}`
- `GET /health`

## Тесты и CI

```sh
PYTHONPATH=src .venv/bin/pytest          # без скачивания весов
ruff check src tests scripts
```

GitHub Actions использует `requirements-ci.txt`: API-тесты подменяют реестр
моделей, поэтому CI не скачивает гигабайты. Реальный inference проверяется
локально скриптом `evaluate.py`.

## Результаты

| Модальность | Метрика | Значение |
|---|---|---|
| Текст | accuracy | 83.3% (10/12) |
| Аудио | mean WER | 0.000 (3/3) |
| Изображение | top-1 / top-5 | 100% / 100% (4/4) |
| Видео | кадры с детекцией | 48/48, dog score 0.902 |
| LLM | pass | 3/3 |
| API | p95 latency / RSS | 7.61 s / 2068.9 MB |

Метрики и ограничения — в [`docs/report.pdf`](docs/report.pdf) и
[`docs/report.md`](docs/report.md); сырые числа — в
`artifacts/eval/results.json`. Репозиторий:
<https://github.com/SlavikJunior/block1-multimodal>.

## Структура

```
src/block1/models.py   ленивые обёртки над моделями
src/block1/api.py      FastAPI
scripts/               samples, оценка, отчёт, запуск LLM/API
tests/                 API на fake registry + slow-тест реальной модели
docs/                  ТЗ и отчёт
```
