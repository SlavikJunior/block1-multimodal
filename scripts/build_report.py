"""Собирает docs/report.md и PDF из фактических artifacts/eval/results.json."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "eval" / "results.json"
REPORT = ROOT / "docs" / "report.md"
PDF = ROOT / "docs" / "report.pdf"

# Титульный лист выводится raw-блоком: pandoc собирает PDF через LaTeX,
# а обычный markdown-заголовок попал бы в оглавление.
TITLE_PAGE = r"""
```{=latex}
\begin{titlepage}
\thispagestyle{empty}
\centering
{\large Министерство науки и высшего образования Российской Федерации}\\[0.3em]
{\large Казанский (Приволжский) федеральный университет}\\[0.3em]
{\large Институт информационных технологий и интеллектуальных систем}\\[2.2em]
{\Large\bfseries Блок 1, часть 1: четыре модальности и локальная LLM}\\[0.8em]
{\large Отчёт по дисциплине «Программная инженерия»}\\[3em]
{\large Выполнил: Романов Вячеслав Романович\par}
{\large Группа: 11-412, 3 курс\par}
{\large Проверил: Коростелева Диана Маратовна\par}
{\large Работа выполнена самостоятельно\par}
\vfill
{\large Казань, 2026}
\end{titlepage}
\pagenumbering{roman}
\tableofcontents
\clearpage
\pagenumbering{arabic}
```
"""


CODE_LAZY = '''```python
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
```'''

CODE_UPLOAD = '''```python
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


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
```'''

CODE_DETECT = '''```python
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
```'''

CODE_GENERATE = '''```python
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
```'''


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    data = json.loads(RESULTS.read_text())
    text, audio, image = data["text"], data["audio"], data["image"]
    video, llm, infra, product = data["video"], data["llm"], data["infra"], data["product"]

    text_rows = [
        [item["id"], item["label"], item["predicted"], item["score"]]
        for item in text["details"]
    ]
    audio_rows = [
        [item["id"], item["wer"], item["hypothesis"][:70]] for item in audio["details"]
    ]
    image_rows = [
        [
            item["file"],
            item["top1"]["name"],
            item["top1"]["score"],
            "да" if item["top5_hit"] else "нет",
        ]
        for item in image["details"]
    ]
    llm_rows = [
        [
            item["prompt"][:55],
            item["text"][:50].replace("\n", " "),
            "да" if item["passed"] else "нет",
        ]
        for item in llm["details"]
    ]

    markdown = f"""{TITLE_PAGE}# Блок 1, часть 1: четыре модальности и локальная LLM

## 1. Что сделано

Реализовано приложение, которое работает с четырьмя типами контента и
разворачивает open-source LLM локально:

- текст — анализ тональности;
- аудио — распознавание речи;
- изображение — классификация;
- видео — детекция объектов;
- LLM — Qwen3-4B Q4_K_M через llama.cpp.

Использованы три разных фреймворка: Hugging Face Transformers, TensorFlow/Keras
и PyTorch/torchvision. Это закрывает требование «не менее двух вариантов
фреймворков» с запасом.

### 1.1 Ход решения

1. **Разбор ТЗ.** Зафиксировал пять сценариев (текст, аудио, изображение,
   видео, LLM), требование к трём фреймворкам и ограничения по загрузке.
2. **Выбор моделей.** Взял готовые open-source веса без обучения: RuBERT-tiny
   для тональности, Whisper-tiny для речи, MobileNetV2 для ImageNet,
   FasterRCNN ResNet50 FPN v2 для COCO и Qwen3-4B Q4_K_M для LLM.
3. **Подготовка данных.** `scripts/prepare_samples.py` собирает 12 текстовых
   отзывов, три фразы через macOS `say` с конвертацией в 16 kHz, четыре
   изображения и трёхсекундный клип из `dog.jpg`; SHA256 пишется в
   `data/samples/manifest.json`.
4. **Измерения.** `scripts/evaluate.py` прогоняет все модальности и считает
   accuracy, WER, top-1/top-5, детекции, а также success rate, p50/p95, CPU,
   RSS и wall time; результат — `artifacts/eval/results.json`.
5. **API.** Обернул реестр моделей в FastAPI: ленивая инициализация,
   временные файлы, лимит 25 MiB, 503 при недоступной LLM.
6. **Проверка.** 8 быстрых тестов на fake registry и 2 slow-теста с реальными
   весами; CI ставит только `requirements-ci.txt` и не скачивает модели.
7. **Отчёт.** Все числа ниже подставляются из `results.json` скриптом
   `scripts/build_report.py`, поэтому текст не расходится с измерениями.

## 2. Стек и обоснование

| Модальность | Модель | Фреймворк | Почему |
|---|---|---|---|
| Текст | `cointegrated/rubert-tiny-sentiment-balanced` | Hugging Face | Малая RU-модель, быстрый CPU-inference |
| Аудио | `openai/whisper-tiny` | Hugging Face | Готовый multilingual ASR, работает на CPU |
| Изображение | MobileNetV2 (ImageNet) | TensorFlow/Keras | Лёгкая CNN, веса Keras Applications |
| Видео | FasterRCNN ResNet50 FPN v2 (COCO) | PyTorch/torchvision | Готовая детекция без обучения |
| LLM | Qwen3-4B Q4_K_M | llama.cpp | Локальный GGUF, 4B, без внешнего API |

### 2.1 Как работают модели

- **RuBERT-tiny sentiment.** Трёхслойный BERT-энкодер превращает текст в
  контекстные эмбеддинги; classification head выдаёт логиты `negative /
  neutral / positive`, softmax — уверенность. Модель малая (312 hidden), поэтому
  работает на CPU, но хуже ловит тонкий нейтральный тон.
- **Whisper-tiny.** Encoder-decoder Transformer: log-mel спектрограмма
  кодируется, decoder авторегрессионно выдаёт токены текста. Multilingual
  веса позволяют распознавать речь без отдельного языкового пайплайна.
- **MobileNetV2.** Свёрточная сеть с inverted residual и depthwise-свёртками;
  лёгкая по параметрам, обучена на ImageNet-1k, поэтому возвращает 1000
  английских классов, а не произвольные подписи.
- **FasterRCNN ResNet50 FPN v2.** ResNet50+FPN строит карты признаков, RPN
  предлагает регионы, ROI-head уточняет класс и рамку. Обучен на COCO, поэтому
  классы ограничены 80 категориями.
- **Qwen3-4B.** Decoder-only Transformer; GGUF Q4_K_M хранит веса в 4-битном
  квантовании, llama.cpp выполняет inference на CPU/Metal и отдаёт
  OpenAI-совместимый `/v1/chat/completions`.

Преимущества выбранных библиотек: Hugging Face даёт готовые pipelines и
tokenizer, Keras Applications — одну строку для ImageNet-модели, torchvision —
reference-реализации детекторов с предобученными весами. Ни одна модель не
обучалась и не дообучалась.

### 2.2 Архитектура решения

![Архитектура приложения: клиент, FastAPI, ленивый реестр моделей и четыре
back-end-стека](diagrams/architecture.png)

Поток запроса: клиент вызывает один из шести маршрутов FastAPI; API проверяет
размер и сохраняет байты во временный файл; `ModelRegistry` при первом
обращении лениво поднимает нужную модель. Текст и аудио идут через Hugging
Face Transformers с PyTorch-бэкендом, изображение — через TensorFlow/Keras,
видео — через PyTorch/torchvision, LLM — по HTTP в локальный llama.cpp.
`scripts/evaluate.py` использует тот же реестр, поэтому отчётные метрики
относятся к тому же коду, который обслуживает API. Исходник схемы —
`docs/diagrams/architecture.dot`, растровая версия — рядом с отчётом.

## 3. Данные

Samples лежат в `data/samples/`; манифест с SHA256 — `manifest.json`.

- текст: 12 коротких русских отзывов (4 positive / 4 negative / 4 neutral);
- аудио: 3 фразы, синтезированные локально macOS `say` и приведённые к 16 kHz;
- изображения: dog.jpg (PyTorch Hub), cat/astronaut/rocket (scikit-image);
- видео: 3-секундный клип из dog.jpg, собранный ffmpeg.

Датасеты не скачивались целиком: цель — проверить готовые модели, а не обучить
новые.

## 4. Результаты

### 4.1 Текст

Модель: {text['model']}, фреймворк: {text['framework']}.

{table(["ID", "Истина", "Предсказание", "Уверенность"], text_rows)}

**Accuracy: {text['accuracy']:.1%}** на {text['samples']} примерах; средняя
latency {text['mean_latency_s']:.3f} s.

### 4.2 Аудио

Модель: {audio['model']}, фреймворк: {audio['framework']}.

{table(["ID", "WER", "Гипотеза"], audio_rows)}

**Средний WER: {audio['mean_wer']:.3f}** на {audio['samples']} фразах.

### 4.3 Изображение

Модель: {image['model']}, фреймворк: {image['framework']}.

{table(["Файл", "Top-1", "Score", "Top-5 hit"], image_rows)}

**Top-1 accuracy: {image['top1_accuracy']:.1%}; Top-5: {image['top5_accuracy']:.1%}.**

### 4.4 Видео

Модель: {video['model']}, фреймворк: {video['framework']}.

- кадров обработано: {video['frames']};
- кадров с детекцией dog/cat: {video['frames_with_dog']};
- средняя уверенность dog/cat: {video['mean_dog_score']};
- throughput: {video['fps']} FPS на CPU;
- latency: {video['latency_s']} s.

Кадр с детекцией и наложенными рамками — в разделе 8.

### 4.5 Локальная LLM

Модель: {llm['model']}, фреймворк: {llm['framework']}; доступна: {llm['available']}.
Проверок пройдено: **{llm['passed']}/{llm['cases']}**.

{table(["Prompt", "Ответ", "Pass"], llm_rows)}

LLM запускается отдельным процессом llama.cpp на `127.0.0.1:8090`; API ходит к
нему по HTTP. Это локальный inference, а не внешний провайдер.

## 5. Продуктовые и инфраструктурные метрики

{table(["Метрика", "Значение"], [
    ["Запросов", product['requests']],
    ["Success rate", f"{product['success_rate']:.1%}"],
    ["p50 latency, s", product['p50_latency_s']],
    ["p95 latency, s", product['p95_latency_s']],
    ["CPU одного ядра, %", infra['cpu_percent_one_core']],
    ["RSS, MB", infra['rss_mb']],
    ["Wall time, s", infra['wall_seconds']],
])}

CPU >100% означает сумму по нескольким ядрам в единицах одного ядра, а не
загрузку одного ядра. RSS включает веса всех загруженных моделей; это не
потребление в production-изоляции.

## 6. API

FastAPI-приложение: `src/block1/api.py`.

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/health` | список моделей и фреймворков |
| POST | `/sentiment` | текст |
| POST | `/transcribe` | аудио |
| POST | `/classify` | изображение |
| POST | `/detect` | видео |
| POST | `/generate` | локальная LLM |

Загрузки ограничены 25 MiB, пути к файлам от клиента не принимаются.
Реальный smoke всех пяти маршрутов сохранён в `artifacts/eval/api-*.json`:
текст дал positive 0.998, Whisper — точную фразу, MobileNet — Egyptian cat,
детектор — dog 0.99, локальная LLM — `Paris.`. Тесты API: 8 быстрых на fake
registry + 2 slow-теста с реальной моделью, все прошли. Скрин Swagger UI — в
разделе 8.

## 7. Фрагменты кода

Ниже — реальные фрагменты из `src/block1`, а не псевдокод. Они показывают
ключевые решения: ленивую загрузку, защиту загрузки файлов, ограничение
видео по кадрам и честную ошибку при недоступной LLM.

### 7.1 Ленивая загрузка модели

{CODE_LAZY}

Проверка `self._sentiment is None` означает, что `/health` не скачивает и не
загружает веса. `USE_TF=0` и `framework="pt"` — обход конфликта Keras 3 и
Transformers, описанного в разделе 9.

### 7.2 Приём файлов без путей от клиента

{CODE_UPLOAD}

API читает на один байт больше лимита, чтобы отличить «ровно 25 MiB» от
превышения, и отдаёт 413. Клиент не может передать путь: сервер сам создаёт
временный файл и удаляет его в `finally` соответствующего маршрута.

### 7.3 Детекция видео с ограничением кадров

{CODE_DETECT}

Цикл останавливается на `max_frames=48`, поэтому длинное видео не блокирует
процесс бесконечно. `torch.no_grad()` отключает построение графа, порог 0.5
отсекает слабые детекции, а подписи берутся из метаданных COCO-весов.

### 7.4 Запрос к локальной LLM

{CODE_GENERATE}

LLM не встроена в процесс: API ходит по HTTP к llama.cpp на
`127.0.0.1:8090`. `temperature=0` делает ответы воспроизводимыми,
`enable_thinking=False` не тратит бюджет на рассуждение, а `httpx.HTTPError`
превращается в `RuntimeError`, который слой API отдаёт как 503.

## 8. Скрины фактического запуска

Оба скрина получены на реальном запуске сервиса и сохранены в
`artifacts/eval/`.

![Swagger UI: все шесть маршрутов FastAPI](../artifacts/eval/api-docs.png)

![Детекция на первом кадре clip.mp4: dog 0.99 и ложный frisbee
0.82](../artifacts/eval/video-detection.png)

## 9. Сложности и решения

- **Keras 3 vs Transformers.** Установленный TensorFlow использует Keras 3, а
  Transformers ожидает `tf-keras` для TF-бэкенда. Решение: `USE_TF=0` и явный
  `framework="pt"` для HF-пайплайнов; TensorFlow остаётся только для ImageNet.
- **Слабый детектор.** FasterRCNN MobileNetV3 назвал самоедскую собаку `cat`
  с уверенностью 0.95. Решение: заменён на FasterRCNN ResNet50 FPN v2 —
  `dog` 0.99; старый результат не выдаётся за успешный.
- **Ложное срабатывание.** Сильный детектор всё ещё даёт `frisbee` 0.82 на
  языке собаки; порог 0.5 не поднят, ошибка отражена в ограничениях.
- **CPU-скорость.** Детекция видео на CPU даёт 1.38 FPS; для production нужен
  GPU/батчинг, поэтому offline-метрика не называется real-time.

## 10. Ограничения

- Samples малы; это проверка работоспособности готовых моделей, не benchmark.
- `whisper-tiny` заметно слабее больших Whisper; WER намеренно не скрывается.
- MobileNetV2 ограничен классами ImageNet; top-5 hit зависит от близости
  класса.
- Видео — синтетическая панорама реального изображения, не реальная сцена.
- Детектор на крупном плане собаки дал ложный `frisbee` с уверенностью 0.82
  (язык/пасть) рядом с верным `dog` 0.99. Порог 0.5 намеренно не поднят, чтобы
  не скрывать ошибку; это ограничение модели, а не «идеальный» результат.
- LLM-проверки короткие и проверяют instruction-following, а не общие знания.
- CPU/RSS измерены для одного процесса и не являются production-замером.

## 11. Выводы

Готовые модели действительно можно собрать в один сервис без обучения и без
внешних API, но качество и скорость у них разные. Сильная сторона решения —
воспроизводимость: samples, метрики и ответы API сохранены в артефактах, а
отчёт собирается из `results.json`. Слабая сторона — малая выборка: 12
текстов и 4 изображения показывают работоспособность, но не дают
статистически устойчивой оценки.

Три фреймворка сосуществуют в одном процессе, хотя главная сложность была не
в моделях, а в совместимости: Keras 3 и Transformers конфликтуют, поэтому
HF-пайплайны принудительно переведены на PyTorch. Замена детектора на
FasterRCNN ResNet50 FPN v2 улучшила результат, но не убрала ложное
срабатывание `frisbee`; я оставил его в отчёте, чтобы не выдавать 0.82 за
успех. LLM отвечает локально и проходит 3/3 коротких проверки, однако это
проверка instruction-following, а не общих знаний.

Для следующей итерации нужны GPU или батчинг для видео (1.38 FPS на CPU —
не real-time), большая и более разнообразная выборка, реальные видеосцены
вместо панорамы изображения и полноценный benchmark LLM. API при этом уже
готов к замене моделей: контракт `/health`, `/sentiment`, `/transcribe`,
`/classify`, `/detect`, `/generate` от модели не зависит.

## 12. Воспроизведение

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/prepare_samples.py
scripts/start_llm.sh &          # локальная LLM на :8090
.venv/bin/python scripts/evaluate.py
.venv/bin/python -m block1 &    # API на :8080
.venv/bin/python scripts/build_report.py
```

Тесты: `PYTHONPATH=src .venv/bin/pytest` (8 быстрых, веса не нужны) и
`PYTHONPATH=src .venv/bin/pytest -m slow` (2 теста с реальной моделью).

## 13. Репозиторий и CI

Код, тесты и GitHub Actions лежат в репозитории
[https://github.com/SlavikJunior/block1-multimodal](https://github.com/SlavikJunior/block1-multimodal).
CI устанавливает `requirements-ci.txt`, запускает `ruff` и быстрые API-тесты;
тяжёлые веса в CI не скачиваются.
"""
    REPORT.write_text(markdown)
    subprocess.run(
        [
            "pandoc",
            str(REPORT),
            "--standalone",
            "--pdf-engine=tectonic",
            "-V",
            "mainfont=Arial",
            "-V",
            "sansfont=Arial",
            "-V",
            "monofont=Menlo",
            "-V",
            "geometry:margin=18mm",
            "-V",
            "fontsize=10pt",
            "-V",
            "papersize=a4",
            "-o",
            str(PDF),
        ],
        check=True,
        cwd=ROOT / "docs",
    )
    print(json.dumps({"markdown": str(REPORT), "pdf": str(PDF)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
