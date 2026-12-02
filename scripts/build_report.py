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

![Детекция на первом кадре](../artifacts/eval/video-detection.png)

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
registry + 2 slow-теста с реальной моделью, все прошли.

![Swagger UI](../artifacts/eval/api-docs.png)

## 7. Сложности и решения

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

## 8. Ограничения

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

## 9. Воспроизведение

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

## 10. Репозиторий и CI

Код, тесты и GitHub Actions лежат в репозитории
[SlavikJunior/block1-multimodal](https://github.com/SlavikJunior/block1-multimodal).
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
