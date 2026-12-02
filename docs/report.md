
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
# Блок 1, часть 1: четыре модальности и локальная LLM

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

Модель: cointegrated/rubert-tiny-sentiment-balanced, фреймворк: huggingface-transformers.

| ID | Истина | Предсказание | Уверенность |
|---|---|---|---|
| t01 | positive | positive | 0.9969 |
| t02 | positive | positive | 0.8871 |
| t03 | positive | positive | 0.8866 |
| t04 | positive | positive | 0.9564 |
| t05 | negative | negative | 0.9435 |
| t06 | negative | negative | 0.6101 |
| t07 | negative | negative | 0.4135 |
| t08 | negative | negative | 0.7974 |
| t09 | neutral | positive | 0.8877 |
| t10 | neutral | positive | 0.7777 |
| t11 | neutral | neutral | 0.7412 |
| t12 | neutral | neutral | 0.8278 |

**Accuracy: 83.3%** на 12 примерах; средняя
latency 0.210 s.

### 4.2 Аудио

Модель: openai/whisper-tiny, фреймворк: huggingface-transformers.

| ID | WER | Гипотеза |
|---|---|---|
| a01 | 0.0 | the quick brown fox jumps over the lazy dog. |
| a02 | 0.0 | Machine learning models can recognize speech. |
| a03 | 0.0 | Local deployment keeps the data private. |

**Средний WER: 0.000** на 3 фразах.

### 4.3 Изображение

Модель: MobileNetV2 (ImageNet), фреймворк: tensorflow-keras.

| Файл | Top-1 | Score | Top-5 hit |
|---|---|---|---|
| dog.jpg | Samoyed | 0.5864 | да |
| cat.png | Egyptian_cat | 0.5899 | да |
| astronaut.png | football_helmet | 0.0759 | да |
| rocket.png | missile | 0.2727 | да |

**Top-1 accuracy: 100.0%; Top-5: 100.0%.**

### 4.4 Видео

Модель: FasterRCNN ResNet50 FPN v2 (COCO), фреймворк: pytorch-torchvision.

- кадров обработано: 48;
- кадров с детекцией dog/cat: 48;
- средняя уверенность dog/cat: 0.9018;
- throughput: 1.38 FPS на CPU;
- latency: 34.7237 s.

![Детекция на первом кадре](../artifacts/eval/video-detection.png)

### 4.5 Локальная LLM

Модель: Qwen3-4B-Q4_K_M via llama.cpp, фреймворк: llama.cpp; доступна: True.
Проверок пройдено: **3/3**.

| Prompt | Ответ | Pass |
|---|---|---|
| Reply with exactly one word: the capital of France is | Paris. | да |
| What is 2 + 2? Reply with one digit. | 4 | да |
| Name the color of a clear daytime sky in one word. | Blue. | да |

LLM запускается отдельным процессом llama.cpp на `127.0.0.1:8090`; API ходит к
нему по HTTP. Это локальный inference, а не внешний провайдер.

## 5. Продуктовые и инфраструктурные метрики

| Метрика | Значение |
|---|---|
| Запросов | 23 |
| Success rate | 100.0% |
| p50 latency, s | 0.0344 |
| p95 latency, s | 2.2856 |
| CPU одного ядра, % | 936.74 |
| RSS, MB | 2442.9 |
| Wall time, s | 42.16 |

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
