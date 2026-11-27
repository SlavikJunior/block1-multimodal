"""Готовит небольшие реальные samples для четырёх модальностей.

Скрипт намеренно не скачивает датасеты целиком: для проверки готовых моделей
достаточно нескольких файлов. Аудио синтезируется локально macOS `say`,
видео собирается из реального изображения через ffmpeg.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"

TEXT_SAMPLES = [
    {"id": "t01", "text": "Отличный товар, всё пришло быстро и в идеальном состоянии.", "label": "positive"},
    {"id": "t02", "text": "Очень доволен покупкой, рекомендую всем друзьям.", "label": "positive"},
    {"id": "t03", "text": "Качество превзошло ожидания, спасибо большое!", "label": "positive"},
    {"id": "t04", "text": "Прекрасная поддержка, помогли за пять минут.", "label": "positive"},
    {"id": "t05", "text": "Ужасное качество, куртка разошлась после первой носки.", "label": "negative"},
    {"id": "t06", "text": "Заказ опоздал на две недели, поддержка не отвечает.", "label": "negative"},
    {"id": "t07", "text": "Не рекомендую, деньги на ветер.", "label": "negative"},
    {"id": "t08", "text": "Брак, возврат не приняли.", "label": "negative"},
    {"id": "t09", "text": "Товар соответствует описанию.", "label": "neutral"},
    {"id": "t10", "text": "Доставка в обычные сроки, упаковка целая.", "label": "neutral"},
    {"id": "t11", "text": "Курьер оставил посылку у двери.", "label": "neutral"},
    {"id": "t12", "text": "Цена средняя по рынку.", "label": "neutral"},
]

AUDIO_SAMPLES = [
    {"id": "a01", "text": "The quick brown fox jumps over the lazy dog."},
    {"id": "a02", "text": "Machine learning models can recognize speech."},
    {"id": "a03", "text": "Local deployment keeps the data private."},
]

IMAGE_SAMPLES = {
    "dog.jpg": {
        "source": "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
        # ImageNet различает породы; засчитываем любую близкую породу семейства.
        "expected": [
            "Siberian husky",
            "Eskimo dog",
            "dogsled",
            "dingo",
            "Samoyed",
            "Pomeranian",
            "keeshond",
            "Arctic fox",
        ],
    },
    "cat.png": {
        "source": "skimage:chelsea",
        "expected": ["tabby", "Egyptian cat", "tiger cat", "cat"],
    },
    "astronaut.png": {
        "source": "skimage:astronaut",
        "expected": ["bulletproof vest", "suit", "military uniform", "football helmet", "space suit"],
    },
    "rocket.png": {"source": "skimage:rocket", "expected": ["missile", "projectile", "rocket"]},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, destination: Path) -> None:
    if destination.exists():
        return
    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


def save_skimage(name: str, destination: Path) -> None:
    if destination.exists():
        return
    from skimage import data, io

    image = getattr(data, name)()
    io.imsave(destination, image, check_contrast=False)


def make_audio() -> None:
    for item in AUDIO_SAMPLES:
        aiff = SAMPLES / f"{item['id']}.aiff"
        wav = SAMPLES / f"{item['id']}.wav"
        if wav.exists():
            continue
        command = ["say", "-o", str(aiff)]
        voice = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
        if "Samantha" in voice:
            command[1:1] = ["-v", "Samantha"]
        subprocess.run([*command, item["text"]], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav)],
            check=True,
        )
        aiff.unlink(missing_ok=True)


def make_video() -> None:
    target = SAMPLES / "clip.mp4"
    if target.exists():
        return
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(SAMPLES / "dog.jpg"),
            "-vf",
            "scale=640:-2,zoompan=z='min(zoom+0.0015,1.35)':d=72:s=640x480:fps=24",
            "-t",
            "3",
            "-pix_fmt",
            "yuv420p",
            str(target),
        ],
        check=True,
    )


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    (SAMPLES / "text_eval.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in TEXT_SAMPLES) + "\n"
    )
    (SAMPLES / "audio_eval.json").write_text(
        json.dumps(AUDIO_SAMPLES, ensure_ascii=False, indent=2) + "\n"
    )
    for name, spec in IMAGE_SAMPLES.items():
        destination = SAMPLES / name
        if spec["source"].startswith("skimage:"):
            save_skimage(spec["source"].split(":", 1)[1], destination)
        else:
            download(spec["source"], destination)
    make_audio()
    make_video()
    manifest = {
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in sorted(SAMPLES.iterdir())
            if path.is_file()
        },
        "images": IMAGE_SAMPLES,
    }
    (SAMPLES / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"samples": len(manifest["files"]), "dir": str(SAMPLES)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
