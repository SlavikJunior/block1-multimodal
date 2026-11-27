"""Реальные измерения четырёх модальностей и локальной LLM.

Запускать после `prepare_samples.py` и `start_llm.sh`. Результаты пишутся в
`artifacts/eval/results.json`; изображение с детекциями — рядом.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import psutil

from block1.models import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"

LLM_CASES = [
    {"prompt": "Reply with exactly one word: the capital of France is", "expected": "paris"},
    {"prompt": "What is 2 + 2? Reply with one digit.", "expected": "4"},
    {"prompt": "Name the color of a clear daytime sky in one word.", "expected": "blue"},
]


def levenshtein(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref = reference.lower().strip().split()
    hyp = hypothesis.lower().strip().split()
    return levenshtein(ref, hyp) / max(len(ref), 1)


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 4)


def draw_detections(result: dict[str, Any], output: Path) -> None:
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    frame = next(iio.imiter(str(SAMPLES / "clip.mp4")))
    image = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(image)
    for item in result["detections"][0]["objects"]:
        box = item["box"]
        draw.rectangle(box, outline="lime", width=3)
        draw.text((box[0] + 4, box[1] + 4), f"{item['label']} {item['score']:.2f}", fill="lime")
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "eval")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    registry = ModelRegistry()
    process = psutil.Process()
    cpu_before = process.cpu_times()
    started = time.perf_counter()
    latencies: list[float] = []
    results: dict[str, Any] = {}

    # --- текст -------------------------------------------------------------
    rows = [json.loads(line) for line in (SAMPLES / "text_eval.jsonl").read_text().splitlines()]
    text_results = []
    for row in rows:
        prediction = registry.sentiment(row["text"])
        latencies.append(prediction["latency_s"])
        text_results.append(
            {
                **row,
                "predicted": prediction["label"],
                "score": prediction["score"],
                "latency_s": prediction["latency_s"],
            }
        )
    correct = sum(item["label"] == item["predicted"] for item in text_results)
    results["text"] = {
        "model": "cointegrated/rubert-tiny-sentiment-balanced",
        "framework": "huggingface-transformers",
        "samples": len(rows),
        "accuracy": round(correct / len(rows), 4),
        "mean_latency_s": round(statistics.mean(item["latency_s"] for item in text_results), 4),
        "details": text_results,
    }

    # --- аудио -------------------------------------------------------------
    audio_refs = json.loads((SAMPLES / "audio_eval.json").read_text())
    audio_results = []
    for item in audio_refs:
        prediction = registry.transcribe(SAMPLES / f"{item['id']}.wav")
        latencies.append(prediction["latency_s"])
        audio_results.append(
            {
                "id": item["id"],
                "reference": item["text"],
                "hypothesis": prediction["text"],
                "wer": round(wer(item["text"], prediction["text"]), 4),
                "latency_s": prediction["latency_s"],
            }
        )
    results["audio"] = {
        "model": "openai/whisper-tiny",
        "framework": "huggingface-transformers",
        "samples": len(audio_results),
        "mean_wer": round(statistics.mean(item["wer"] for item in audio_results), 4),
        "details": audio_results,
    }

    # --- изображение -------------------------------------------------------
    manifest = json.loads((SAMPLES / "manifest.json").read_text())
    image_results = []
    for name, spec in manifest["images"].items():
        prediction = registry.classify_image(SAMPLES / name)
        latencies.append(prediction["latency_s"])
        labels = [item["name"].replace("_", " ") for item in prediction["top5"]]
        expected = [label.lower() for label in spec["expected"]]
        top1_hit = any(expected_item in labels[0].lower() for expected_item in expected)
        top5_hit = any(
            expected_item in label.lower() for expected_item in expected for label in labels
        )
        image_results.append(
            {
                "file": name,
                "expected": spec["expected"],
                "top1": prediction["top1"],
                "top5": labels,
                "top1_hit": top1_hit,
                "top5_hit": top5_hit,
                "latency_s": prediction["latency_s"],
            }
        )
    results["image"] = {
        "model": "MobileNetV2 (ImageNet)",
        "framework": "tensorflow-keras",
        "samples": len(image_results),
        "top1_accuracy": round(sum(item["top1_hit"] for item in image_results) / len(image_results), 4),
        "top5_accuracy": round(sum(item["top5_hit"] for item in image_results) / len(image_results), 4),
        "details": image_results,
    }

    # --- видео -------------------------------------------------------------
    video = registry.detect_video(SAMPLES / "clip.mp4")
    latencies.append(video["latency_s"])
    draw_detections(video, args.output / "video-detection.png")
    label_counts: dict[str, int] = {}
    for frame in video["detections"]:
        for item in frame["objects"]:
            label_counts[item["label"]] = label_counts.get(item["label"], 0) + 1
    results["video"] = {
        "model": video["model"],
        "framework": video["framework"],
        "frames": video["frames"],
        "fps": video["fps"],
        "frames_with_dog": video["frames_with_dog"],
        "dog_detections": video["dog_detections"],
        "mean_dog_score": video["mean_dog_score"],
        "label_counts": label_counts,
        "latency_s": video["latency_s"],
    }

    # --- локальная LLM -----------------------------------------------------
    llm_results = []
    for case in LLM_CASES:
        try:
            prediction = registry.generate(case["prompt"], max_tokens=128)
            passed = case["expected"] in prediction["text"].lower()
            latencies.append(prediction["latency_s"])
            llm_results.append({**case, **prediction, "passed": passed})
        except RuntimeError as exc:
            llm_results.append({**case, "error": str(exc), "passed": False})
    results["llm"] = {
        "model": "Qwen3-4B-Q4_K_M via llama.cpp",
        "framework": "llama.cpp",
        "available": all("error" not in item for item in llm_results),
        "cases": len(llm_results),
        "passed": sum(item["passed"] for item in llm_results),
        "details": llm_results,
    }

    # --- инфраструктура и продукт -----------------------------------------
    cpu_after = process.cpu_times()
    cpu_seconds = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
    wall_seconds = time.perf_counter() - started
    results["infra"] = {
        "cpu_percent_one_core": round(100 * cpu_seconds / wall_seconds, 2),
        "rss_mb": round(process.memory_info().rss / 1_000_000, 1),
        "wall_seconds": round(wall_seconds, 2),
        "machine": "Apple Silicon, macOS",
    }
    failed_llm = sum("error" in item for item in llm_results)
    results["product"] = {
        "requests": len(latencies) + failed_llm,
        "success_rate": round(len(latencies) / (len(latencies) + failed_llm), 4),
        "p50_latency_s": percentile(latencies, 0.5),
        "p95_latency_s": percentile(latencies, 0.95),
        "mean_latency_s": round(statistics.mean(latencies), 4),
    }
    (args.output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "text_accuracy": results["text"]["accuracy"],
                "mean_wer": results["audio"]["mean_wer"],
                "image_top5": results["image"]["top5_accuracy"],
                "video_fps": results["video"]["fps"],
                "llm_passed": f"{results['llm']['passed']}/{results['llm']['cases']}",
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
