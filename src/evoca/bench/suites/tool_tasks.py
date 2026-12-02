"""Synthetic tool-intensive benchmark suite (big math, char count, date diff, image crop)."""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from evoca.bench.tasks import Task, save_suite_manifest
from evoca.paths import project_root, safe_join

_WORDS = [
    "strawberry",
    "mississippi",
    "assessment",
    "engineering",
    "architecture",
    "recursive",
    "optimization",
    "multimodal",
    "benchmark",
    "transformer",
]
_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_big_mul(rng: random.Random) -> tuple[str, str]:
    a = rng.randint(10_000_000, 999_999_999)
    b = rng.randint(10_000_000, 999_999_999)
    prompt = f"Compute the exact integer product: {a} * {b}"
    return prompt, str(a * b)


def _make_char_count(rng: random.Random) -> tuple[str, str]:
    parts = [rng.choice(_WORDS) for _ in range(4)]
    text = "_".join(parts)
    letter = rng.choice(["r", "e", "s", "t", "i", "a"])
    cnt = text.count(letter)
    prompt = (
        f"Count the exact number of occurrences of the lowercase letter '{letter}' "
        f"in the string: {text}"
    )
    return prompt, str(cnt)


def _make_date_diff(rng: random.Random) -> tuple[str, str]:
    d1 = date(2020, 1, 1) + timedelta(days=rng.randint(0, 1800))
    delta = rng.randint(37, 980)
    d2 = d1 + timedelta(days=delta)
    prompt = f"How many exact calendar days are between {d1.isoformat()} and {d2.isoformat()}?"
    return prompt, str(delta)


def _make_crop_read(rng: random.Random, dest: Path) -> tuple[str, str]:
    img = Image.new("RGB", (800, 800), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    # Draw faint grid lines dividing 4 quadrants
    draw.line([(400, 0), (400, 800)], fill=(200, 205, 215), width=2)
    draw.line([(0, 400), (800, 400)], fill=(200, 205, 215), width=2)
    quadrants = [
        ("top-left", (40, 40, 360, 360), [0.0, 0.0, 0.5, 0.5]),
        ("top-right", (440, 40, 760, 360), [0.5, 0.0, 1.0, 0.5]),
        ("bottom-left", (40, 440, 360, 760), [0.0, 0.5, 0.5, 1.0]),
        ("bottom-right", (440, 440, 760, 760), [0.5, 0.5, 1.0, 1.0]),
    ]
    font_small = _load_font(16)
    target_idx = rng.randrange(4)
    target_code = ""
    target_name = ""
    target_box: list[float] = []
    for idx, (qname, (x0, y0, x1, y1), norm_box) in enumerate(quadrants):
        code = "".join(rng.choice(_ALPHABET) for _ in range(5))
        tx = rng.randint(x0 + 30, x1 - 120)
        ty = rng.randint(y0 + 30, y1 - 40)
        draw.rectangle(
            [tx - 6, ty - 4, tx + 80, ty + 24], fill=(255, 255, 255), outline=(140, 140, 140)
        )
        draw.text((tx, ty), code, fill=(15, 23, 42), font=font_small)
        if idx == target_idx:
            target_code = code
            target_name = qname
            target_box = norm_box
    img.save(dest)
    prompt = (
        f"Read the small 5-character code located in the {target_name} quadrant "
        f"(normalized bounding box {target_box}) of this 800x800 image."
    )
    return prompt, target_code


def build_tool_tasks(
    seed: int = 1234,
    counts: dict[Literal["train", "dev", "holdout"], int] | None = None,
    save_manifest: bool = True,
) -> list[Task]:
    rng = random.Random(seed)
    split_counts: dict[Literal["train", "dev", "holdout"], int] = counts or {
        "train": 200,
        "dev": 40,
        "holdout": 40,
    }
    root = project_root()
    tasks: list[Task] = []
    kinds = ("big_mul", "char_count", "date_diff", "crop_read")

    for split, total in split_counts.items():
        img_dir = safe_join(root, "runs", "bench_images", "tool_tasks", split)
        img_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(total):
            kind = kinds[idx % len(kinds)]
            tid = f"tool_{split}_{idx:04d}"
            imgs: list[str] = []
            if kind == "big_mul":
                prompt, ans = _make_big_mul(rng)
                scorer = "numeric_match"
            elif kind == "char_count":
                prompt, ans = _make_char_count(rng)
                scorer = "numeric_match"
            elif kind == "date_diff":
                prompt, ans = _make_date_diff(rng)
                scorer = "numeric_match"
            else:
                rel_img = f"runs/bench_images/tool_tasks/{split}/{tid}.png"
                abs_img = safe_join(root, rel_img)
                prompt, ans = _make_crop_read(rng, abs_img)
                imgs = [rel_img]
                scorer = "exact_ci_match"

            tasks.append(
                Task(
                    id=tid,
                    suite="tool_tasks",
                    split=split,
                    prompt=prompt,
                    image_paths=imgs,
                    answer=ans,
                    scorer=scorer,  # type: ignore[arg-type]
                    meta={"kind": kind},
                )
            )
    if save_manifest:
        save_suite_manifest("tool_tasks", tasks)
    return tasks
