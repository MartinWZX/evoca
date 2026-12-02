"""Synthetic multimodal vision benchmark suite generated deterministically via PIL."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from evoca.bench.tasks import Task, save_suite_manifest
from evoca.paths import project_root, safe_join

_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (220, 45, 45),
    "blue": (40, 105, 225),
    "green": (35, 165, 75),
    "orange": (235, 140, 20),
}
_SHAPES = ("circle", "square", "triangle")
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


def _draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    cx: int,
    cy: int,
    r: int,
    color: tuple[int, int, int],
) -> None:
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(20, 20, 20), width=2)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(20, 20, 20), width=2)
    else:
        pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
        draw.polygon(pts, fill=color, outline=(20, 20, 20))


def _make_count_shapes(rng: random.Random, dest: Path) -> tuple[str, str]:
    img = Image.new("RGB", (360, 260), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    target_color = rng.choice(list(_COLORS))
    target_shape = rng.choice(_SHAPES)
    target_count = rng.randint(2, 6)
    distractor_count = rng.randint(2, 5)

    # Non-overlapping grid slots
    slots = [(55 + (i % 4) * 82, 55 + (i // 4) * 78) for i in range(12)]
    rng.shuffle(slots)
    idx = 0
    for _ in range(target_count):
        cx, cy = slots[idx]
        idx += 1
        _draw_shape(draw, target_shape, cx, cy, 24, _COLORS[target_color])
    for _ in range(distractor_count):
        cx, cy = slots[idx]
        idx += 1
        other_c = rng.choice([c for c in _COLORS if c != target_color])
        other_s = rng.choice(_SHAPES)
        _draw_shape(draw, other_s, cx, cy, 24, _COLORS[other_c])

    img.save(dest)
    prompt = (
        f"Count how many {target_color} {target_shape}s appear in this image. "
        "Provide the exact integer."
    )
    return prompt, str(target_count)


def _make_read_code(rng: random.Random, dest: Path) -> tuple[str, str]:
    img = Image.new("RGB", (340, 140), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    length = rng.randint(4, 6)
    code = "".join(rng.choice(_ALPHABET) for _ in range(length))
    font = _load_font(48)
    draw.rectangle([10, 10, 330, 130], outline=(180, 180, 180), width=2)
    draw.text((40, 40), code, fill=(15, 23, 42), font=font)
    img.save(dest)
    prompt = "Read the exact alphanumeric code displayed in the image."
    return prompt, code


def _make_bar_chart(rng: random.Random, dest: Path) -> tuple[str, str]:
    img = Image.new("RGB", (380, 260), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    labels = ["A", "B", "C", "D"]
    vals = rng.sample([35, 55, 75, 95, 115, 140, 165], 4)
    font = _load_font(22)
    draw.line([(45, 215), (345, 215)], fill=(30, 30, 30), width=2)
    palette = list(_COLORS.values())
    for i, (lbl, val) in enumerate(zip(labels, vals, strict=True)):
        x0 = 65 + i * 70
        x1 = x0 + 42
        y0 = 215 - val
        draw.rectangle([x0, y0, x1, 215], fill=palette[i], outline=(20, 20, 20), width=2)
        draw.text((x0 + 12, 222), lbl, fill=(20, 20, 20), font=font)
    img.save(dest)
    best_lbl = labels[vals.index(max(vals))]
    prompt = "Which bar (A, B, C, or D) has the largest value in this bar chart? Answer with a single letter."
    return prompt, best_lbl


def _make_compare_size(rng: random.Random, dest: Path) -> tuple[str, str]:
    img = Image.new("RGB", (360, 220), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    c1, c2 = rng.sample(list(_COLORS), 2)
    shape = rng.choice(["circle", "square"])
    r_small, r_big = 26, 56
    if rng.random() < 0.5:
        r1, r2, larger = r_big, r_small, c1
    else:
        r1, r2, larger = r_small, r_big, c2
    _draw_shape(draw, shape, 95, 110, r1, _COLORS[c1])
    _draw_shape(draw, shape, 265, 110, r2, _COLORS[c2])
    img.save(dest)
    if rng.random() < 0.5:
        prompt = f"Which color {shape} is larger in this image ({c1} or {c2})? Answer with the color name."
        ans = larger
    else:
        prompt = f"Which color {shape} is on the left side of this image ({c1} or {c2})? Answer with the color name."
        ans = c1
    return prompt, ans


def build_vision_synth(
    seed: int = 1234,
    counts: dict[Literal["train", "dev", "holdout"], int] | None = None,
    save_manifest: bool = True,
) -> list[Task]:
    rng = random.Random(seed)
    split_counts: dict[Literal["train", "dev", "holdout"], int] = counts or {
        "train": 300,
        "dev": 60,
        "holdout": 60,
    }
    root = project_root()
    tasks: list[Task] = []
    generators = [
        ("count_shapes", _make_count_shapes, "numeric_match"),
        ("read_code", _make_read_code, "exact_ci_match"),
        ("bar_chart", _make_bar_chart, "exact_ci_match"),
        ("compare_size", _make_compare_size, "exact_ci_match"),
    ]
    for split, total in split_counts.items():
        split_dir = safe_join(root, "runs", "bench_images", "vision_synth", split)
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(total):
            kind, gen_fn, scorer = generators[idx % len(generators)]
            tid = f"vision_{split}_{idx:04d}"
            rel_img = f"runs/bench_images/vision_synth/{split}/{tid}.png"
            abs_img = safe_join(root, rel_img)
            prompt, answer = gen_fn(rng, abs_img)
            tasks.append(
                Task(
                    id=tid,
                    suite="vision_synth",
                    split=split,
                    prompt=prompt,
                    image_paths=[rel_img],
                    answer=answer,
                    scorer=scorer,  # type: ignore[arg-type]
                    meta={"kind": kind},
                )
            )
    if save_manifest:
        save_suite_manifest("vision_synth", tasks)
    return tasks
