"""TinyStories corpus preparation, 8192 BPE tokenizer training, and uint16 token bin encoding."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from evoca.paths import project_root, safe_join

logger = logging.getLogger(__name__)


def _generate_synthetic_stories(n_stories: int, seed: int = 42) -> list[str]:
    """Generate deterministic English story corpus for offline/unit testing."""
    import random

    rng = random.Random(seed)
    names = ["Lily", "Tom", "Mia", "Ben", "Sam", "Zoe", "Leo", "Max", "Nora", "Owen"]
    animals = ["cat", "dog", "rabbit", "bird", "fox", "turtle", "duck", "pony"]
    places = ["garden", "forest", "park", "river", "meadow", "hill", "beach", "village"]
    objects = ["red ball", "shiny stone", "warm cake", "wooden boat", "blue kite", "tiny lantern"]
    actions = ["found", "shared", "painted", "carried", "fixed", "followed", "built"]
    feelings = ["happy", "proud", "excited", "calm", "thankful", "curious"]

    stories: list[str] = []
    for i in range(n_stories):
        n1, n2 = rng.sample(names, 2)
        animal = rng.choice(animals)
        place = rng.choice(places)
        obj = rng.choice(objects)
        act = rng.choice(actions)
        feel = rng.choice(feelings)
        story = (
            f"Once upon a time, {n1} walked to the {place} with a little {animal}. "
            f"Near a tall tree, {n1} {act} a {obj} and showed it to {n2}. "
            f"They played together until the sun went down behind the {place}. "
            f"At home, {n1} told Mom about story number {i % 100} and felt very {feel}."
        )
        stories.append(story)
    return stories


def _load_tinystories_texts(
    train_limit: int,
    val_limit: int,
    revision: str = "main",
) -> tuple[list[str], list[str]]:
    """Load TinyStories slices from Hugging Face with hf-mirror fallback."""
    from datasets import load_dataset

    def _fetch(rev: str) -> tuple[list[str], list[str]]:
        ds_train: Any = load_dataset(
            "roneneldan/TinyStories",
            split=f"train[:{train_limit}]",
            revision=rev,
        )
        ds_val: Any = load_dataset(
            "roneneldan/TinyStories",
            split=f"validation[:{val_limit}]",
            revision=rev,
        )
        train_texts = [str(row["text"]) for row in ds_train if row.get("text")]
        val_texts = [str(row["text"]) for row in ds_val if row.get("text")]
        return train_texts, val_texts

    try:
        return _fetch(revision)
    except Exception as first_exc:  # noqa: BLE001
        logger.warning(
            "Default HF download for TinyStories failed (%s); trying hf-mirror", first_exc
        )
        prev_ep = os.environ.get("HF_ENDPOINT")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            return _fetch(revision)
        finally:
            if prev_ep is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = prev_ep


def _train_bpe_tokenizer(texts: list[str], vocab_size: int, out_path: Path) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def _encode_to_bin(tokenizer: Tokenizer, texts: list[str], out_bin: Path) -> int:
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        eos_id = 3
    ids: list[int] = []
    batch_size = 512
    for start in range(0, len(texts), batch_size):
        encodings = tokenizer.encode_batch(texts[start : start + batch_size])
        for enc in encodings:
            ids.extend(enc.ids)
            ids.append(eos_id)
    arr = np.array(ids, dtype=np.uint16)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_bin)
    return int(arr.size)


def prepare_tinystories_data(
    train_limit: int = 20_000,
    val_limit: int = 2_000,
    vocab_size: int = 8192,
    revision: str = "main",
    data_dir: str | Path = "runs/l4",
    tokenizer_path: str | Path = "artifacts/l4/tokenizer.json",
    synthetic_only: bool = False,
    force: bool = False,
) -> dict[str, Path]:
    """Prepare BPE tokenizer and uint16 train/val binary shards inside the workspace."""
    root = project_root()
    out_dir = safe_join(root, data_dir) if not Path(data_dir).is_absolute() else Path(data_dir)
    tok_path = (
        safe_join(root, tokenizer_path)
        if not Path(tokenizer_path).is_absolute()
        else Path(tokenizer_path)
    )
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    if (
        not force
        and tok_path.is_file()
        and train_bin.is_file()
        and val_bin.is_file()
        and train_bin.stat().st_size > 4096
        and val_bin.stat().st_size > 2048
    ):
        return {"tokenizer": tok_path, "train_bin": train_bin, "val_bin": val_bin}

    if synthetic_only:
        train_texts = _generate_synthetic_stories(max(400, min(train_limit, 2000)), seed=42)
        val_texts = _generate_synthetic_stories(max(200, min(val_limit, 800)), seed=1234)
    else:
        train_texts, val_texts = _load_tinystories_texts(
            train_limit=train_limit,
            val_limit=val_limit,
            revision=revision,
        )

    tokenizer = _train_bpe_tokenizer(train_texts, vocab_size=vocab_size, out_path=tok_path)
    n_train = _encode_to_bin(tokenizer, train_texts, train_bin)
    n_val = _encode_to_bin(tokenizer, val_texts, val_bin)
    logger.info("Prepared L4 dataset: train_tokens=%d, val_tokens=%d", n_train, n_val)
    return {"tokenizer": tok_path, "train_bin": train_bin, "val_bin": val_bin}
