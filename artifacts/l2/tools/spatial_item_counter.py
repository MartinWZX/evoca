import math
import re


def _normalize_token(token: str) -> str:
    t = token.lower().strip()
    if len(t) > 3 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and (t.endswith("xes") or t.endswith("ches") or t.endswith("shes")):
        return t[:-2]
    if len(t) > 2 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _normalize_label(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", str(text).lower()).strip()
    if not cleaned:
        return ""
    tokens = [_normalize_token(tok) for tok in cleaned.split() if tok]
    return " ".join(tokens)


def _canonical_key(label: str) -> str:
    return " ".join(sorted(label.split()))


def _extract_label(item) -> str:
    if isinstance(item, str):
        return _normalize_label(item)
    if isinstance(item, dict):
        if "label" in item and item["label"] is not None:
            return _normalize_label(item["label"])
        parts = []
        for key in ("color", "shape", "type", "name", "category"):
            val = item.get(key)
            if val is not None and str(val).strip():
                parts.append(str(val).strip())
        if parts:
            return _normalize_label(" ".join(parts))
    return ""


def _extract_coords(item):
    if not isinstance(item, dict):
        return None
    if "x" in item and "y" in item and item["x"] is not None and item["y"] is not None:
        return (float(item["x"]), float(item["y"]))
    for key in ("pos", "coords", "center", "point"):
        val = item.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return (float(val[0]), float(val[1]))
    bbox = item.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    return None


def _matches_target(item_label: str, target_label: str) -> bool:
    if not target_label:
        return True
    if item_label == target_label:
        return True
    target_tokens = set(target_label.split())
    item_tokens = set(item_label.split())
    return target_tokens.issubset(item_tokens)


def run(items, target: str = "", min_distance: float = 0.0) -> dict:
    """Count detected items with label normalization, target filtering, and optional spatial deduplication."""
    if isinstance(items, str):
        parsed_items = [s.strip() for s in re.split(r"[,;\n]+", items) if s.strip()]
    elif isinstance(items, (list, tuple)):
        parsed_items = list(items)
    else:
        raise ValueError("items must be a list of dicts/strings or a delimited string")

    min_dist = float(min_distance) if min_distance is not None else 0.0
    norm_target = _normalize_label(target) if target else ""

    kept_by_key = {}
    kept_matched = []
    counts_by_label = {}
    duplicates_removed = 0

    for raw in parsed_items:
        label = _extract_label(raw) or "item"
        key = _canonical_key(label)
        coords = _extract_coords(raw)

        is_dup = False
        if coords is not None and min_dist > 0.0:
            for prev_coords in kept_by_key.get(key, []):
                if math.hypot(coords[0] - prev_coords[0], coords[1] - prev_coords[1]) < min_dist:
                    is_dup = True
                    break

        if is_dup:
            duplicates_removed += 1
            continue

        if coords is not None:
            kept_by_key.setdefault(key, []).append(coords)

        counts_by_label[label] = counts_by_label.get(label, 0) + 1

        if _matches_target(label, norm_target):
            entry = {"index": len(kept_matched) + 1, "label": label}
            if coords is not None:
                entry["x"] = round(coords[0], 3)
                entry["y"] = round(coords[1], 3)
            kept_matched.append(entry)

    return {
        "count": len(kept_matched),
        "target": norm_target or "all",
        "total_input": len(parsed_items),
        "duplicates_removed": duplicates_removed,
        "counts_by_label": counts_by_label,
        "kept_items": kept_matched,
    }
