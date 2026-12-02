import math
from collections import Counter


def _norm_text(val):
    if val is None:
        return ""
    s = str(val).strip().lower()
    if s.endswith("s") and len(s) > 3:
        s = s[:-1]
    return s


def _parse_number(val):
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "").replace("%", "")
        return float(cleaned)
    raise ValueError(f"Cannot parse numeric value: {val!r}")


def run(
    task,
    items=None,
    target_color=None,
    target_shape=None,
    min_distance=0.05,
    bars=None,
    query="max",
    candidates=None,
):
    """Deterministic post-processing and verification for visual observations."""
    task_norm = str(task).strip().lower()

    if task_norm == "count_dedup":
        if not isinstance(items, list):
            return {"error": "items must be a list of dicts"}
        want_color = _norm_text(target_color) if target_color else ""
        want_shape = _norm_text(target_shape) if target_shape else ""
        try:
            min_dist = float(min_distance) if min_distance is not None else 0.05
        except (TypeError, ValueError):
            min_dist = 0.05

        matched = []
        filtered_out = 0
        for item in items:
            if not isinstance(item, dict):
                filtered_out += 1
                continue
            c = _norm_text(item.get("color", ""))
            sh = _norm_text(item.get("shape", ""))
            if want_color and c != want_color:
                filtered_out += 1
                continue
            if want_shape and sh != want_shape:
                filtered_out += 1
                continue
            matched.append(item)

        kept = []
        merged_duplicates = 0
        for item in matched:
            x = item.get("x")
            y = item.get("y")
            if x is not None and y is not None:
                try:
                    fx, fy = float(x), float(y)
                except (TypeError, ValueError):
                    kept.append(item)
                    continue
                is_dup = False
                for prev in kept:
                    px, py = prev.get("_fx"), prev.get("_fy")
                    if px is not None and py is not None:
                        if math.hypot(fx - px, fy - py) < min_dist:
                            is_dup = True
                            break
                if is_dup:
                    merged_duplicates += 1
                else:
                    entry = dict(item)
                    entry["_fx"] = fx
                    entry["_fy"] = fy
                    kept.append(entry)
            else:
                kept.append(item)

        return {
            "count": len(kept),
            "raw_matched": len(matched),
            "filtered_out": filtered_out,
            "merged_duplicates": merged_duplicates,
        }

    if task_norm == "bar_compare":
        parsed = []
        if isinstance(bars, dict):
            for k, v in bars.items():
                parsed.append((str(k).strip(), _parse_number(v)))
        elif isinstance(bars, list):
            for entry in bars:
                if isinstance(entry, dict) and "label" in entry and "value" in entry:
                    parsed.append((str(entry["label"]).strip(), _parse_number(entry["value"])))
        if not parsed:
            return {"error": "bars must be a non-empty dict or list of {label, value}"}

        reverse = str(query).strip().lower() != "min"
        ordered = sorted(parsed, key=lambda kv: kv[1], reverse=reverse)
        best_label, best_val = ordered[0]
        margin = round(abs(ordered[0][1] - ordered[1][1]), 6) if len(ordered) > 1 else None
        needs_crop_recheck = margin is not None and best_val != 0 and (margin / abs(best_val)) < 0.05
        return {
            "best_label": best_label,
            "best_value": best_val,
            "margin_to_second": margin,
            "needs_crop_recheck": needs_crop_recheck,
            "ranking": [{"label": k, "value": v} for k, v in ordered],
        }

    if task_norm == "code_check":
        if not isinstance(candidates, list) or not candidates:
            return {"error": "candidates must be a non-empty list of strings"}
        cleaned = [str(c).strip().replace(" ", "") for c in candidates if str(c).strip()]
        if not cleaned:
            return {"error": "no non-empty candidates provided"}
        lengths = Counter(len(c) for c in cleaned)
        target_len = lengths.most_common(1)[0][0]
        same_len = [c for c in cleaned if len(c) == target_len]
        voted_chars = []
        uncertain_positions = []
        for idx in range(target_len):
            col = Counter(c[idx] for c in same_len)
            top_char, top_cnt = col.most_common(1)[0]
            voted_chars.append(top_char)
            if top_cnt < len(same_len):
                uncertain_positions.append(idx)
        return {
            "consensus_code": "".join(voted_chars),
            "target_length": target_len,
            "uncertain_positions": uncertain_positions,
            "sample_count": len(same_len),
        }

    return {"error": f"Unsupported task: {task}"}
