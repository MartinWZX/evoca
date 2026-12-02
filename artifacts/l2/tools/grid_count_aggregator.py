from collections import Counter
import re


def run(mode="sum_groups", group_counts=None, candidates=None, expected_type="integer"):
    """Aggregate region/row counts or majority-vote candidates and normalize the final answer."""
    if mode == "sum_groups":
        if not isinstance(group_counts, (list, dict)):
            return {"ok": False, "error": "group_counts must be a list or dict"}
        items = list(group_counts.values()) if isinstance(group_counts, dict) else list(group_counts)
        total = 0
        normalized_groups = []
        for idx, val in enumerate(items):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return {"ok": False, "error": f"invalid numeric count at index {idx}"}
            int_val = int(round(val))
            if int_val < 0:
                return {"ok": False, "error": f"negative count at index {idx}"}
            total += int_val
            normalized_groups.append(int_val)
        return {
            "ok": True,
            "mode": "sum_groups",
            "group_counts": normalized_groups,
            "total": total,
            "final_answer": str(total),
        }

    if mode == "majority_vote":
        if not isinstance(candidates, list) or not candidates:
            return {"ok": False, "error": "candidates must be a non-empty list"}
        cleaned = []
        for raw in candidates:
            text = str(raw).strip()
            if expected_type == "integer":
                m = re.search(r"-?\d+", text)
                if m:
                    cleaned.append(str(int(m.group(0))))
            elif expected_type == "single_letter":
                m = re.search(r"\b([A-Za-z])\b", text)
                if m:
                    cleaned.append(m.group(1).upper())
            elif expected_type == "alphanumeric":
                token = re.sub(r"[^A-Za-z0-9]", "", text).upper()
                if token:
                    cleaned.append(token)
            elif expected_type == "color":
                m = re.search(
                    r"\b(red|blue|green|orange|yellow|purple|black|white|pink|brown|gray|grey)\b",
                    text.lower(),
                )
                if m:
                    cleaned.append(m.group(1))
            else:
                if text:
                    cleaned.append(text)
        if not cleaned:
            return {"ok": False, "error": "no valid candidates after normalization"}
        counts = Counter(cleaned)
        winner, votes = counts.most_common(1)[0]
        return {
            "ok": True,
            "mode": "majority_vote",
            "winner": winner,
            "votes": votes,
            "total_valid": len(cleaned),
            "distribution": dict(counts),
            "final_answer": winner,
        }

    return {"ok": False, "error": f"unsupported mode: {mode}"}
