"""Multimodal PIL image crop/zoom tool returning cropped image path for visual inspection."""

from __future__ import annotations

import uuid
from typing import Any

from PIL import Image

from evoca.agent.tools.base import Tool, ToolResult
from evoca.paths import project_root, safe_join


class ImageCropTool(Tool):
    name = "image_crop"
    description = (
        "Crop and zoom a region [x1, y1, x2, y2] (normalized 0.0-1.0 or pixel coords) "
        "from the current task image so you can inspect fine details."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "box": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "[x1, y1, x2, y2] normalized (0..1) or pixel coordinates",
            },
            "image_index": {
                "type": "integer",
                "default": 0,
                "description": "Index of the image in the task (default 0)",
            },
        },
        "required": ["box"],
    }

    def execute(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> ToolResult:
        ctx = context or {}
        image_paths = ctx.get("image_paths") or []
        if not image_paths:
            return ToolResult(output="No image attached to current task.", ok=False)
        idx = int(args.get("image_index", 0))
        if idx < 0 or idx >= len(image_paths):
            return ToolResult(output=f"Invalid image_index {idx}", ok=False)
        box = args.get("box")
        if not isinstance(box, list) or len(box) != 4:
            return ToolResult(output="box must be a 4-element list [x1, y1, x2, y2]", ok=False)

        root = project_root()
        src_path = safe_join(root, str(image_paths[idx]))
        with Image.open(src_path) as img:
            w, h = img.size
            x1, y1, x2, y2 = [float(v) for v in box]
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
                px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
            else:
                px1, py1, px2, py2 = int(x1), int(y1), int(x2), int(y2)
            px1, py1 = max(0, min(px1, w - 1)), max(0, min(py1, h - 1))
            px2, py2 = max(px1 + 1, min(px2, w)), max(py1 + 1, min(py2, h))
            cropped = img.crop((px1, py1, px2, py2))
            if cropped.width < 320 and cropped.height < 320:
                cropped = cropped.resize(
                    (cropped.width * 2, cropped.height * 2), Image.Resampling.BICUBIC
                )

            rel_out = f"runs/sandbox/crops/crop_{uuid.uuid4().hex[:8]}.png"
            out_path = safe_join(root, rel_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(out_path)

        return ToolResult(
            output=f"Cropped region ({px1},{py1},{px2},{py2}) attached as a zoomed image.",
            image_paths=[rel_out],
            ok=True,
        )
