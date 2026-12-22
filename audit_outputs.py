"""Validate generated JSON against source images and flag layouts for review.

Missing files and invalid rectangles are errors. Layout flags are heuristics;
they identify images to inspect in the saved overlays.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ocr_table import _images, validate_cells


def _has_overlapping_cells(rows: list[list[dict]]) -> bool:
    """Find boxes from different cells that cover much of the same text area."""
    for row in rows:
        boxes = [cell["bounding_box"] for cell in row if cell["text"]]
        for index, a in enumerate(boxes):
            for b in boxes[index + 1 :]:
                intersection = max(0, min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"])) * max(
                    0, min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"])
                )
                smaller = min(a["width"] * a["height"], b["width"] * b["height"])
                if smaller and intersection / smaller > 0.5:
                    return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Image directory or ZIP")
    parser.add_argument("outputs", type=Path, help="Directory containing generated JSON")
    args = parser.parse_args()
    report = []
    failures = 0
    for name, image in _images(args.images):
        destination = args.outputs / f"{name}-grid.json"
        item = {"image": name, "json": destination.name, "issues": []}
        if not destination.exists():
            item["issues"].append("missing JSON")
            failures += 1
        else:
            try:
                rows = json.loads(destination.read_text(encoding="utf-8"))
                validate_cells(rows, image.shape[1], image.shape[0])
                widths = [len(row) for row in rows]
                filled = sum(bool(cell["text"]) for row in rows for cell in row)
                item.update(rows=len(rows), columns=max(widths, default=0), filled_cells=filled)
                if not rows or filled < 5:
                    item["issues"].append("very little recognized text")
                if len(set(widths)) > 1:
                    item["issues"].append("uneven row widths; grid fallback used")
                if max(widths, default=0) > 9:
                    item["issues"].append("many columns; inspect table lines")
                if rows and max(widths, default=0) < 4:
                    item["issues"].append("few columns; inspect cropped or faint grid")
                if rows and filled / max(1, sum(widths)) < 0.5:
                    item["issues"].append("many empty cells")
                if _has_overlapping_cells(rows):
                    item["issues"].append("overlapping cell boxes; inspect merged text")
            except (ValueError, KeyError, TypeError, IndexError) as error:
                item["issues"].append(f"invalid JSON: {error}")
                failures += 1
        report.append(item)
    args.outputs.mkdir(parents=True, exist_ok=True)
    report_path = args.outputs / "quality-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    flagged = [item for item in report if item["issues"]]
    print(f"Images: {len(report)}; invalid or missing: {failures}; flagged for review: {len(flagged)}")
    for item in flagged:
        print(f"{item['image']}: {', '.join(item['issues'])}")
    print(f"Report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
