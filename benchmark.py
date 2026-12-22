"""Score two OCR result folders against labeled text and rectangles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def filled_cells(path: Path) -> list[dict]:
    """Ignore empty table cells because they contain no text to recognize."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [cell for row in rows for cell in row if cell["text"].strip()]


def intersection_over_union(first: dict, second: dict) -> float:
    """Measure rectangle overlap in the source image's pixel coordinates."""
    a, b = first["bounding_box"], second["bounding_box"]
    width = max(0, min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"]))
    height = max(0, min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"]))
    intersection = width * height
    if not intersection:
        return 0.0
    area_a = (a["x_max"] - a["x_min"]) * (a["y_max"] - a["y_min"])
    area_b = (b["x_max"] - b["x_min"]) * (b["y_max"] - b["y_min"])
    return intersection / (area_a + area_b - intersection)


def normalized_text(value: str) -> str:
    """Ignore case and repeated whitespace while retaining punctuation."""
    return " ".join(value.casefold().split())


def edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for row, letter in enumerate(first, 1):
        current = [row]
        for column, other in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (letter != other)))
        previous = current
    return previous[-1]


def score_image(labels: list[dict], predictions: list[dict], min_iou: float) -> dict:
    """Pair boxes greedily by overlap, with each box used at most once."""
    candidates = sorted(
        ((intersection_over_union(reference, result), li, pi)
         for li, reference in enumerate(labels)
         for pi, result in enumerate(predictions)),
        reverse=True,
    )
    used_labels: set[int] = set()
    used_predictions: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for overlap, li, pi in candidates:
        if overlap < min_iou:
            break
        if li not in used_labels and pi not in used_predictions:
            used_labels.add(li)
            used_predictions.add(pi)
            pairs.append((li, pi, overlap))

    exact = sum(normalized_text(labels[li]["text"]) ==
                normalized_text(predictions[pi]["text"])
                for li, pi, _ in pairs)
    edits = sum(edit_distance(normalized_text(labels[li]["text"]),
                              normalized_text(predictions[pi]["text"]))
                for li, pi, _ in pairs)
    # A missed label costs its full text length in character error rate.
    edits += sum(len(normalized_text(cell["text"]))
                 for li, cell in enumerate(labels) if li not in used_labels)
    return {
        "labeled_cells": len(labels),
        "predicted_cells": len(predictions),
        "matched_boxes": len(pairs),
        "exact_text_matches": exact,
        "reference_characters": sum(len(normalized_text(cell["text"])) for cell in labels),
        "character_edits_including_misses": edits,
        "sum_matched_iou": sum(overlap for _, _, overlap in pairs),
    }


def summarize(per_image: dict[str, dict]) -> dict:
    totals = {key: sum(item[key] for item in per_image.values())
              for key in next(iter(per_image.values()))}
    reference = totals["labeled_cells"]
    predicted = totals["predicted_cells"]
    matched = totals["matched_boxes"]
    totals.update({
        "box_precision": matched / predicted if predicted else 0,
        "box_recall": matched / reference if reference else 0,
        "box_f1": 2 * matched / (predicted + reference) if predicted + reference else 0,
        "exact_text_recall": totals["exact_text_matches"] / reference if reference else 0,
        "character_error_rate": totals["character_edits_including_misses"] /
                                totals["reference_characters"] if totals["reference_characters"] else 0,
        "mean_matched_iou": totals["sum_matched_iou"] / matched if matched else 0,
    })
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Folder of labeled *-grid.json files")
    parser.add_argument("--accurate", type=Path, required=True, help="Accurate preset JSON folder")
    parser.add_argument("--fast", type=Path, required=True, help="Fast preset JSON folder")
    parser.add_argument("--output", type=Path, required=True, help="Destination for benchmark metrics JSON")
    parser.add_argument("--min-iou", type=float, default=0.30, help="Minimum box overlap to count a match")
    args = parser.parse_args()
    if not 0 < args.min_iou <= 1:
        parser.error("--min-iou must be in (0, 1]")
    label_paths = sorted(args.labels.glob("*-grid.json"))
    if not label_paths:
        parser.error(f"No *-grid.json labels found in {args.labels}")

    results: dict = {"matching_iou_threshold": args.min_iou, "images": len(label_paths),
                     "presets": {}}
    for preset, folder in (("accurate", args.accurate), ("fast", args.fast)):
        per_image: dict[str, dict] = {}
        for label_path in label_paths:
            prediction_path = folder / label_path.name
            if not prediction_path.is_file():
                parser.error(f"Missing {preset} result: {prediction_path}")
            per_image[label_path.name.removesuffix("-grid.json")] = score_image(
                filled_cells(label_path), filled_cells(prediction_path), args.min_iou)
        results["presets"][preset] = {"totals": summarize(per_image),
                                      "per_image": per_image}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for preset, values in results["presets"].items():
        totals = values["totals"]
        print(f"{preset}: box F1 {totals['box_f1']:.1%}, "
              f"exact-text recall {totals['exact_text_recall']:.1%}, "
              f"character error rate {totals['character_error_rate']:.1%}")
    print(f"Detailed metrics: {args.output}")


if __name__ == "__main__":
    main()
