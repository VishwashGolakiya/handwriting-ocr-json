"""Measure agreement between two OCR JSON folders without reference labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import filled_cells, intersection_over_union, normalized_text


def compare_image(first: list[dict], second: list[dict], min_iou: float) -> dict:
    """Pair nonempty boxes once each by their overlap in source-image pixels."""
    candidates = sorted(
        ((intersection_over_union(a, b), ai, bi)
         for ai, a in enumerate(first) for bi, b in enumerate(second)),
        reverse=True,
    )
    used_first: set[int] = set()
    used_second: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for overlap, ai, bi in candidates:
        if overlap < min_iou:
            break
        if ai not in used_first and bi not in used_second:
            used_first.add(ai)
            used_second.add(bi)
            pairs.append((ai, bi, overlap))
    return {
        "first_text_boxes": len(first),
        "second_text_boxes": len(second),
        "paired_boxes": len(pairs),
        "pairs_with_identical_text": sum(
            normalized_text(first[ai]["text"]) == normalized_text(second[bi]["text"])
            for ai, bi, _ in pairs),
        "sum_pair_iou": sum(overlap for _, _, overlap in pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True, help="First folder of *-grid.json files")
    parser.add_argument("--second", type=Path, required=True, help="Second folder of *-grid.json files")
    parser.add_argument("--output", type=Path, required=True, help="Destination for comparison JSON")
    parser.add_argument("--min-iou", type=float, default=0.30, help="Minimum overlap for a box pair")
    args = parser.parse_args()
    if not 0 < args.min_iou <= 1:
        parser.error("--min-iou must be in (0, 1]")
    first_paths = {path.name: path for path in args.first.glob("*-grid.json")}
    second_paths = {path.name: path for path in args.second.glob("*-grid.json")}
    if not first_paths or first_paths.keys() != second_paths.keys():
        parser.error("Both folders must contain the same nonempty set of *-grid.json files")

    per_image = {
        name.removesuffix("-grid.json"): compare_image(
            filled_cells(first_paths[name]), filled_cells(second_paths[name]), args.min_iou)
        for name in sorted(first_paths)
    }
    totals = {key: sum(item[key] for item in per_image.values())
              for key in next(iter(per_image.values()))}
    paired = totals["paired_boxes"]
    total_boxes = totals["first_text_boxes"] + totals["second_text_boxes"]
    totals.update({
        "box_pair_f1": 2 * paired / total_boxes if total_boxes else 0,
        "identical_text_share_of_pairs": totals["pairs_with_identical_text"] / paired if paired else 0,
        "mean_pair_iou": totals["sum_pair_iou"] / paired if paired else 0,
    })
    result = {"matching_iou_threshold": args.min_iou, "images": len(per_image),
              "totals": totals, "per_image": per_image}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(per_image)} images: {totals['box_pair_f1']:.1%} box-pair F1; "
          f"{totals['identical_text_share_of_pairs']:.1%} identical text among paired boxes")
    print("These are agreement measures, not accuracy against reference labels.")
    print(f"Detailed comparison: {args.output}")


if __name__ == "__main__":
    main()
