"""Extract handwritten text and pixel bounding rectangles from images."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MODEL_PRESETS = {
    "accurate": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"),
    "fast": ("PP-OCRv5_mobile_det", "en_PP-OCRv5_mobile_rec"),
}


@dataclass(frozen=True)
class Token:
    text: str
    score: float
    box: tuple[int, int, int, int]

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


@dataclass(frozen=True)
class GridLine:
    """Horizontal: position is y at image center. Vertical: x at center."""

    position: float
    slope: float
    span: float
    longest: float = 0.0

    def at(self, coordinate: float, reference: float) -> float:
        return self.position + self.slope * (coordinate - reference)


def _cluster_lines(
    candidates: list[GridLine], tolerance: float
) -> list[GridLine]:
    groups: list[list[GridLine]] = []
    for candidate in sorted(candidates, key=lambda line: line.position):
        if groups and abs(candidate.position - np.median([x.position for x in groups[-1]])) <= tolerance:
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    lines = []
    for group in groups:
        weights = np.array([line.span for line in group], dtype=float)
        lines.append(
            GridLine(
                float(np.average([line.position for line in group], weights=weights)),
                float(np.average([line.slope for line in group], weights=weights)),
                float(sum(line.span for line in group)),
                float(max(line.span for line in group)),
            )
        )
    return lines


def _line_coverage(mask: np.ndarray, line: GridLine, vertical: bool) -> float:
    """Fraction of a fitted line that actually crosses dark pixels."""
    height, width = mask.shape
    length = height if vertical else width
    reference = length / 2
    positions = np.arange(4, length - 4, 4, dtype=int)
    if not len(positions):
        return 0.0
    predicted = np.rint(line.position + line.slope * (positions - reference)).astype(int)
    radius = max(2, min(width, height) // 300)
    offsets = np.arange(-radius, radius + 1)
    if vertical:
        xs = np.clip(predicted[:, None] + offsets[None, :], 0, width - 1)
        dark = mask[positions[:, None], xs]
    else:
        ys = np.clip(predicted[:, None] + offsets[None, :], 0, height - 1)
        dark = mask[ys, positions[:, None]]
    return float(np.mean(np.any(dark > 0, axis=1)))


def detect_grid(image: np.ndarray, tokens: list[Token] | None = None) -> tuple[list[GridLine], list[GridLine]]:
    """Find long ruled lines, including moderately slanted photographed tables."""

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 12
    )
    segments = cv2.HoughLinesP(
        mask, 1, np.pi / 1800, threshold=max(35, min(width, height) // 20),
        minLineLength=max(35, min(width, height) // 6),
        maxLineGap=max(12, min(width, height) // 60),
    )
    if segments is None:
        return [], []

    horizontal: list[GridLine] = []
    vertical: list[GridLine] = []
    for raw in segments[:, 0]:
        x1, y1, x2, y2 = (int(value) for value in raw)
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) >= width * 0.28 and abs(dy) <= abs(dx) * 0.18:
            slope = dy / dx
            position = y1 + slope * (width / 2 - x1)
            length = math.hypot(dx, dy)
            horizontal.append(GridLine(position, slope, length, length))
        if abs(dy) >= height * 0.20 and abs(dx) <= abs(dy) * 0.28:
            slope = dx / dy
            position = x1 + slope * (height / 2 - y1)
            length = math.hypot(dx, dy)
            vertical.append(GridLine(position, slope, length, length))

    rows = _cluster_lines(horizontal, max(5, height * 0.005))
    columns = [
        line for line in _cluster_lines(vertical, max(5, width * 0.006))
        if line.span >= height * 0.8 and _line_coverage(mask, line, True) >= 0.67
    ]
    if len(columns) > 10:
        # Two sheets can overlap in one photo. The foreground table's ruled
        # borders usually share an angle; background lines form a small group.
        slope_groups = [
            [line for line in columns if start <= line.slope <= start + 0.025]
            for start in (line.slope for line in columns)
        ]
        dominant = max(slope_groups, key=lambda group: (len(group), group[-1].position - group[0].position))
        if len(dominant) >= 3 and dominant[-1].position - dominant[0].position >= width * 0.55:
            columns = dominant
    if tokens is not None and len(rows) >= 3:
        gaps = np.diff([line.position for line in rows])
        typical_gap = float(np.median(gaps))
        # Cropped photographs sometimes contain a narrow empty strip before
        # the first table row or after the last one.
        if rows[1].position - rows[0].position < typical_gap * 0.7:
            if not any(rows[0].at(token.cx, width / 2) <= token.cy < rows[1].at(token.cx, width / 2) for token in tokens):
                rows.pop(0)
        if rows[-1].position - rows[-2].position < typical_gap * 0.7:
            if not any(rows[-2].at(token.cx, width / 2) <= token.cy < rows[-1].at(token.cx, width / 2) for token in tokens):
                rows.pop()

        completed = [rows[0]]
        for top, bottom in zip(rows, rows[1:]):
            if bottom.position - top.position > typical_gap * 1.45:
                slope = (top.slope + bottom.slope) / 2
                normalized = sorted(
                    token.cy - slope * (token.cx - width / 2)
                    for token in tokens
                    if top.at(token.cx, width / 2) <= token.cy < bottom.at(token.cx, width / 2)
                )
                groups: list[list[float]] = []
                for coordinate in normalized:
                    if groups and coordinate - float(np.median(groups[-1])) <= typical_gap * 0.42:
                        groups[-1].append(coordinate)
                    else:
                        groups.append([coordinate])
                for before, after in zip(groups, groups[1:]):
                    split = (float(np.median(before)) + float(np.median(after))) / 2
                    if top.position + 8 < split < bottom.position - 8:
                        completed.append(GridLine(split, slope, 0))
            completed.append(bottom)
        rows = sorted(completed, key=lambda line: line.position)

        if tokens and height - rows[-1].position >= typical_gap * 0.3:
            if any(token.cy >= rows[-1].at(token.cx, width / 2) for token in tokens):
                rows.append(GridLine(float(height), rows[-1].slope, 0))
    # A photograph's edge can look like a table border. Drop the narrow strip
    # only when OCR found no text inside it; row numbers often occupy it.
    if tokens is not None and len(columns) >= 3:
        left, next_line = columns[:2]
        if left.position <= width * 0.02 and next_line.position - left.position <= width * 0.075:
            if not any(left.at(token.cy, height / 2) <= token.cx < next_line.at(token.cy, height / 2) for token in tokens):
                columns.pop(0)
    if tokens is not None and len(columns) >= 3:
        previous, right = columns[-2:]
        if right.position >= width * 0.98 and right.position - previous.position <= width * 0.075:
            if not any(previous.at(token.cy, height / 2) <= token.cx < right.at(token.cy, height / 2) for token in tokens):
                columns.pop()
    # A grid needs two boundaries in each direction. Reject implausible line
    # collections rather than fabricating empty cells across a whole page.
    if len(rows) < 3 or len(columns) < 3:
        return [], []
    if len(rows) > 100 or len(columns) > 20:
        return [], []
    return rows, columns


def _index_between(position: float, boundaries: list[float]) -> int | None:
    for index in range(len(boundaries) - 1):
        if boundaries[index] <= position < boundaries[index + 1]:
            return index
    if boundaries and position == boundaries[-1]:
        return len(boundaries) - 2
    return None


def _box_dict(box: tuple[int, int, int, int]) -> dict[str, int]:
    x0, y0, x1, y1 = box
    return {
        "x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1,
        "width": x1 - x0, "height": y1 - y0,
    }


def _empty_cell() -> dict:
    return {"text": "", "bounding_box": _box_dict((0, 0, 0, 0))}


def _cell_from_tokens(tokens: list[Token]) -> dict:
    if not tokens:
        return _empty_cell()
    ordered = sorted(tokens, key=lambda token: (token.cy, token.box[0]))
    pieces = []
    previous = None
    for token in ordered:
        if previous is not None:
            gap = token.box[0] - previous.box[2]
            same_line = abs(token.cy - previous.cy) < max(8, (token.box[3] - token.box[1]) * 0.6)
            if not same_line or gap > max(5, (token.box[3] - token.box[1]) * 0.25):
                pieces.append(" ")
        pieces.append(token.text.strip())
        previous = token
    box = (
        min(token.box[0] for token in tokens),
        min(token.box[1] for token in tokens),
        max(token.box[2] for token in tokens),
        max(token.box[3] for token in tokens),
    )
    return {"text": "".join(pieces).strip(), "bounding_box": _box_dict(box)}


def _outside_rows(tokens: list[Token], columns: list[GridLine], height: int) -> list[list[dict]]:
    if not tokens:
        return []
    groups: list[list[Token]] = []
    for token in sorted(tokens, key=lambda item: item.cy):
        if groups and token.cy - np.median([item.cy for item in groups[-1]]) <= max(12, token.box[3] - token.box[1]):
            groups[-1].append(token)
        else:
            groups.append([token])
    output = []
    for group in groups:
        cells: list[list[Token]] = [[] for _ in range(len(columns) - 1)]
        for token in group:
            x_boundaries = [line.at(token.cy, height / 2) for line in columns]
            index = _index_between(token.cx, x_boundaries)
            if index is None:
                index = 0 if token.cx < x_boundaries[0] else len(cells) - 1
            cells[index].append(token)
        output.append([_cell_from_tokens(cell) for cell in cells])
    return output


def arrange_tokens(
    tokens: list[Token], image_shape: tuple[int, int, int],
    rows: list[GridLine], columns: list[GridLine],
) -> list[list[dict]]:
    height, width = image_shape[:2]
    if not rows or not columns:
        # Free-form fallback: one JSON row per text line, sorted left to right.
        groups: list[list[Token]] = []
        for token in sorted(tokens, key=lambda item: item.cy):
            if groups and token.cy - np.median([item.cy for item in groups[-1]]) <= max(10, token.box[3] - token.box[1]) * 0.65:
                groups[-1].append(token)
            else:
                groups.append([token])
        return [[_cell_from_tokens([token]) for token in sorted(group, key=lambda item: item.cx)] for group in groups]

    grid: list[list[list[Token]]] = [
        [[] for _ in range(len(columns) - 1)] for _ in range(len(rows) - 1)
    ]
    before: list[Token] = []
    after: list[Token] = []
    for token in tokens:
        y_boundaries = [line.at(token.cx, width / 2) for line in rows]
        row = _index_between(token.cy, y_boundaries)
        if row is None:
            (before if token.cy < y_boundaries[0] else after).append(token)
            continue
        x_boundaries = [line.at(token.cy, height / 2) for line in columns]
        column = _index_between(token.cx, x_boundaries)
        if column is None:
            column = 0 if token.cx < x_boundaries[0] else len(columns) - 2
        grid[row][column].append(token)

    return (
        _outside_rows(before, columns, height)
        + [[_cell_from_tokens(cell) for cell in row] for row in grid]
        + _outside_rows(after, columns, height)
    )


def _ink_box(crop: np.ndarray, origin: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Approximate a tight text box inside a cell when OCR detects no box."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return None
    threshold = min(185, int(np.median(gray)) - 25)
    dark = np.uint8(gray < threshold)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    components = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if area < 5 or w > crop.shape[1] * 0.9 or h > crop.shape[0] * 0.9:
            continue
        components.append((x, y, x + w, y + h, area))
    if sum(component[4] for component in components) < max(18, crop.shape[0] * crop.shape[1] * 0.007):
        return None
    return (
        origin[0] + min(component[0] for component in components),
        origin[1] + min(component[1] for component in components),
        origin[0] + max(component[2] for component in components),
        origin[1] + max(component[3] for component in components),
    )


def fill_missing_cells(
    image: np.ndarray, tokens: list[Token], rows: list[GridLine],
    columns: list[GridLine], recognizer, minimum_score: float = 0.45,
) -> list[Token]:
    """Recognize cell crops when the full-image detector skipped their ink."""
    if not rows or not columns:
        return tokens
    height, width = image.shape[:2]
    crops: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []
    for row in range(len(rows) - 1):
        for column in range(len(columns) - 1):
            mid_x = (columns[column].position + columns[column + 1].position) / 2
            top = rows[row].at(mid_x, width / 2)
            bottom = rows[row + 1].at(mid_x, width / 2)
            mid_y = (top + bottom) / 2
            left = columns[column].at(mid_y, height / 2)
            right = columns[column + 1].at(mid_y, height / 2)
            if right - left < 18 or bottom - top < 12:
                continue
            if any(left <= token.cx < right and top <= token.cy < bottom for token in tokens):
                continue
            margin_x = max(3, min(12, int((right - left) * 0.04)))
            margin_y = max(3, min(8, int((bottom - top) * 0.09)))
            x0 = max(0, int(left) + margin_x)
            y0 = max(0, int(top) + margin_y)
            x1 = min(width, int(right) - margin_x)
            y1 = min(height, int(bottom) - margin_y)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = image[y0:y1, x0:x1]
            if _ink_box(crop, (x0, y0)) is None:
                continue
            crops.append(crop)
            boxes.append((x0, y0, x1, y1))

    if not crops:
        return tokens
    additions = []
    for result, (x0, y0, x1, y1), crop in zip(
        recognizer.predict(input=crops, batch_size=16), boxes, crops
    ):
        text = str(result["rec_text"]).strip()
        score = float(result["rec_score"])
        if text and score >= minimum_score:
            box = _ink_box(crop, (x0, y0)) or (x0, y0, x1, y1)
            additions.append(Token(text, score, box))
    return tokens + additions


def _ocr_tokens(ocr, image: np.ndarray, minimum_score: float) -> list[Token]:
    results = ocr.predict(input=image)
    if not results:
        return []
    result = results[0]
    height, width = image.shape[:2]
    tokens = []
    for text, score, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"]):
        text = str(text).strip()
        if not text or float(score) < minimum_score:
            continue
        x0, y0, x1, y1 = (int(value) for value in box)
        x0, x1 = max(0, x0), min(width, x1)
        y0, y1 = max(0, y0), min(height, y1)
        if x1 > x0 and y1 > y0:
            tokens.append(Token(text, float(score), (x0, y0, x1, y1)))
    return tokens


def _images(source: Path) -> Iterator[tuple[str, np.ndarray]]:
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                data = np.frombuffer(archive.read(name), dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Cannot decode {name} in {source}")
                yield Path(name).stem, image
    elif source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.suffix.lower() in IMAGE_SUFFIXES and not path.stem.endswith("-overlay"):
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Cannot decode {path}")
                yield path.stem, image
    elif source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Cannot decode {source}")
        yield source.stem, image
    else:
        raise ValueError(f"Expected an image, image directory, or ZIP: {source}")


def _write_overlay(image: np.ndarray, cells: list[list[dict]], path: Path) -> None:
    preview = image.copy()
    for row in cells:
        for cell in row:
            if not cell["text"]:
                continue
            box = cell["bounding_box"]
            cv2.rectangle(preview, (box["x_min"], box["y_min"]), (box["x_max"], box["y_max"]), (0, 180, 0), 2)
    if not cv2.imwrite(str(path), preview):
        raise OSError(f"Could not write overlay: {path}")


def validate_cells(cells: list[list[dict]], width: int, height: int) -> None:
    """Catch malformed output and coordinates outside the source image."""
    for row_number, row in enumerate(cells):
        if not isinstance(row, list):
            raise ValueError(f"Row {row_number} is not a list")
        for column_number, cell in enumerate(row):
            box = cell["bounding_box"]
            x0, y0, x1, y1 = (box[key] for key in ("x_min", "y_min", "x_max", "y_max"))
            if box["width"] != x1 - x0 or box["height"] != y1 - y0:
                raise ValueError(f"Invalid box dimensions at ({row_number}, {column_number})")
            if cell["text"]:
                if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                    raise ValueError(f"Box outside image at ({row_number}, {column_number})")
            elif any(box.values()):
                raise ValueError(f"Empty cell has a nonzero box at ({row_number}, {column_number})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Image, directory of images, or local ZIP archive")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="Paddle device, for example cpu or gpu:0")
    parser.add_argument("--preset", choices=MODEL_PRESETS, default="accurate",
                        help="accurate uses medium models; fast uses smaller mobile models")
    parser.add_argument("--det-model", help="Override the preset's text detection model")
    parser.add_argument("--model", help="Override the preset's text recognition model")
    parser.add_argument("--rec-batch-size", type=int, default=16, help="Number of detected text lines recognized per batch")
    parser.add_argument("--det-model-dir", type=Path, help="Pre-downloaded text detection model directory")
    parser.add_argument("--rec-model-dir", type=Path, help="Pre-downloaded text recognition model directory")
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--overlay", action="store_true", help="Save box previews next to JSON files")
    fill_group = parser.add_mutually_exclusive_group()
    fill_group.add_argument("--fill-missing", action="store_true",
                            help="Run a second pass on missed table cells (default for accurate)")
    fill_group.add_argument("--no-fill-missing", action="store_true",
                            help="Skip the second pass (default for fast)")
    parser.add_argument("--resume", action="store_true", help="Reuse valid output JSON already present")
    args = parser.parse_args(argv)
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    if not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1")
    if args.rec_batch_size < 1:
        parser.error("--rec-batch-size must be positive")
    for label, path in (("--det-model-dir", args.det_model_dir), ("--rec-model-dir", args.rec_model_dir)):
        if path is not None and not path.is_dir():
            parser.error(f"{label} must be an existing directory: {path}")
    preset_detector, preset_recognizer = MODEL_PRESETS[args.preset]
    detector_name = args.det_model or preset_detector
    recognizer_name = args.model or preset_recognizer
    use_fill_missing = args.fill_missing or (args.preset == "accurate" and not args.no_fill_missing)

    try:
        from paddleocr import PaddleOCR
    except ImportError as error:
        raise SystemExit("PaddleOCR is missing. See README.md for local setup.") from error

    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_detection_model_name=detector_name,
        text_recognition_model_name=recognizer_name,
        text_recognition_batch_size=args.rec_batch_size,
        text_detection_model_dir=str(args.det_model_dir) if args.det_model_dir else None,
        text_recognition_model_dir=str(args.rec_model_dir) if args.rec_model_dir else None,
        device=args.device,
    )
    recognizer = None
    if use_fill_missing:
        from paddleocr import TextRecognition
        recognizer = TextRecognition(
            model_name=recognizer_name,
            model_dir=str(args.rec_model_dir) if args.rec_model_dir else None,
            device=args.device,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    seen_names: set[str] = set()
    for name, image in _images(args.input):
        if name in seen_names:
            raise ValueError(f"Duplicate image name would overwrite an output: {name}")
        seen_names.add(name)
        destination = args.output_dir / f"{name}-grid.json"
        overlay_path = args.output_dir / f"{name}-overlay.png"
        if args.resume and destination.exists():
            try:
                saved_cells = json.loads(destination.read_text(encoding="utf-8"))
                validate_cells(saved_cells, image.shape[1], image.shape[0])
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                pass
            else:
                if args.overlay and not overlay_path.exists():
                    _write_overlay(image, saved_cells, overlay_path)
                total += 1
                print(f"{name}: reused {destination}", flush=True)
                continue
        tokens = _ocr_tokens(ocr, image, args.min_score)
        rows, columns = detect_grid(image, tokens)
        if recognizer is not None:
            tokens = fill_missing_cells(image, tokens, rows, columns, recognizer)
        cells = arrange_tokens(tokens, image.shape, rows, columns)
        validate_cells(cells, image.shape[1], image.shape[0])
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(cells, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        if args.overlay:
            _write_overlay(image, cells, overlay_path)
        total += 1
        print(f"{name}: {len(cells)} rows, {sum(len(row) for row in cells)} cells, {len(tokens)} OCR detections -> {destination}", flush=True)
    if not total:
        raise SystemExit("No images were found in the input")
    return 0


if __name__ == "__main__":
    sys.exit(main())
