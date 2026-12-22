# Handwriting image to JSON tool

`ocr_table.py` reads an image, a directory of images, or a ZIP containing
images. It writes one `-grid.json` file per image. Each JSON file is an array
of rows containing cells with `text` and `bounding_box` fields. Coordinates
are pixel positions in the original image. Empty ruled cells have empty text
and a zero rectangle.

The program processes images locally. PaddleOCR may download public model
weights during first setup, but it does not send input images to an OCR API.
Once the packages and model are installed, inference can run offline.

## Setup on Windows

Use Python 3.9 or newer, then from this directory:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The CPU setup works on this workstation. PaddleOCR's [installation guide](https://www.paddleocr.ai/main/en/version3.x/installation.html)
describes GPU installation if desired. If the Microsoft Store `python` alias
fails, use `py -3.9` or the virtual environment's `python.exe` as shown.

## Run

```powershell
.\.venv\Scripts\python.exe ocr_table.py path\to\one-image.jpg --output-dir output --overlay
.\.venv\Scripts\python.exe ocr_table.py path\to\image-folder --output-dir output --overlay --resume
.\.venv\Scripts\python.exe ocr_table.py path\to\images.zip --output-dir output --overlay --resume
```

`--device gpu:0` uses a configured PaddlePaddle GPU runtime. The default is
CPU. `--rec-batch-size` controls recognition throughput (default `16`).
`--min-score` sets the minimum confidence for full-image OCR (default
`0.25`). The program also tries a second recognition pass on ruled cells that
contain ink but were missed in the first pass. Use `--no-fill-missing` for a
faster first pass. `--resume` reuses valid JSON files from an interrupted run;
use a separate output directory when changing models or score settings.
`--overlay` saves a copy of each image with output boxes for visual review.
Use `--det-model-dir` and `--rec-model-dir` to point to model
weights already downloaded to local folders.

Example cell:

```json
{
  "text": "18.47",
  "bounding_box": {
    "x_min": 399,
    "y_min": 41,
    "x_max": 510,
    "y_max": 73,
    "width": 111,
    "height": 32
  }
}
```

When the ruled grid can be detected, output includes empty cells. When the
grid cannot be detected, output falls back to rows of detected text boxes;
these rows may have different lengths. Handwriting recognition and table-line
detection can make mistakes, especially on curved, cropped, or heavily angled
photos. Review the overlay images and correct low-confidence transcriptions
before using the JSON as verified data.

## Optional validation

`ocr_table.py` generates JSON. `audit_outputs.py` is an optional batch check:

```powershell
.\.venv\Scripts\python.exe audit_outputs.py path\to\image-folder output
```

The audit checks that every source image has JSON with valid source-image
rectangles. It writes
`output/quality-report.json` and flags layouts that need visual review.

## Current dataset-2 results

The local run produced JSON and overlays for all 98 images. The audit found
no missing files or out-of-bounds rectangles. It flags Data-052, Data-071,
and Data-093 because faint or cropped grid lines cause columns to merge, and
Data-060 and Data-096 because recovered cell boxes overlap larger OCR boxes.
Use the overlays for those five images when checking exact field boundaries.
The batch used `--no-fill-missing` first, then the default second pass for
Data-060 and Data-096.
