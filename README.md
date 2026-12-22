# Handwriting image to JSON tool

`ocr_table.py` reads an image, a directory of images, or a ZIP containing
images. It writes one `-grid.json` file per image. Each JSON file is an array
of rows containing cells with `text` and `bounding_box` fields. Coordinates
are pixel positions in the original image. Empty ruled cells have empty text
and a zero rectangle.

The program processes images locally. PaddleOCR may download public model
weights during first setup, but it does not send input images to an OCR API.
Once the packages and model are installed, inference can run offline. The
separate desktop viewer can search recognized text and save an image labeled
with each result.

## Project layout

```text
DataEntry-Parsing-Automation/
  ocr_table.py       Command-line OCR tool
  ocr_gui.py         Desktop viewer, search, and labeled image export
  audit_outputs.py   Optional batch JSON and rectangle check
  requirements.txt   Python dependencies
  README.md          Setup and usage
  dataset-1/         Supplied labeled examples
  dataset-2/         Supplied images to process
  dataset-1.zip      Original sample archive
  dataset-2.zip      Original image archive
  output/            Completed dataset-2 JSON and overlays
  gui-output/        Results saved from the desktop viewer
  .venv/             Installed local Python environment
  .git/              Local commits and the pre-GUI restore tag
```

The ZIPs are retained as the original copies of the supplied data. The
extracted folders are available for direct processing. `gui-output/` appears
when the desktop viewer saves results. Git tracks source and documentation;
datasets, model environments, and generated results stay local and are ignored.

## Open the viewer with an existing result

From PowerShell on this workstation:

```powershell
cd "D:\Parsing Images\DataEntry-Parsing-Automation"
.\.venv\Scripts\python.exe -B .\ocr_gui.py --image .\dataset-2\Data-001.jpeg --json .\output\Data-001-grid.json
```

This opens a completed image and its JSON so you can inspect labels and try
the text search immediately. Click **Run OCR** to process a selected image
again, or **Open image** to choose a different one.

## Setup on Windows

The `.venv` in this workspace is already installed. For a fresh setup, use
Python 3.9 or newer, then from this directory:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The CPU setup works on this workstation. PaddleOCR's [installation guide](https://www.paddleocr.ai/main/en/version3.x/installation.html)
describes GPU installation if desired. If the Microsoft Store `python` alias
fails, use `py -3.9` or the virtual environment's `python.exe` as shown.

## Run on one photo

```powershell
cd "D:\Parsing Images\DataEntry-Parsing-Automation"
.\.venv\Scripts\python.exe .\ocr_table.py "D:\Photos\scan.jpg" --output-dir .\output\single --preset accurate --overlay
```

Replace `D:\Photos\scan.jpg` with the actual image path. The result is
`output\single\scan-grid.json`; `--overlay` also writes
`output\single\scan-overlay.png`. JPEG, PNG, BMP, TIFF, and WebP are supported.

For a quicker result, select the smaller mobile models:

```powershell
.\.venv\Scripts\python.exe .\ocr_table.py "D:\Photos\scan.jpg" --output-dir .\output\fast --preset fast --overlay
```

`accurate` is the default preset and uses the medium models. `fast` uses
smaller detection and English recognition models and skips the second pass on
missed cells. It can miss or misread more handwriting. The two presets write
to separate directories above so their results do not overwrite each other.
Use `--fill-missing` to enable the second pass in fast mode, or
`--no-fill-missing` to skip it in accurate mode.

| Preset | Detection model | Recognition model | Missed-cell pass |
| --- | --- | --- | --- |
| `accurate` | `PP-OCRv6_medium_det` | `PP-OCRv6_medium_rec` | On |
| `fast` | `PP-OCRv5_mobile_det` | `en_PP-OCRv5_mobile_rec` | Off |

## Run on a folder or ZIP

```powershell
.\.venv\Scripts\python.exe .\ocr_table.py "D:\Photos\scans" --output-dir .\output\batch --preset accurate --overlay --resume
.\.venv\Scripts\python.exe .\ocr_table.py "D:\Photos\scans.zip" --output-dir .\output\batch --preset accurate --overlay --resume
```

`--resume` reuses valid JSON files from an interrupted run. Use a new output
directory when changing the preset or model settings. `--device gpu:0` uses a
configured PaddlePaddle GPU runtime; CPU is the default. `--rec-batch-size`
controls recognition throughput (default `16`).
`--min-score` sets the minimum confidence for full-image OCR (default
`0.25`).
`--overlay` saves a copy of each image with output boxes for visual review.
Use `--det-model-dir` and `--rec-model-dir` to point to model
weights already downloaded to local folders.

## Desktop viewer

```powershell
.\.venv\Scripts\python.exe -B .\ocr_gui.py
```

Open an image, choose `accurate` or `fast`, and click **Run OCR**. The viewer
draws each recognized text string beside its rectangle. Type in the search
box to find text and highlight its rectangle; selecting a result scrolls to
it. The viewer saves the JSON and a `-labeled.png` image under
`gui-output\accurate` or `gui-output\fast` by default. **Open JSON** can load
an existing result for the selected image, and **Save labeled image** exports
another copy. The GUI uses the same `ocr_table.py` processing code.
Use `--image path\to\photo.jpg --json path\to\photo-grid.json` to open an
existing result at startup. `--preset fast` selects fast mode on startup;
`--output-dir path\to\folder` changes the default save location. The viewer
requires one source image at a time; use the command-line tool for batches.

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

## Restore point

The local Git tag `pre-gui-fast-mode` marks the working CLI before the GUI
and fast preset were added. To work from that saved version while preserving
the current version on `main`:

```powershell
git switch -c restored-cli pre-gui-fast-mode
git switch main
```

The repository is local; no dataset images or generated outputs were uploaded.
