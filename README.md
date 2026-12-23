# Handwriting OCR to JSON

Extract text from an image and save the words with pixel bounding rectangles.
The command-line tool accepts one image, a folder, or a ZIP. A separate desktop
viewer shows the text on the image and lets you search it.

Processing runs locally. The first run may download public OCR model weights,
but images are not sent to an OCR service.

## What is in this repository

| File | Purpose |
| --- | --- |
| `ocr_table.py` | Generate JSON and optional rectangle overlays. |
| `ocr_gui.py` | View an image, run OCR, search text, and save a labeled PNG. |
| `audit_outputs.py` | Check a batch for missing JSON and invalid rectangles. |
| `benchmark.py` | Compare two result folders with labeled text and rectangles. |
| `compare_outputs.py` | Measure agreement between two result folders without labels. |
| `BENCHMARK.md` | Measured accuracy, runtime, and full-set comparison. |
| `requirements.txt` | Python package versions used by the project. |

Images, ZIP archives, model weights, virtual environments, and generated
results are **not included**. Keep your images anywhere on your computer and
pass their paths to the tool.

## Install on Windows

Use 64-bit Python 3.9, the configuration tested for this project. Clone the
repository, then install the CPU dependencies in PowerShell:

```powershell
git clone https://github.com/VishwashGolakiya/handwriting-ocr-json.git
cd handwriting-ocr-json
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The GUI uses Tkinter, which comes with the standard Windows Python installer.
These requirements target CPU use. On another operating system, check the
matching PaddlePaddle wheel in the [official installation guide](https://www.paddleocr.ai/main/en/version3.x/paddlepaddle_installation.html)
before installing the requirements.

The first OCR run downloads the selected public models into PaddleOCR's local
cache. Once the packages and models are present, processing can run offline.

## Process one image

Replace the example input path with your own JPG, JPEG, PNG, BMP, TIFF, or WebP file:

```powershell
.\.venv\Scripts\python.exe -B .\ocr_table.py "C:\path\to\image.jpg" --output-dir .\output --preset accurate --overlay
```

For `image.jpg`, this writes `output/image-grid.json` and
`output/image-overlay.png`. The overlay shows rectangles. To finish sooner
with smaller, less accurate models, use:

```powershell
.\.venv\Scripts\python.exe -B .\ocr_table.py "C:\path\to\image.jpg" --output-dir .\output\fast --preset fast --overlay
```

Keep different presets in different output folders. `--resume` reuses an
existing valid JSON file, even if it was made with a different preset.

## Process a folder or ZIP

```powershell
.\.venv\Scripts\python.exe -B .\ocr_table.py "C:\path\to\images" --output-dir .\output --preset accurate --overlay --resume
.\.venv\Scripts\python.exe -B .\ocr_table.py "C:\path\to\images.zip" --output-dir .\output --preset accurate --overlay --resume
```

The tool writes one JSON file per image. `--resume` is useful after an
interrupted batch. Run `.\.venv\Scripts\python.exe .\ocr_table.py --help`
for all options.

| Preset | Models | Extra pass on missed cells |
| --- | --- | --- |
| `accurate` (default) | PP-OCRv6 medium | On |
| `fast` | PP-OCRv5 mobile detector and English recognizer | Off |

`--fill-missing` enables the extra pass in fast mode. `--no-fill-missing`
disables it in accurate mode.

The [benchmark report](BENCHMARK.md) scores both presets on five labeled images
and compares their runtime and output on 98 unlabeled images. Agreement between
unlabeled outputs is reported separately from verified text accuracy.

## Run the GUI

After installation, open PowerShell in the project folder and run:

```powershell
.\.venv\Scripts\python.exe -B .\ocr_gui.py
```

This opens the desktop window. Click **Open image**, choose `accurate` or
`fast`, and click **Run OCR**. The viewer lists
recognized text beside the image. Search the list to highlight matching
rectangles, or select a result to scroll to its location.

By default the viewer saves JSON and a labeled PNG under
`gui-output/accurate/` or `gui-output/fast/`. **Open JSON** displays an
existing result for the selected image. **Save labeled image** exports
another PNG.

To open an image and its existing result immediately:

```powershell
.\.venv\Scripts\python.exe -B .\ocr_gui.py --image "C:\path\to\image.jpg" --json "C:\path\to\image-grid.json"
```

The viewer handles one image at a time. Use the command-line tool for folders and ZIPs.

## JSON format

The JSON is an array of rows, each containing cells. A cell has recognized
`text` and a rectangle in the original image's pixel coordinates:

```json
[
  [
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
  ]
]
```

When the tool detects a ruled table, it also includes empty cells with empty
text and a zero rectangle. Without a detectable grid, it groups detected text
into rows; those rows can have different lengths.

## Check results

```powershell
.\.venv\Scripts\python.exe -B .\audit_outputs.py "C:\path\to\images" .\output
```

The audit writes `output/quality-report.json`. It checks file coverage and
rectangle bounds, then flags layouts worth reviewing. OCR can misread
handwriting or merge neighboring cells, especially in cropped, faint, or
angled photos. Inspect overlays before treating the JSON as verified data.

## Privacy and restore point

The GitHub repository is private. `.gitignore` excludes images, archives,
`.env` files, virtual environments, and generated results. This tool needs
no API key or environment variables. Check `git status` before publishing
future changes. No dataset images are required in the repository.

The tag `pre-gui-fast-mode` marks the earlier command-line version. To work
from it on a separate branch, run
`git switch -c restored-cli pre-gui-fast-mode`. Run `git switch main` to
return to the current version.
