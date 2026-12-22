# OCR preset benchmark

This report compares the tool's `accurate` and `fast` presets on the same five
labeled images. It measures the complete JSON output: text and its rectangle.

## Test set and setup

- **Images:** 5 images from `dataset-1/images` with matching reference JSON in
  `dataset-1/json`. The references contain 376 nonempty text cells and 2,483
  characters. Empty table cells are excluded from the scores.
- **Machine:** Windows, Intel Core Ultra 7 155H (22 logical processors), 31.4 GB
  RAM, CPU inference, Python 3.9, PaddlePaddle 3.2.0, PaddleOCR 3.8.0.
- **Runs:** One complete batch per preset, each in a fresh Python process and
  an empty output folder. The model weights were already cached. The model
  host connectivity check was disabled. No `--resume` or overlay was used.
  `accurate` used its default extra pass for missed table cells; `fast` did not.
- **Timing:** Wall-clock time includes process startup, model loading, OCR, and
  JSON writing for all five images. Each preset was timed once; these are
  measurements on this machine, not a cross-machine speed guarantee.

## Results

| Measure | Accurate | Fast |
| --- | ---: | ---: |
| Total time for 5 images | 194.4 s | 15.2 s |
| Mean time per image (batch total / 5) | 38.9 s | 3.0 s |
| Text boxes produced | 378 | 361 |
| Boxes matched to labels | 332 / 376 | 307 / 376 |
| Box precision | 87.8% | 85.0% |
| Box recall | 88.3% | 81.6% |
| Box F1 | **88.1%** | 83.3% |
| Labels with an exact text match | **252 / 376 (67.0%)** | 203 / 376 (54.0%) |
| Character error rate, including missed labels | **21.5%** | 29.0% |
| Mean overlap of matched boxes | 63.7% | 63.5% |

On this batch, `fast` was **12.8 times faster** overall. `accurate` found 25
more labeled boxes and produced 49 more exact text matches. The choice depends
on whether turnaround time or recognition quality matters more for a run.

Exact text matches varied across images:

| Image | Labeled text cells | Accurate exact | Fast exact |
| --- | ---: | ---: | ---: |
| core-cut1 | 58 | 48 | 46 |
| core-cut2 | 47 | 31 | 38 |
| core-cut3 | 101 | 63 | 52 |
| core-cut4 | 62 | 45 | 15 |
| core-cut5 | 108 | 65 | 52 |

## How scores were calculated

`benchmark.py` pairs nonempty predicted cells with nonempty reference cells by
rectangle overlap. It sorts candidate pairs by intersection over union (IoU),
matches each box at most once, and requires IoU of at least 0.30. A box match
counts as an exact text match only when the text is equal after case folding
and whitespace normalization. Punctuation and digits must still match.

Box precision is matched boxes divided by predicted boxes. Box recall is
matched boxes divided by reference boxes. Exact text recall is exact text
matches divided by reference text cells. Character error rate is edit distance
divided by reference characters; a missed reference cell costs its full text
length. Unmatched predicted boxes affect box precision but not character error
rate. IoU is measured in source-image pixels.

These scores depend on the supplied annotations and the 0.30 IoU threshold.
They do not establish accuracy for every handwriting style or image layout.
The scores apply only to the five labeled images used in this test.

## Reproduce locally

After installing the dependencies in the README and downloading the selected
models once, run each preset into its own empty folder:

```powershell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
.\.venv\Scripts\python.exe -B .\ocr_table.py .\dataset-1\images --output-dir .\output\benchmark\accurate --preset accurate
.\.venv\Scripts\python.exe -B .\ocr_table.py .\dataset-1\images --output-dir .\output\benchmark\fast --preset fast
.\.venv\Scripts\python.exe -B .\benchmark.py --labels .\dataset-1\json --accurate .\output\benchmark\accurate --fast .\output\benchmark\fast --output .\output\benchmark\metrics.json
```

Replace the image and label paths with your own labeled set. `benchmark.py`
needs a `*-grid.json` reference file for each image and matching output file
names in both preset folders. Time the two OCR commands separately if you want
to compare speed on another machine.
