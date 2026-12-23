# OCR preset benchmark

This report compares the tool's `accurate` and `fast` presets on five labeled
images and on the full 98-image `dataset-2` set. The labeled images support
accuracy scoring. `dataset-2` has no verified text labels, so its results can
measure speed, output validity, and agreement between presets, but not OCR
accuracy.

Jump to the [full `dataset-2` results](#dataset-2-full-98-image-run) for the
98-image timing and output comparison.

## Dataset-1: labeled accuracy test

### Test set and setup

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

### Results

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

### How scores were calculated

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

### Reproduce locally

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

## Dataset-2: full 98-image run

Both presets were run on all 98 local images on December 23, 2026. The
images cover 111.2 megapixels in total, with widths from 899 to 2,160 pixels.
The same Windows machine, Python environment, and CPU device described above
were used. Public model weights were already cached, and the model-host
connectivity check was disabled. Each preset ran once, in its own Python
process, into a new empty output folder. Fast ran first, followed by accurate.
Neither run used `--resume` or generated overlays.

| Measure | Accurate | Fast |
| --- | ---: | ---: |
| Complete batch time | 58 min 8.5 s | **5 min 33.1 s** |
| Batch time divided by 98 images | 35.6 s/image | **3.4 s/image** |
| JSON files produced | 98 / 98 | 98 / 98 |
| Missing files or invalid rectangles | 0 | 0 |
| Cells containing recognized text | 7,876 | 7,460 |
| Images flagged by the layout audit | 18 | 9 |
| Verified text accuracy | **Unavailable: no reference labels** | **Unavailable: no reference labels** |

Fast completed the batch **10.5 times faster**. Accurate produced 416 more
nonempty text cells. More cells do not necessarily mean more correct text: an
extra cell can also be a duplicate or a false detection. The audit flags are
heuristics for visual review, not an accuracy score. Accurate had 15 overlap
flags and three few-column flags; fast had two overlap flags, four many-empty
flags, and three few-column flags.

To measure agreement without claiming either preset is correct,
`compare_outputs.py` paired their nonempty boxes one-to-one by descending
intersection over union (IoU), requiring IoU of at least 0.30. It ignored case
and repeated whitespace when comparing text, but kept digits and punctuation.
Box-pair F1 is twice the number of pairs divided by the total number of
nonempty boxes from both presets.

| Agreement measure | Result |
| --- | ---: |
| Spatially paired text boxes | 7,366 |
| Box-pair F1 between the two outputs | 96.1% |
| Paired boxes with identical text | 5,575 / 7,366 (75.7%) |
| Paired boxes with different text | 1,791 / 7,366 (24.3%) |
| Mean IoU of paired boxes | 86.8% |

**Agreement is not accuracy.** The presets can agree on a wrong transcription,
and a disagreement does not reveal which one is right. The lowest exact-text
agreement was on `Data-051` (2/8 paired boxes), `Data-052` (3/12),
`Data-093` (8/20), and `Data-071` (59/111). The audit also flagged the last
three for too few columns in both presets, making them useful images to review
first. `Data-060` and `Data-096` were flagged in both presets for different
layout reasons.

The timings include startup, model loading, OCR, and JSON writing. They exclude
the later audits and comparison. Each preset was timed once, so the numbers
describe this machine and run order rather than a guaranteed runtime elsewhere.
The labeled `dataset-1` scores above are the available evidence about actual
recognition accuracy; they should not be assumed to hold for `dataset-2`.

### Reproduce the full-set comparison

```powershell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
.\.venv\Scripts\python.exe -B .\ocr_table.py .\dataset-2 --output-dir .\output\benchmark-dataset2\fast --preset fast
.\.venv\Scripts\python.exe -B .\ocr_table.py .\dataset-2 --output-dir .\output\benchmark-dataset2\accurate --preset accurate
.\.venv\Scripts\python.exe -B .\audit_outputs.py .\dataset-2 .\output\benchmark-dataset2\fast
.\.venv\Scripts\python.exe -B .\audit_outputs.py .\dataset-2 .\output\benchmark-dataset2\accurate
.\.venv\Scripts\python.exe -B .\compare_outputs.py --first .\output\benchmark-dataset2\accurate --second .\output\benchmark-dataset2\fast --output .\output\benchmark-dataset2\agreement.json
```

Use new output folders to time a fresh run. `--resume`, first-time model
downloads, and other work on the machine can change the timing. The generated
outputs, run logs, audit reports, and detailed agreement JSON remain local and
are excluded from Git.
