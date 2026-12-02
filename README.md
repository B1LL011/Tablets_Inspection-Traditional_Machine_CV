# Tablet surface inspection
*This is for CNSCC.322: Computer Vision coursework of Lancaster University.*
Python + OpenCV + NumPy, using traditional image processing only. Detects **Broken / Chipped**, **Crack**, and **Stain / Discoloration** on located tablets/capsules. No neural network, pretrained model, model download, or online inference is used.

## Demo
### Original vs. Final Result
| Original Image | Final Result |
|:---:|:---:|
| ![Original](raw_images/pic_01.png) | ![Result](results/result_01/final.png) |
<table>
  <tr>
    <td align="center">
      <img src="results/result_01/intermdediate/background_residual.png" width="300"><br>
      <b>Background Residual</b>
    </td>
    <td align="center">
      <img src="results/result_01/intermdediate/segmentation.png" width="300"><br>
      <b>Segmentation</b>
    </td>
    <td align="center">
      <img src="results/result_01/intermdediate/stain_response.png" width="300"><br>
      <b>Stain Response</b>
    </td>
  </tr>
</table>

## Run it

From the project folder in a Python environment with dependencies installed:

```powershell
python inspect_tablets.py examples/coursework/pic_02.jpg --output results/revision2 --debug --show
```

To create an isolated environment:

```powershell
python -m pip install -r requirements.txt
python inspect_tablets.py examples/coursework/pic_02.jpg --debug --show
```

Use Python 3.10+. If `python` opens the Microsoft Store, use an installed interpreter such as `python3.14` for the first command, or use your activated Conda environment. `run_demo.ps1` also creates a project-local environment when needed and runs the original sample. No global Python environment was modified during this revision.

**Keep `tablet_segmentation.py` beside `inspect_tablets.py`.** The program now has a separate segmentation module; copying only the main script is insufficient.

```powershell
# Your own image or a folder of images (folder processing is not recursive).
python inspect_tablets.py "D:/path/to/new_image.jpg" --debug --show
python inspect_tablets.py "D:/path/to/image_folder" --output results/batch --debug

# No positional input opens a file-selection dialog.
python inspect_tablets.py --show

# Override automatic background handling if necessary.
python inspect_tablets.py new_image.jpg --segmentation foreground --debug
python inspect_tablets.py new_image.jpg --segmentation legacy --debug
```

`--show` opens an OpenCV window: any key advances; Q/Esc exits. The optional file dialog requires Tkinter. Without `--show`, reports and images are saved without opening windows. Invalid files produce a nonzero exit code; no objects located produces a warning, not a quality pass.

## Where the results are

The packaged examples are in `results/coursework/pic_02_jpg/` and `results/coursework/pic_03_jpg/`. In the course-folder copy updated in place, newly generated reports are under **`results/revision2/`**, preserving the old result folders. For example, open `results/revision2/coursework/pic_02_jpg/report.html` there.

Each inspected image produces:

| File | Purpose |
|---|---|
| `annotated.png` | Original-resolution contours, defect boxes, IDs and labels |
| `report.html` | Browser report with review reasons and expandable diagnostic images |
| `report.json` | Original-coordinate boxes/contours, measurements, segmentation mode, config and versions |
| `objects.csv` | One row per detected region |
| `debug/*.png` | Intermediate masks and responses when `--debug` is used |

`bbox_xywh` is `[x, y, width, height]` in original-image pixels. Debug arrays use processing-image pixels; `processing_scale` maps between them. IDs are local to each image.

`no_defect_detected` means that no defect rule fired. `review` means that an outline, seam, split, or occlusion prevents a complete decision. Review reasons can also accompany a defective object. `inspection_complete: false` identifies incomplete inspection. In a crowded scene, the displayed count is a number of **provisional regions**, not a verified physical object count. Hidden surfaces cannot be inspected from one view.


## Configuration

`config.json` records all defaults. Override a subset in another JSON file:

```json
{
  "segmentation_mode": "auto",
  "background_texture_threshold": 2.0,
  "crack_min_contrast": 17.0,
  "stain_chroma_threshold": 12.0
}
```

```powershell
python inspect_tablets.py new_image.jpg --config my_config.json --debug
python inspect_tablets.py --write-config defaults.json
```

Lower `background_texture_threshold` switches to the foreground method more readily. Lower area limits admit smaller objects and more clutter. Lower crack/stain thresholds increase sensitivity and false alarms. Chip thresholds also depend on segmentation quality. Tune on a development set, then freeze parameters before a genuinely held-out evaluation. OpenCV 8-bit Lab distances here are not CIEDE2000 measurements, and feature values are not confidence probabilities.

## Reproduce validation

```powershell
python -m unittest discover -s tests -v
python evaluate.py examples/sample_labels.json --output results/sample_evaluation.json
python evaluate.py examples/coursework/labels.json --output results/coursework_evaluation.json
python make_test_scenes.py
python evaluate.py examples/synthetic/labels.json --output results/synthetic_evaluation.json
python stress_check.py
```

Fourteen tests pass on both OpenCV 4.13.0 and 5.0.0 with NumPy 2.5.4 / Python 3.14.3. The tests include actual granite-photo localization, complete capsule boxes, normal score lines, visible fractures, a separate generated textured scene, overlap warnings, the original sample, scale mapping, Unicode I/O, and invalid input.

The five procedural scenes use light, dark blue, warm, dim and textured backgrounds. Their drawing masks generate the labels independently of the detector. They remain simpler than real photographs. Stress variants are transformations of the original sample, not independent photographs.

## Label your own test set

Label every visible object, including normal ones. Image paths are relative to the label JSON:

```json
{
  "images": [
    {"file": "photo.jpg", "objects": [
      {"bbox_xywh": [30, 40, 100, 110], "defects": ["Crack"]},
      {"bbox_xywh": [200, 50, 90, 95], "defects": []},
      {"bbox_xywh": [350, 70, 120, 90], "defects": [], "ignore_defects": true}
    ]}
  ]
}
```

Allowed defect strings are exactly `Broken / Chipped`, `Crack`, and `Stain / Discoloration`. `ignore_defects: true` includes the object in localization but excludes its uncertain defect labels from classification metrics. The number excluded is reported. The bundled coursework labels contain three such ambiguous appearances and are provisional visual annotations, not instructor ground truth.

`evaluate.py` uses greedy one-to-one box matching at IoU >= 0.5, reports unmatched boxes/missed objects, and calculates multi-label defect precision/recall/F1. Review flags alone are not counted as a defect. The JSON lists individual errors; always inspect them alongside aggregate scores.

## Limits and reference

This revision was informed by the user's linked [Industrial Object Defect Detection project](https://github.com/Aryankr0711/Industrial-Object-Defect-Detection-using-Image-processing). [REFERENCE.md](REFERENCE.md) explains which ideas were adapted and why its single-component circle assumptions do not directly cover this coursework. The implementation remains original Python/OpenCV code; no source repository code is executed or downloaded at runtime.
