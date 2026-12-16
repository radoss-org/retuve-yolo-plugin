# Retuve YOLO AI Plugin

![tests](https://github.com/radoss-org/retuve-yolo-plugin/actions/workflows/test.yml/badge.svg)

YOLO11 inference plugin for the [Retuve](https://github.com/radoss-org/retuve) hip-dysplasia framework, plus the v2.0.0 checkpoints and reproduction scripts (`paper/`) for the *Computerized Medical Imaging and Graphics* (CMIG) pediatric pelvic radiograph study.

## v2.0.0 X-Ray Results (CMIG Study)

Models were trained on the fixed 40/20/40 MTDDH split from [open-hip-dysplasia](https://github.com/radoss-org/open-hip-dysplasia) (731 train oversampled to 1,109, 365 validation, 731 test; 52 non-evaluable test images excluded, leaving **679 internal test images / 1,358 hips**). Locked pipelines were then evaluated unchanged on **2,417 external AV-DDH radiographs** from a second centre. See [paper/reproduce.md](paper/reproduce.md) for exact commands.

### Internal MTDDH Test Set (679 images, 1,358 hips)

**Acetabular index (unfiltered primary and 9.0° consensus-filtered)**

| Model | Hips | MAE | Bias (SD) | Pearson *r* | ICC(A,1) [95% CI] |
|---|---:|---:|---:|---:|---|
| Landmark (YOLO11n-pose) | 1,358 (1,358 non-zero) | 2.51° | +0.28° (±3.28°) | 0.854 | 0.851 [0.836–0.865] |
| Triangle segmentation (YOLO11n-seg) | 1,358 (1,346 non-zero) | 2.86° | +0.37° (±4.52°) | 0.848 | 0.842 [0.821–0.861] |
| Consensus-filtered seg (≤9.0° diff) | 1,321 (37 flagged, 2.7%) | 2.53° | +0.65° (±3.22°) | — | 0.847 [0.825–0.866] |
| Consensus-filtered pose (≤9.0° diff) | 1,321 (37 flagged, 2.7%) | 2.46° | +0.26° (±3.18°) | — | 0.848 [0.832–0.863] |

**IHDI grading (4-grade macro F1 and Cohen's κ; failures encoded as Grade 4)**

| Model | Accuracy [95% CI] | Macro F1 [95% CI] | Cohen's κ [95% CI] |
|---|---|---|---|
| Landmark (YOLO11n-pose) | 0.930 [0.916–0.943] | 0.846 [0.797–0.885] | 0.694 [0.635–0.749] |
| Triangle segmentation (YOLO11n-seg) | 0.908 [0.892–0.923] | 0.786 [0.731–0.832] | 0.604 [0.540–0.664] |
| Direct classification (YOLO11n) | 0.912 [0.897–0.927] | 0.781 [0.725–0.828] | 0.626 [0.566–0.687] |
| **Random Forest meta-classifier** | **0.925 [0.911–0.939]** | **0.848 [0.803–0.885]** | **0.683 [0.626–0.737]** |

Binary Random Forest tasks on the 1,358 internal test hips:
- **Grade 1 vs. Grades 2–4**: Sensitivity 0.786 [0.718–0.842], Specificity 0.950 [0.938–0.962], F1 0.735 [0.682–0.781], κ 0.695 [0.635–0.747]. Zero Grade 1 hips called Grade 3–4.
- **Grades 1–2 vs. Grades 3–4**: Sensitivity 0.939 [0.867–1.000], Specificity 0.998 [0.996–1.000], F1 0.948 [0.898–0.989], κ 0.947 [0.894–0.988].

### External AV-DDH Cohort (2,417 radiographs; locked models)

| Analysis | Evaluable sample | MAE | Bias (SD) | ICC(A,1) | DDH (>30°) F1 |
|---|---|---:|---:|---:|---:|
| All valid outputs (ungated) | 2,388 images / 4,776 hips (98.8%) | 3.07° | +1.13° (±5.21°) | — | 0.538 |
| Quality-controlled AI (both models, <9.0° diff) | 1,993 images / 3,986 hips (82.5%) | 2.70° | +0.81° (±3.55°) | 0.784 | — |
| Quality-controlled DDH (both models same side of 30°) | 3,623 / 4,776 valid hips (75.9%) | — | — | — | 0.671 |

27 of 2,417 images (1.1%) had no usable bilateral output; 23 had gonadal shields and 13 had ≥70% black borders (including all 4 unshielded failures).

### Scan Quality-Control Gate (9.0° Cross-Pathway Agreement)

The 9.0° gate works as a gross-error review flag rather than an aggregate-ICC booster:
- **Internal MTDDH:** Flags 37/1,358 hips (2.7%); the 25 non-zero discordant hips have 2.1–2.7× higher error than the 1,321 retained hips (pose MAE 5.07° vs 2.46°; seg MAE 6.81° vs 2.53°), and the remaining 12 capture all zero-valued segmentation failures.
- **External AV-DDH:** Retains 1,993/2,417 images (82.5%) while cutting external ≥10° gross errors in half (123/4,776 [2.6%] ungated → 62/3,986 [1.6%] retained). Excluded subsets carry concentrated risk: ≥9.0° disagreement (247 images, combined MAE 4.42°, 5.5% ≥10° error), pose-only (93 images, MAE 3.57°, 2.7% ≥10° error), and seg-only (55 images, MAE 9.39°, 26.4% ≥10° error).

## Weights and Checksums

Default X-ray inference in v2.0.0 loads `retuve_yolo_plugin/weights/v2.0/`. The v1.0 checkpoints stay under `weights/v1.0/` so the earlier *Software Impacts* results remain reproducible. Release v2.0.0 also fixes `weights/v1.0/hip-yolo-us.pt`, which in v1.1.0 was mistakenly a copy of `hip-yolo-xray-pose.pt`.

| File | Task | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `weights/v2.0/hip-yolo-xray-pose.pt` | X-ray 8-landmark pose (YOLO11n-pose) | 5,675,976 | `e149ddb80a9e283871ecde348a784b61b9c53dbaf6f9131e1b01c56bf283024a` |
| `weights/v2.0/hip-yolo-xray-seg.pt` | X-ray triangle segmentation (YOLO11n-seg) | 6,042,596 | `29667528d2b757cc8eb3392ffa8d3629e8ce3bbeab713825891aac74d2b6bd7b` |
| `weights/v2.0/hip-yolo-xray-cls.pt` | X-ray direct IHDI detector (YOLO11n) | 5,503,962 | `d1f3eb913905e9d37c884ef6eaded4e657bd70930828e20c39ee1f20638e0897` |
| `weights/v2.0/rf_ihdi_models.joblib` | Left/right Random Forest meta-classifiers | 58,711 | `4a0a01ed1e34914f8f2ff68b207e0c19b9cd38f5807d3879e5a89e0d61a14ffe` |
| `weights/v1.0/hip-yolo-us.onnx` | Ultrasound segmentation (ONNX) | 11,603,551 | `5ff0597a983ebff041810e9709c17fb4a23b9a846cf7f0fd2259d365d3cae79c` |
| `weights/v1.0/hip-yolo-us.pt` | Ultrasound segmentation (PyTorch, fixed) | 5,978,653 | `f57d7c40766446969138fa22b677200d165601007729535f48e416cc53338b7b` |
| `weights/v1.0/hip-yolo-xray-pose.pt` | X-ray pose (*Software Impacts* v1.0) | 5,675,521 | `641a1c20920cc24ddb5ac8acf3d81c005229b4fff01fb5ff72f8a3fa0c5ddae6` |
| `weights/v1.0/hip-yolo-xray-seg.pt` | X-ray seg (*Software Impacts* v1.0) | 6,060,381 | `0f8ae009507156c41b0f38620931b84b7d8de14a08819bc6b4ce6f9b13d6d331` |

### Training Parameters Summary (v2.0.0)

| Parameter | Ultrasound (v1.0) | X-ray Pose (v2.0) | X-ray Seg (v2.0) | X-ray Cls (v2.0) |
|---|---|---|---|---|
| **Architecture** | YOLO11n-seg | YOLO11n-pose | YOLO11n-seg | YOLO11n |
| **Epochs / Patience** | 100 / 100 | 100 / 15 | 100 / 15 | 100 / 15 |
| **Batch Size / Image Size** | 4 / 500 px | 16 / 800 px | 16 / 800 px | 16 / 800 px |
| **Seed / Learning Rate** | 0 / 0.01 | 0 / 0.01 | 0 / 0.01 | 0 / 0.01 |
| **Augmentations** | Minimal (HSV 0.1, rot 5°) | Radiograph Albumentations + `fliplr=0.5`, `degrees=5`, `mosaic=0`, `erasing=0.1` | Same | Same |

Exact YAML configs live under `retuve_yolo_plugin/training_params/` and `paper/configs/`.

## Installation

```bash
uv pip install retuve-yolo-plugin
# or from source:
pip install git+https://github.com/radoss-org/retuve-yolo-plugin.git
```

Development setup and tests:

```bash
git clone https://github.com/radoss-org/retuve-yolo-plugin.git
cd retuve-yolo-plugin
uv sync --dev
uv run pytest -vv -n 4 ./tests
```

## Example Usage

See [retuve/examples](https://github.com/radoss-org/retuve/tree/main/examples) for full examples.

```python
import pydicom
from retuve.defaults.hip_configs import default_US
from retuve.funcs import analyse_hip_3DUS
from retuve.testdata import Cases, download_case
from retuve_yolo_plugin.ultrasound import yolo_predict_dcm_us

dcm_file = download_case(Cases.ULTRASOUND_DICOM)[0]
default_US.device = "cpu"
hip_datas, *_ = analyse_hip_3DUS(
    pydicom.dcmread(dcm_file),
    keyphrase=default_US,
    modes_func=yolo_predict_dcm_us,
    modes_func_kwargs_dict={},
)
print(hip_datas)
```

## Previous Version (v1.0 — *Software Impacts* 2025)

The v1.0 weights (tag `v1.0.0` / `v1.1.0`, kept under `weights/v1.0/`) produced the preliminary single-split results reported in McArthur et al. (*Software Impacts*, 2025):
- **Ultrasound (172 images, 80/20 split):** Alpha angle consistency ICC 0.86, coverage ICC 0.92. See [docs/ultrasound_val.md](docs/ultrasound_val.md).
- **X-ray (MTDDH 937 train / 941 test, no validation split):** Acetabular-index ICC 0.860 (left) and 0.845 (right); Wiberg-index ICC 0.891 (left) and 0.902 (right); Grade 1 vs. 2–4 F1 0.940; 4-grade macro F1 0.593. See [docs/xray_val.md](docs/xray_val.md).

## Licensing and Attribution

The code uses Ultralytics YOLO under the **AGPL-3.0** license ([LICENSE](LICENSE)). Training-data terms differ by modality:
- **X-ray weights (`v2.0` and `v1.0` X-ray):** Trained on MTDDH ([open-hip-dysplasia](https://github.com/radoss-org/open-hip-dysplasia), **CC BY 4.0**) with Ultralytics (**AGPL-3.0**).
- **Ultrasound weights (`v1.0` US):** Trained on Radiopaedia cases (**CC BY-NC-SA 3.0**, [LICENSE2](LICENSE2)) and Hong Kong Polytechnic University ultrasound data with Ultralytics (**AGPL-3.0**). Commercial use of the ultrasound weights requires separate licences from [Radiopaedia](https://radiopaedia.org/licence?lang=gb#obtaining_a_license) and [Ultralytics](https://github.com/ultralytics/ultralytics?tab=readme-ov-file#-license); see the Radiopaedia author attribution list [here](https://github.com/radoss-org/open-hip-dysplasia/tree/main/radiopedia_ultrasound_2d#attribution).

Contact `info@radoss.org` for commercial licensing enquiries once the upstream licences are obtained.
