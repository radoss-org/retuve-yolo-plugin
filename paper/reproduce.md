# Reproducing the CMIG DDH Radiograph Paper

This guide reproduces the training, inference, Random Forest meta-classification, and internal/external evaluation reported in the *Computerized Medical Imaging and Graphics* paper using the **v2.0.0** weights and fixed dataset splits.

## Prerequisites

1. Install this plugin and its dependencies:

```bash
pip install -e .
pip install albumentations openpyxl scikit-learn scipy joblib tqdm
```

2. Clone [open-hip-dysplasia](https://github.com/radoss-org/open-hip-dysplasia) beside your working directory:

```bash
git clone https://github.com/radoss-org/open-hip-dysplasia.git
```

All commands below assume the working directory contains `open-hip-dysplasia/` and this repository's `paper/` folder. Run training and inference under a memory cap (example uses `9G` on a 15 GB host; adjust to your machine):

```bash
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B <script>.py
```

## 1. Published weights (v2.0.0)

Skip Step 2 if you want to evaluate the published paper checkpoints directly. All four files live under `retuve_yolo_plugin/weights/v2.0/`:

| File | Task | Training split |
|---|---|---|
| `hip-yolo-xray-pose.pt` | YOLO11n-pose (8 landmarks) | MTDDH 40/20/40 (`dataset_splits.json`) |
| `hip-yolo-xray-seg.pt` | YOLO11n-seg (triangle segmentation) | MTDDH 40/20/40 (`dataset_splits.json`) |
| `hip-yolo-xray-cls.pt` | YOLO11n detector (IHDI grades 1–4) | MTDDH 40/20/40 (`dataset_splits.json`) |
| `rf_ihdi_models.joblib` | Left/right Random Forest meta-classifiers | Refitted on all 1,827 labelled MTDDH images after internal test evaluation |

See the root [README.md](../README.md) for SHA-256 checksums.

## 2. Optional: Retrain the three YOLO models from scratch

Prepare the 40/20/40 YOLO splits from `open-hip-dysplasia/mtddh_xray_2d/dataset_splits.json` (731 train, 365 val, 731 test; training split oversampled to 1,109 images for IHDI grades 2–4) under `./yolo_splits/` matching `paper/configs/{pose,seg,class}.yaml`. Then run:

```bash
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B paper/scripts/training/pose.py
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B paper/scripts/training/seg.py
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B paper/scripts/training/cls.py
```

Each script trains YOLO11n for up to 100 epochs (patience 15, batch size 16, 800×800, seed 0, `fliplr=0.5`, `mosaic=0`) with the radiograph Albumentations pipeline from Table 3 of the paper.

## 3. Run inference (MTDDH internal and AV-DDH external)

Run the three pathways on MTDDH (`open-hip-dysplasia/mtddh_xray_2d/data`, 1,878 images):

```bash
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B paper/scripts/infer/pose.py
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B paper/scripts/infer/seg.py
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 python3 -B paper/scripts/infer/cls.py
```

Each script writes per-image `metrics.json` (including predicted landmarks for pose and segmentation) into `retuve-data/testing-{pose,seg,cls}/`.

To run on the external AV-DDH cohort (2,417 images), update `IMAGE_DIR` to `open-hip-dysplasia/av_ddh_xray/raw` and `OUTPUT_DIR` to `retuve-data/external-testing-{pose,seg,cls}` at the top of each script and re-run.

## 4. Build the feature table and fit the Random Forest

Generate the combined 14-feature-per-side spreadsheet (`runs/ihdi_ensemble.xlsx`) and fit/evaluate the left and right Random Forest meta-classifiers (`n_estimators=25`, `max_depth=2`, `class_weight="balanced"`, `random_state=42`):

```bash
python3 -B paper/scripts/ensemble_to_excel.py
python3 -B paper/scripts/random_forest.py
```

`random_forest.py` excludes the 52 MTDDH test outliers (`open-hip-dysplasia/mtddh_xray_2d/test_exclusions.json`), evaluates the 679-image (1,358-hip) internal test set with 1,000-resample bootstrap 95% CIs (four-grade IHDI and both binary tasks), then refits on all labelled MTDDH images and writes `results/rf_ihdi_models.joblib`.

## 5. Compute internal and external tables

Internal acetabular index (MAE, bias, SD, Pearson *r*, analytical ICC(A,1), and 9.0° consensus filter) and component IHDI metrics (2,000-resample bootstrap 95% CIs, seed 42):

```bash
python3 -B paper/scripts/evaluate_internal.py
```

External AV-DDH evaluation (ungated coverage, 9.0° quality-controlled acetabular-index agreement, threshold-agreed DDH classification >30°, paired Wilcoxon test, and exploratory error-predictor relative risks):

```bash
python3 -B paper/scripts/evaluate_external.py
```

Outputs are written to `results/external/summary.txt`, `results/external/excel/*.csv`, and PNG figures under `results/external/`.
