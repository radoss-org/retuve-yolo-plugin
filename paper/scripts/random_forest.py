#!/usr/bin/env python3

import base64
import io
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

INPUT_PATH = "runs/ihdi_ensemble.xlsx"
SHEET_NAME = "results"
OUTPUT_DIR = "results"
N_ESTIMATORS = 25
MAX_DEPTH = 2
RANDOM_STATE = 42
PLOTLY_OUTPUT_HTML = os.path.join(
    OUTPUT_DIR, "rf_ihdi_confusion_interactive.html")
BINARY_CONFUSION_PNG = os.path.join(OUTPUT_DIR, "rf_ihdi_binary_confusion.png")
MODEL_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "rf_ihdi_models.joblib")
COMPOSITE_DOWNSCALE = 1
MAX_HOVER_EXAMPLES = 40
IMG_ROOT_DIR = (
    "retuve-data/testing-manual"
)
SEG_ROOT_DIR = (
    "retuve-data/testing-seg"
)
POSE_ROOT_DIR = (
    "retuve-data/testing-pose"
)
IMG_FILENAME = "img.jpg"

GRADE15_BORDER_DIST_THRESHOLD = 8.0

with open("./outliers.json", "r") as file:
    EXCLUDE_DATASETS = json.load(file)


@dataclass
class SideConfig:
    side: str
    target_col: str
    feature_cols: List[str]


def extract_grade_from_str(value: Optional[str]) -> Optional[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    s = str(value)
    m = re.search(r"(\d+)", s)
    if m:
        return int(m.group(1))
    return None


def build_side_config(columns: List[str], side: str) -> SideConfig:
    prefix_fields = [
        f"pose_ihdi_{side}",
        f"seg_ihdi_{side}",
        f"ensemble_majority_{side}",
        f"pose_ace_index_{side}",
        f"pose_wiberg_index_{side}",
        f"pose_ihdi_grade_{side}",
        f"pose_tonnis_grade_{side}",
        f"seg_ace_index_{side}",
        f"seg_wiberg_index_{side}",
        f"seg_ihdi_grade_{side}",
        f"pose_landmark_dist_{side}",
        f"seg_landmark_dist_{side}",
        f"pose_grade12_border_dist_{side}",
        f"seg_grade12_border_dist_{side}",
    ]
    cls_grade_col = f"cls_{side}_grade"
    cls_conf_col = f"cls_{side}_confidence"

    feature_cols = [c for c in prefix_fields if c in columns]
    if cls_conf_col in columns:
        feature_cols.append(cls_conf_col)
    if cls_grade_col in columns:
        feature_cols.append(cls_grade_col)

    target_col = f"real_ihdi_{side}"
    if target_col not in columns:
        raise ValueError(
            f"Target column {target_col} not found in columns: {columns}")

    return SideConfig(side=side, target_col=target_col, feature_cols=feature_cols)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]

    for side in ("left", "right"):
        cls_col = f"cls_{side}_grade"
        if cls_col in df.columns:
            df[cls_col + "_num"] = df[cls_col].apply(extract_grade_from_str)
            df.drop(columns=[cls_col], inplace=True)
            df.rename(columns={cls_col + "_num": cls_col}, inplace=True)
    return df


def zeros_to_nan_for_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X.loc[X[col] == 0, col] = np.nan
    return X


def get_splits(df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if "split" in df.columns:
        split = df["split"].astype(str).str.lower().values
        train_idx = np.where(np.isin(split, ["train", "training"]))[0]
        val_idx = np.where(np.isin(split, ["val", "valid", "validation"]))[0]
        test_idx = np.where(np.isin(split, ["test"]))[0]

        train_val_idx = np.concatenate([train_idx, val_idx])

        if len(train_val_idx) > 0 and len(test_idx) > 0:
            return train_val_idx, test_idx

    return np.arange(len(df)), None


def calculate_ci_95(scores: np.ndarray) -> Tuple[float, float]:
    if len(scores) < 2:
        return np.nan, np.nan
    lower = np.percentile(scores, 2.5)
    upper = np.percentile(scores, 97.5)
    return float(lower), float(upper)


def train_for_side(
    df: pd.DataFrame,
    cfg: SideConfig,
    n_estimators: int,
    max_depth: Optional[int],
    random_state: int,
    excluded_indices: Optional[np.ndarray],
) -> Dict[str, any]:
    y_raw = df[cfg.target_col]
    mask_valid = ~y_raw.isna()
    df_side = df.loc[mask_valid].copy()
    y = df_side[cfg.target_col].astype(int).values

    missing_features = [
        c for c in cfg.feature_cols if c not in df_side.columns]
    X = df_side[[c for c in cfg.feature_cols if c in df_side.columns]].copy()

    X = zeros_to_nan_for_features(X)

    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")

    imputer = SimpleImputer(strategy="constant", fill_value=-1.0)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced",
    )

    pipe = Pipeline([("impute", imputer), ("clf", rf)])

    train_val_idx, test_idx = get_splits(df_side)

    metrics: Dict[str, any] = {}

    if test_idx is not None:
        # Apply exclusions only to the test set
        if excluded_indices is not None:
            # Convert test indices (relative to df_side) to check against excluded_indices
            # We need to find the overlap between test_idx and excluded_indices
            # excluded_indices are indices in the original df, df_side uses .loc[mask_valid]
            # So we need to map back to original indices to check exclusion
            test_original_indices = df_side.index[test_idx]
            # Create a boolean mask for test_idx to keep
            keep_mask = ~test_original_indices.isin(excluded_indices)
            test_idx = test_idx[keep_mask]

        X_train_val = X.iloc[train_val_idx]
        y_train_val = y[train_val_idx]
        X_test = X.iloc[test_idx]
        y_test = y[test_idx]

        pipe.fit(X_train_val, y_train_val)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        X_test_imputed = pipe.named_steps["impute"].transform(X_test)
        all_zero_or_neg_one = np.all(
            (X_test_imputed == -1) | (X_test_imputed == 0), axis=1
        )
        grade_one_mask = y_pred == 1
        switch_mask = all_zero_or_neg_one & grade_one_mask
        y_pred[switch_mask] = 4

        n_bootstrap = 1000
        accuracies = []
        f1_scores_list = []
        kappas = []

        if len(y_test) > 0:
            for _ in range(n_bootstrap):
                indices = np.random.choice(
                    len(y_test), size=len(y_test), replace=True)
                y_test_boot = y_test[indices]
                y_pred_boot = y_pred[indices]

                accuracies.append(accuracy_score(y_test_boot, y_pred_boot))
                f1_scores_list.append(
                    f1_score(y_test_boot, y_pred_boot, average="macro")
                )
                kappas.append(cohen_kappa_score(y_test_boot, y_pred_boot))

            accuracies = np.array(accuracies)
            f1_scores_list = np.array(f1_scores_list)
            kappas = np.array(kappas)

            acc_ci = calculate_ci_95(accuracies)
            f1_ci = calculate_ci_95(f1_scores_list)
            kappa_ci = calculate_ci_95(kappas)
        else:
            acc_ci = (np.nan, np.nan)
            f1_ci = (np.nan, np.nan)
            kappa_ci = (np.nan, np.nan)

        metrics["test_accuracy"] = (
            float(accuracy_score(y_test, y_pred)) if len(
                y_test) > 0 else np.nan
        )
        metrics["test_accuracy_ci"] = acc_ci
        metrics["test_f1_macro"] = (
            float(f1_score(y_test, y_pred, average="macro"))
            if len(y_test) > 0
            else np.nan
        )
        metrics["test_f1_macro_ci"] = f1_ci
        metrics["test_kappa"] = (
            float(cohen_kappa_score(y_test, y_pred)
                  ) if len(y_test) > 0 else np.nan
        )
        metrics["test_kappa_ci"] = kappa_ci
        metrics["test_report"] = (
            classification_report(y_test, y_pred, output_dict=True)
            if len(y_test) > 0
            else {}
        )
        metrics["test_confusion_matrix"] = (
            confusion_matrix(y_test, y_pred).tolist() if len(
                y_test) > 0 else []
        )

        metrics["y_test"] = y_test
        metrics["y_pred"] = y_pred
        metrics["test_indices"] = df_side.index[test_idx].values
    else:
        pipe.fit(X, y)

    pipe.fit(X, y)

    clf = pipe.named_steps["clf"]
    importances = clf.feature_importances_.tolist()
    metrics["feature_importances"] = {
        feat: float(imp) for feat, imp in zip(list(X.columns), importances)
    }
    metrics["features"] = list(X.columns)
    metrics["pipeline"] = pipe

    return metrics


def analyze_split_distribution(df: pd.DataFrame) -> Dict[str, any]:
    split_info = {}

    for side in ["left", "right"]:
        target_col = f"real_ihdi_{side}"
        if target_col not in df.columns:
            continue

        side_info = {}
        for split_name in ["train", "val", "test"]:
            split_mask = df["split"].str.lower() == split_name
            split_data = df[split_mask]
            y_split = split_data[target_col].dropna()

            if len(y_split) == 0:
                continue

            grade_counts = y_split.value_counts().sort_index()
            total_samples = len(y_split)

            side_info[split_name] = {
                "total_samples": int(total_samples),
                "grade_distribution": {int(k): int(v) for k, v in grade_counts.items()},
                "grade_percentages": {
                    int(k): float(v / total_samples * 100)
                    for k, v in grade_counts.items()
                },
            }

        split_info[side] = side_info

    return split_info


def analyze_prediction_errors(df: pd.DataFrame, results: Dict[str, any]) -> None:
    for side in ["left", "right"]:
        if (
            side not in results
            or "y_test" not in results[side]
            or "y_pred" not in results[side]
            or "test_indices" not in results[side]
        ):
            continue

        y_test = results[side]["y_test"]
        y_pred = results[side]["y_pred"]
        test_indices = results[side]["test_indices"]

        error_mask = (y_pred == 1) & ((y_test == 3) | (y_test == 4))
        error_indices = np.where(error_mask)[0]

        if len(error_indices) > 0:
            for i, idx in enumerate(error_indices):
                true_grade = y_test[idx]
                pred_grade = y_pred[idx]
                original_idx = test_indices[idx]
                original_row = df.loc[original_idx]
                subfolder = original_row["sample_id"]


def _load_image(path: str) -> Optional[Image.Image]:
    try:
        if os.path.exists(path):
            return Image.open(path).convert("RGB")
    except Exception:
        pass
    return None


def _compose_triplet(manual_path: str, seg_path: str, pose_path: str) -> Optional[str]:
    def _downscale(img: Optional[Image.Image]) -> Optional[Image.Image]:
        if img is None:
            return None
        if COMPOSITE_DOWNSCALE and COMPOSITE_DOWNSCALE > 1:
            w, h = img.size
            w2 = max(1, w // COMPOSITE_DOWNSCALE)
            h2 = max(1, h // COMPOSITE_DOWNSCALE)
            if w2 != w or h2 != h:
                img = img.resize((w2, h2), Image.BILINEAR)
        return img

    manual = _downscale(_load_image(manual_path))
    seg = _load_image(seg_path)
    pose = _load_image(pose_path)

    if manual is None:
        manual = seg or pose
        if manual is None:
            return None

    left_w, left_h = manual.size

    seg_w = seg.width if seg else 0
    seg_h = seg.height if seg else 0
    pose_w = pose.width if pose else 0
    pose_h = pose.height if pose else 0

    right_w = max(seg_w, pose_w, left_w // 2)

    total_w = left_w + right_w
    total_h = max(left_h, seg_h + pose_h)

    canvas = Image.new("RGB", (total_w, total_h), color=(255, 255, 255))
    canvas.paste(manual, (0, 0))

    if seg is not None:
        seg_x = left_w + max(0, (right_w - seg.width) // 2)
        seg_y = max(0, (seg_h - seg.height) // 2) if seg_h > 0 else 0
        canvas.paste(seg, (seg_x, seg_y))

    if pose is not None:
        pose_x = left_w + max(0, (right_w - pose.width) // 2)
        pose_y = seg_h
        if pose_y + pose.height <= total_h:
            canvas.paste(pose, (pose_x, pose_y))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=80)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(
        "ascii"
    )
    return data_uri


def _collect_combined_test_data(
    df: pd.DataFrame, results: Dict[str, any]
) -> Dict[str, any]:
    combined = {
        "y_test": [],
        "y_pred": [],
        "sample_ids": [],
        "sides": [],
    }

    for side in ["left", "right"]:
        if (
            side not in results
            or "y_test" not in results[side]
            or "y_pred" not in results[side]
            or "test_indices" not in results[side]
        ):
            continue

        y_test = results[side]["y_test"]
        y_pred = results[side]["y_pred"]
        test_indices = results[side]["test_indices"]

        if len(y_test) == 0:
            continue

        sample_ids = df.loc[test_indices, "sample_id"].astype(str).values

        combined["y_test"].extend(list(y_test))
        combined["y_pred"].extend(list(y_pred))
        combined["sample_ids"].extend(list(sample_ids))
        combined["sides"].extend([side] * len(y_test))

    combined["y_test"] = np.array(combined["y_test"], dtype=int)
    combined["y_pred"] = np.array(combined["y_pred"], dtype=int)
    combined["sample_ids"] = np.array(combined["sample_ids"], dtype=str)
    combined["sides"] = np.array(combined["sides"], dtype=str)

    return combined


def _compute_combined_metrics(y_test: np.ndarray, y_pred: np.ndarray) -> Dict[str, any]:
    metrics: Dict[str, any] = {}
    if len(y_test) == 0:
        metrics["accuracy"] = np.nan
        metrics["accuracy_ci"] = (np.nan, np.nan)
        metrics["f1_macro"] = np.nan
        metrics["f1_macro_ci"] = (np.nan, np.nan)
        metrics["kappa"] = np.nan
        metrics["kappa_ci"] = (np.nan, np.nan)
        metrics["report"] = {}
        metrics["confusion_matrix"] = []
        return metrics

    n_bootstrap = 1000
    accuracies = []
    f1_scores_list = []
    kappas = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y_test), size=len(y_test), replace=True)
        y_test_boot = y_test[indices]
        y_pred_boot = y_pred[indices]

        accuracies.append(accuracy_score(y_test_boot, y_pred_boot))
        f1_scores_list.append(
            f1_score(y_test_boot, y_pred_boot, average="macro"))
        kappas.append(cohen_kappa_score(y_test_boot, y_pred_boot))

    accuracies = np.array(accuracies)
    f1_scores_list = np.array(f1_scores_list)
    kappas = np.array(kappas)

    acc_ci = calculate_ci_95(accuracies)
    f1_ci = calculate_ci_95(f1_scores_list)
    kappa_ci = calculate_ci_95(kappas)

    metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
    metrics["accuracy_ci"] = acc_ci
    metrics["f1_macro"] = float(f1_score(y_test, y_pred, average="macro"))
    metrics["f1_macro_ci"] = f1_ci
    metrics["kappa"] = float(cohen_kappa_score(y_test, y_pred))
    metrics["kappa_ci"] = kappa_ci
    metrics["report"] = classification_report(y_test, y_pred, output_dict=True)
    metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
    return metrics


def create_interactive_confusion_plot(
    df: pd.DataFrame, results: Dict[str, any], output_html: str
) -> None:
    combined = _collect_combined_test_data(df, results)
    y_test = combined["y_test"]
    y_pred = combined["y_pred"]
    sample_ids = combined["sample_ids"]
    sides = combined["sides"]

    avg_border_map: Dict[Tuple[str, str], float] = {}
    pose_cols = [c for c in df.columns if c.startswith(
        "pose_grade12_border_dist_")]
    seg_cols = [c for c in df.columns if c.startswith(
        "seg_grade12_border_dist_")]
    has_pose = len(pose_cols) > 0
    has_seg = len(seg_cols) > 0

    for _, row in df.iterrows():
        sid = str(row["sample_id"])
        for side in ["left", "right"]:
            pose_col = f"pose_grade12_border_dist_{side}"
            seg_col = f"seg_grade12_border_dist_{side}"
            vals = []
            if pose_col in df.columns and not pd.isna(row.get(pose_col)):
                vals.append(float(row[pose_col]))
            if seg_col in df.columns and not pd.isna(row.get(seg_col)):
                vals.append(float(row[seg_col]))
            if vals:
                avg_border_map[(sid, side)] = float(np.mean(vals))

    metrics = _compute_combined_metrics(y_test, y_pred)
    kappa = metrics["kappa"]
    f1_macro = metrics["f1_macro"]

    title = "Combined Left+Right"
    if (
        kappa is not None
        and not np.isnan(kappa)
        and f1_macro is not None
        and not np.isnan(f1_macro)
    ):
        title = f"Combined Left+Right: Kappa={kappa:.3f}, F1={f1_macro:.3f}"

    fig = make_subplots(rows=1, cols=1, subplot_titles=(title,))

    if len(y_test) == 0:
        fig.add_trace(
            go.Heatmap(
                z=[[0]],
                x=["No Data"],
                y=["No Data"],
                colorscale="Blues",
                showscale=False,
            ),
            row=1,
            col=1,
        )
        fig.update_xaxes(title_text="Predicted", row=1, col=1)
        fig.update_yaxes(title_text="Actual", row=1, col=1)
    else:
        classes = sorted(list(set(list(y_test) + list(y_pred))))
        class_to_pos = {c: i for i, c in enumerate(classes)}
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        cm = cm.astype(int)
        with np.errstate(divide="ignore", invalid="ignore"):
            row_sums = cm.sum(axis=1, keepdims=True).astype(float)
            cm_norm = np.divide(
                cm,
                row_sums,
                out=np.zeros_like(cm, dtype=float),
                where=row_sums != 0,
            )

        items_grid = [[[] for _ in classes] for _ in classes]
        for k in range(len(y_test)):
            a = int(y_test[k])
            p = int(y_pred[k])
            a_pos = class_to_pos[a]
            p_pos = class_to_pos[p]
            sid = str(sample_ids[k])
            side = str(sides[k])
            if len(items_grid[a_pos][p_pos]) >= MAX_HOVER_EXAMPLES:
                continue
            manual_path = os.path.join(IMG_ROOT_DIR, sid, IMG_FILENAME)
            seg_path = os.path.join(SEG_ROOT_DIR, sid, IMG_FILENAME)
            pose_path = os.path.join(POSE_ROOT_DIR, sid, IMG_FILENAME)
            data_uri = _compose_triplet(manual_path, seg_path, pose_path)

            avg_border = avg_border_map.get((sid, side), np.nan)
            if np.isnan(avg_border):
                metric_str = "avg_border_dist: N/A"
            else:
                metric_str = f"avg_border_dist: {avg_border:.2f}"

            items_grid[a_pos][p_pos].append(
                {
                    "id": f"{sid} ({side})",
                    "img": data_uri,
                    "metric": metric_str,
                }
            )

        customdata = [
            [{"items": items_grid[i][j]} for j in range(len(classes))]
            for i in range(len(classes))
        ]

        heatmap = go.Heatmap(
            z=cm_norm,
            x=[f"Grade {c}" for c in classes],
            y=[f"Grade {c}" for c in classes],
            colorscale="Blues",
            showscale=True,
            zmin=0,
            zmax=1,
            text=cm,
            texttemplate="%{text}",
            textfont=dict(color="black"),
            hovertemplate=(
                "Actual %{y}<br>Predicted %{x}<br>"
                "Count %{text}<br>Norm %{z:.2f}<extra></extra>"
            ),
            customdata=customdata,
        )
        fig.add_trace(heatmap, row=1, col=1)
        fig.update_xaxes(title_text="Predicted", row=1, col=1)
        fig.update_yaxes(title_text="Actual", row=1, col=1)

    title_text = "IHDI Grade Confusion Matrix (Combined Left+Right, Test Set)"

    fig.update_layout(
        title_text=title_text,
        hovermode="closest",
        width=900,
        height=600,
        template="plotly_white",
        margin=dict(l=60, r=460, t=60, b=60),
    )

    post_script = (
        "(function(){\n"
        "var gd = document.getElementById('rf_cm_fig');\n"
        "if(!gd) return;\n"
        "var pinned = null;\n"
        "var panelWidth = 600;\n"
        "window.showFullscreen = function(imgSrc){\n"
        "  var overlay = document.createElement('div');\n"
        "  overlay.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.9);z-index:10000;display:flex;align-items:center;justify-content:center;cursor:pointer;';\n"
        "  var img = document.createElement('img');\n"
        "  img.src = imgSrc;\n"
        "  img.style.cssText = 'max-width:95%;max-height:95%;object-fit:contain;border-radius:8px;';\n"
        "  overlay.appendChild(img);\n"
        "  var closeOverlay = function(){ if(document.body.contains(overlay)) document.body.removeChild(overlay); };\n"
        "  overlay.onclick = closeOverlay;\n"
        "  var keyHandler = function(e){ if(e.key === 'Escape'){ closeOverlay(); document.removeEventListener('keydown', keyHandler); } };\n"
        "  document.addEventListener('keydown', keyHandler);\n"
        "  document.body.appendChild(overlay);\n"
        "};\n"
        "function ensurePanel(){\n"
        "  var p = document.getElementById('cm-preview');\n"
        "  if(!p){\n"
        "    p = document.createElement('div');\n"
        "    p.id = 'cm-preview';\n"
        "    p.style.position='fixed';\n"
        "    p.style.top='10px';\n"
        "    p.style.right='10px';\n"
        "    p.style.width=panelWidth+'px';\n"
        "    p.style.maxHeight='90vh';\n"
        "    p.style.overflow='auto';\n"
        "    p.style.background='rgba(255,255,255,0.98)';\n"
        "    p.style.border='1px solid #ccc';\n"
        "    p.style.padding='8px';\n"
        "    p.style.boxShadow='0 2px 8px rgba(0,0,0,0.2)';\n"
        "    p.style.borderRadius='8px';\n"
        "    p.style.resize='horizontal';\n"
        "    p.style.direction='rtl';\n"
        "    p.style.minWidth='300px';\n"
        "    p.style.maxWidth='1200px';\n"
        '    p.innerHTML = \'<div style="direction:ltr;display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;"><b>Hover examples</b><span style="font:10px sans-serif;color:#999;margin-left:8px;">(Click images for fullscreen)</span></div><div style="direction:ltr;font:12px sans-serif;color:#666;margin-bottom:10px;">Hover a cell to preview images • Drag left edge to resize</div>\';\n'
        "    var btnContainer = document.createElement('div');\n"
        "    btnContainer.style.cssText = 'margin-bottom:10px;';\n"
        "    var clearBtn = document.createElement('button');\n"
        "    clearBtn.textContent = 'Clear pin';\n"
        "    clearBtn.style.cssText = 'padding:4px 8px;font:12px sans-serif;';\n"
        "    clearBtn.onclick = function(){ pinned = null; };\n"
        "    btnContainer.appendChild(clearBtn);\n"
        "    p.appendChild(btnContainer);\n"
        "    if(window.ResizeObserver){\n"
        "      var resizeObserver = new ResizeObserver(function(entries){\n"
        "        for(var entry of entries){\n"
        "          panelWidth = Math.round(entry.contentRect.width);\n"
        "        }\n"
        "      });\n"
        "      resizeObserver.observe(p);\n"
        "    }\n"
        "    document.body.appendChild(p);\n"
        "  }\n"
        "  return p;\n"
        "}\n"
        "var panel = ensurePanel();\n"
        "function render(pt){\n"
        "  var cd = pt.customdata || {};\n"
        "  var items = cd.items || [];\n"
        "  var html = '<div style=\"direction:ltr;display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;\"><b>Actual '+pt.y+', Predicted '+pt.x+'</b><span style=\"font:10px sans-serif;color:#999;margin-left:8px;\">(Click images for fullscreen)</span></div>';\n"
        "  for(var i=0;i<items.length;i++){\n"
        "    var it = items[i];\n"
        "    var cap = (it.id||'') + '';\n"
        "    var metric = it.metric || '';\n"
        "    if(it.img){\n"
        '      html += \'<div style="margin-bottom:8px"><img onclick="showFullscreen(this.src)" style="width:100%;display:block;border:1px solid #ddd;cursor:pointer;border-radius:4px;transition:all 0.2s ease;" onmouseover="this.style.borderColor=\\\'#007acc\\\'" onmouseout="this.style.borderColor=\\\'#ddd\\\'" src="\'+it.img+\'"/><div style="font:12px monospace;color:#333;margin-top:4px;">\'+cap+\'</div><div style="font:11px monospace;color:#555;">\'+metric+\'</div></div>\';\n'
        "    } else {\n"
        "      html += '<div style=\"margin-bottom:4px;font:12px monospace;color:#333\">'+cap+' (no image)</div>';\n"
        "    }\n"
        "  }\n"
        "  var contentDiv = document.createElement('div');\n"
        "  contentDiv.innerHTML = html;\n"
        "  var children = Array.from(panel.children);\n"
        "  for(var i = children.length - 1; i >= 2; i--){\n"
        "    panel.removeChild(children[i]);\n"
        "  }\n"
        "  panel.appendChild(contentDiv);\n"
        "}\n"
        "gd.on('plotly_hover', function(ev){\n"
        "  if(pinned){ return; }\n"
        "  var pt = (ev && ev.points && ev.points[0]) || null;\n"
        "  if(!pt){ return; }\n"
        "  render(pt);\n"
        "});\n"
        "gd.on('plotly_click', function(ev){\n"
        "  var pt = (ev && ev.points && ev.points[0]) || null;\n"
        "  if(!pt){ pinned = null; return; }\n"
        "  if(pinned && pinned.x===pt.x && pinned.y===pt.y){ pinned = null; return; }\n"
        "  pinned = {x: pt.x, y: pt.y, customdata: pt.customdata};\n"
        "  render(pt);\n"
        "});\n"
        "})();"
    )

    os.makedirs(os.path.dirname(output_html), exist_ok=True)
    fig.write_html(
        output_html,
        include_plotlyjs="cdn",
        full_html=True,
        post_script=post_script,
        div_id="rf_cm_fig",
    )


def create_feature_importance_plot(results: Dict[str, any], output_png: str) -> None:
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle(
            "Random Forest Feature Importances", fontsize=16, fontweight="bold"
        )

        left_features = results["left"]["features"]
        left_importances = [
            results["left"]["feature_importances"].get(f, 0.0) for f in left_features
        ]
        left_features_short = [
            f.replace("_left", "").replace("_", "\n") for f in left_features
        ]

        ax1.barh(
            range(len(left_importances)),
            left_importances,
            color="skyblue",
            alpha=0.7,
        )
        ax1.set_yticks(range(len(left_features_short)))
        ax1.set_yticklabels(left_features_short, fontsize=10)
        ax1.set_xlabel("Importance")
        ax1.set_title("Left Side - Feature Importances")
        ax1.grid(True, alpha=0.3)

        right_features = results["right"]["features"]
        right_importances = [
            results["right"]["feature_importances"].get(f, 0.0) for f in right_features
        ]
        right_features_short = [
            f.replace("_right", "").replace("_", "\n") for f in right_features
        ]

        ax2.barh(
            range(len(right_importances)),
            right_importances,
            color="lightcoral",
            alpha=0.7,
        )
        ax2.set_yticks(range(len(right_features_short)))
        ax2.set_yticklabels(right_features_short, fontsize=10)
        ax2.set_xlabel("Importance")
        ax2.set_title("Right Side - Feature Importances")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_png, dpi=300, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"Error creating feature importance plot: {e}", file=sys.stderr)


def create_binary_confusion_plot(results: Dict[str, any], output_png: str) -> None:
    all_y_test = []
    all_y_pred = []
    all_sides = []
    all_test_indices = []

    for side in ["left", "right"]:
        if (
            side in results
            and "y_test" in results[side]
            and "y_pred" in results[side]
            and "test_indices" in results[side]
        ):
            all_y_test.extend(results[side]["y_test"])
            all_y_pred.extend(results[side]["y_pred"])
            all_sides.extend([side] * len(results[side]["y_test"]))
            all_test_indices.extend(results[side]["test_indices"])

    if not all_y_test:
        print(
            "No test data available for binary confusion matrix.",
            file=sys.stderr,
        )
        return

    all_y_test = np.array(all_y_test, dtype=int)
    all_y_pred = np.array(all_y_pred, dtype=int)
    all_sides = np.array(all_sides, dtype=str)
    all_test_indices = np.array(all_test_indices)

    binary_y_test_1 = np.array([0 if y == 1 else 1 for y in all_y_test])
    binary_y_pred_1 = np.array([0 if y == 1 else 1 for y in all_y_pred])

    cm1 = confusion_matrix(binary_y_test_1, binary_y_pred_1, labels=[0, 1])
    tn1, fp1, fn1, tp1 = cm1.ravel()

    specificity1 = tn1 / (tn1 + fp1) if (tn1 + fp1) > 0 else 0
    sensitivity1 = tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0
    kappa1 = cohen_kappa_score(binary_y_test_1, binary_y_pred_1)
    f1_binary1 = f1_score(binary_y_test_1, binary_y_pred_1, pos_label=1)

    n_bootstrap = 1000
    sensitivities1 = []
    specificities1 = []
    kappas1 = []
    f1_binaries1 = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(
            len(binary_y_test_1), size=len(binary_y_test_1), replace=True
        )
        y_test_boot = binary_y_test_1[indices]
        y_pred_boot = binary_y_pred_1[indices]

        cm_boot = confusion_matrix(y_test_boot, y_pred_boot, labels=[0, 1])
        tn_boot, fp_boot, fn_boot, tp_boot = cm_boot.ravel()

        sensitivities1.append(
            tp_boot / (tp_boot + fn_boot) if (tp_boot +
                                              fn_boot) > 0 else np.nan
        )
        specificities1.append(
            tn_boot / (tn_boot + fp_boot) if (tn_boot +
                                              fp_boot) > 0 else np.nan
        )
        kappas1.append(cohen_kappa_score(y_test_boot, y_pred_boot))
        f1_binaries1.append(f1_score(y_test_boot, y_pred_boot, pos_label=1))

    sens_ci1 = calculate_ci_95(np.array(sensitivities1)[
                               ~np.isnan(sensitivities1)])
    spec_ci1 = calculate_ci_95(np.array(specificities1)[
                               ~np.isnan(specificities1)])
    kappa_ci1 = calculate_ci_95(np.array(kappas1)[~np.isnan(kappas1)])
    f1_binary_ci1 = calculate_ci_95(
        np.array(f1_binaries1)[~np.isnan(f1_binaries1)])

    def to_12_34_binary(y: int) -> int:
        return 0 if y in (1, 2) else 1

    binary_y_test_2 = np.array([to_12_34_binary(y) for y in all_y_test])
    binary_y_pred_2 = np.array([to_12_34_binary(y) for y in all_y_pred])

    cm2 = confusion_matrix(binary_y_test_2, binary_y_pred_2, labels=[0, 1])
    tn2, fp2, fn2, tp2 = cm2.ravel()

    specificity2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0
    sensitivity2 = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else 0
    kappa2 = cohen_kappa_score(binary_y_test_2, binary_y_pred_2)
    f1_binary2 = f1_score(binary_y_test_2, binary_y_pred_2, pos_label=1)

    sensitivities2 = []
    specificities2 = []
    kappas2 = []
    f1_binaries2 = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(
            len(binary_y_test_2), size=len(binary_y_test_2), replace=True
        )
        y_test_boot = binary_y_test_2[indices]
        y_pred_boot = binary_y_pred_2[indices]

        cm_boot = confusion_matrix(y_test_boot, y_pred_boot, labels=[0, 1])
        tn_boot, fp_boot, fn_boot, tp_boot = cm_boot.ravel()

        sensitivities2.append(
            tp_boot / (tp_boot + fn_boot) if (tp_boot +
                                              fn_boot) > 0 else np.nan
        )
        specificities2.append(
            tn_boot / (tn_boot + fp_boot) if (tn_boot +
                                              fp_boot) > 0 else np.nan
        )
        kappas2.append(cohen_kappa_score(y_test_boot, y_pred_boot))
        f1_binaries2.append(f1_score(y_test_boot, y_pred_boot, pos_label=1))

    sens_ci2 = calculate_ci_95(np.array(sensitivities2)[
                               ~np.isnan(sensitivities2)])
    spec_ci2 = calculate_ci_95(np.array(specificities2)[
                               ~np.isnan(specificities2)])
    kappa_ci2 = calculate_ci_95(np.array(kappas2)[~np.isnan(kappas2)])
    f1_binary_ci2 = calculate_ci_95(
        np.array(f1_binaries2)[~np.isnan(f1_binaries2)])

    df_full = pd.read_excel(INPUT_PATH, sheet_name=SHEET_NAME)
    df_full = preprocess_dataframe(df_full)

    pose_dists = []
    seg_dists = []
    for idx, side in zip(all_test_indices, all_sides):
        row = df_full.loc[idx]
        pose_col = f"pose_grade12_border_dist_{side}"
        seg_col = f"seg_grade12_border_dist_{side}"
        pose_val = (
            row[pose_col]
            if pose_col in df_full.columns and not pd.isna(row.get(pose_col))
            else np.nan
        )
        seg_val = (
            row[seg_col]
            if seg_col in df_full.columns and not pd.isna(row.get(seg_col))
            else np.nan
        )
        pose_dists.append(pose_val)
        seg_dists.append(seg_val)

    pose_dists = np.array(pose_dists, dtype=float)
    seg_dists = np.array(seg_dists, dtype=float)
    avg_dists = np.nanmean(np.vstack([pose_dists, seg_dists]), axis=0)

    def to_1_1p5_vs_2_4(y: int, avg_dist: float) -> int:
        if y == 1:
            return 0

        if y == 2 and avg_dist < GRADE15_BORDER_DIST_THRESHOLD:
            return 0

        return 1

    grade_1p5_count = 0
    for y, d in zip(all_y_test, avg_dists):
        if y in (1, 2) and not np.isnan(d) and d < GRADE15_BORDER_DIST_THRESHOLD:
            grade_1p5_count += 1

    binary_y_test_3 = np.array(
        [to_1_1p5_vs_2_4(y, d) for y, d in zip(all_y_test, avg_dists)],
        dtype=int,
    )
    binary_y_pred_3 = np.array(
        [to_1_1p5_vs_2_4(y, d) for y, d in zip(all_y_pred, avg_dists)],
        dtype=int,
    )

    cm3 = confusion_matrix(binary_y_test_3, binary_y_pred_3, labels=[0, 1])
    tn3, fp3, fn3, tp3 = cm3.ravel()

    specificity3 = tn3 / (tn3 + fp3) if (tn3 + fp3) > 0 else 0
    sensitivity3 = tp3 / (tp3 + fn3) if (tp3 + fn3) > 0 else 0
    kappa3 = cohen_kappa_score(binary_y_test_3, binary_y_pred_3)
    f1_binary3 = f1_score(binary_y_test_3, binary_y_pred_3, pos_label=1)

    sensitivities3 = []
    specificities3 = []
    kappas3 = []
    f1_binaries3 = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(
            len(binary_y_test_3), size=len(binary_y_test_3), replace=True
        )
        y_test_boot = binary_y_test_3[indices]
        y_pred_boot = binary_y_pred_3[indices]

        cm_boot = confusion_matrix(y_test_boot, y_pred_boot, labels=[0, 1])
        tn_boot, fp_boot, fn_boot, tp_boot = cm_boot.ravel()

        sensitivities3.append(
            tp_boot / (tp_boot + fn_boot) if (tp_boot +
                                              fn_boot) > 0 else np.nan
        )
        specificities3.append(
            tn_boot / (tn_boot + fp_boot) if (tn_boot +
                                              fp_boot) > 0 else np.nan
        )
        kappas3.append(cohen_kappa_score(y_test_boot, y_pred_boot))
        f1_binaries3.append(f1_score(y_test_boot, y_pred_boot, pos_label=1))

    sens_ci3 = calculate_ci_95(np.array(sensitivities3)[
                               ~np.isnan(sensitivities3)])
    spec_ci3 = calculate_ci_95(np.array(specificities3)[
                               ~np.isnan(specificities3)])
    kappa_ci3 = calculate_ci_95(np.array(kappas3)[~np.isnan(kappas3)])
    f1_binary_ci3 = calculate_ci_95(
        np.array(f1_binaries3)[~np.isnan(f1_binaries3)])

    fig, axes = plt.subplots(3, 1, figsize=(8, 18))

    def draw_cm(
        ax,
        cm,
        title,
        sensitivity,
        sens_ci,
        specificity,
        spec_ci,
        kappa,
        kappa_ci,
        f1_binary,
        f1_ci,
        ylabel_suffix,
    ) -> None:
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=[
                f"Negative ({ylabel_suffix[0]})",
                f"Positive ({ylabel_suffix[1]})",
            ],
            yticklabels=[
                f"Negative ({ylabel_suffix[0]})",
                f"Positive ({ylabel_suffix[1]})",
            ],
            title=title,
            ylabel="Actual Label",
            xlabel="Predicted Label",
        )

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )

        fmt = "d"
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], fmt),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        metrics_text = (
            f"Sensitivity: {sensitivity:.3f} "
            f"[{sens_ci[0]:.3f}-{sens_ci[1]:.3f}]\n"
            f"Specificity: {specificity:.3f} "
            f"[{spec_ci[0]:.3f}-{spec_ci[1]:.3f}]\n"
            f"Kappa: {kappa:.3f} "
            f"[{kappa_ci[0]:.3f}-{kappa_ci[1]:.3f}]\n"
            f"Binary F1: {f1_binary:.3f} "
            f"[{f1_ci[0]:.3f}-{f1_ci[1]:.3f}]"
        )
        ax.text(
            1.05,
            -0.1,
            metrics_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", fc="wheat", alpha=0.5),
        )

    draw_cm(
        axes[0],
        cm1,
        "Binary IHDI Confusion (Test Set): Grade 1 vs Grades 2–4",
        sensitivity1,
        sens_ci1,
        specificity1,
        spec_ci1,
        kappa1,
        kappa_ci1,
        f1_binary1,
        f1_binary_ci1,
        ("Grade 1", "Grades 2–4"),
    )

    draw_cm(
        axes[1],
        cm2,
        "Binary IHDI Confusion (Test Set): Grades 1–2 vs Grades 3–4",
        sensitivity2,
        sens_ci2,
        specificity2,
        spec_ci2,
        kappa2,
        kappa_ci2,
        f1_binary2,
        f1_binary_ci2,
        ("Grades 1–2", "Grades 3–4"),
    )

    draw_cm(
        axes[2],
        cm3,
        (
            "Binary IHDI Confusion (Test Set): "
            "Grades 1–1.5 vs Grades 2–4\n"
            f"(Grade 1.5 if mean(pose/seg grade12 border dist) "
            f"< {GRADE15_BORDER_DIST_THRESHOLD:.1f}; "
            f"n={grade_1p5_count} samples reclassified)"
        ),
        sensitivity3,
        sens_ci3,
        specificity3,
        spec_ci3,
        kappa3,
        kappa_ci3,
        f1_binary3,
        f1_binary_ci3,
        ("Grades 1–1.5", "Grades 2–4"),
    )

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()


def print_high_level_stats(
    df: pd.DataFrame,
    results: Dict[str, any],
    split_distribution: Dict[str, any],
) -> None:
    print("=" * 80)
    print("RANDOM FOREST IHDI GRADE PREDICTION SUMMARY")
    print("=" * 80)

    print(f"\nDataset: {len(df)} total samples")

    for side in ["left", "right"]:
        if side in split_distribution:
            side_data = split_distribution[side]
            train_count = side_data.get("train", {}).get("total_samples", 0)
            val_count = side_data.get("val", {}).get("total_samples", 0)
            test_count = side_data.get("test", {}).get("total_samples", 0)
            print(
                f"{side.capitalize()} side: {train_count} train, {val_count} val, {test_count} test samples"
            )

    print(f"\nModel Performance (Combined Left+Right, Test Set with 95% CI):")
    combined = _collect_combined_test_data(df, results)
    metrics = _compute_combined_metrics(combined["y_test"], combined["y_pred"])

    acc = metrics["accuracy"]
    acc_ci = metrics.get("accuracy_ci", (np.nan, np.nan))
    f1 = metrics["f1_macro"]
    f1_ci = metrics.get("f1_macro_ci", (np.nan, np.nan))
    kappa = metrics["kappa"]
    kappa_ci = metrics.get("kappa_ci", (np.nan, np.nan))

    acc_str = (
        f"{acc:.3f} [{acc_ci[0]:.3f}-{acc_ci[1]:.3f}]"
        if not np.isnan(acc_ci[0])
        else f"{acc:.3f} (CI N/A)"
    )
    f1_str = (
        f"{f1:.3f} [{f1_ci[0]:.3f}-{f1_ci[1]:.3f}]"
        if not np.isnan(f1_ci[0])
        else f"{f1:.3f} (CI N/A)"
    )
    kappa_str = (
        f"{kappa:.3f} [{kappa_ci[0]:.3f}-{kappa_ci[1]:.3f}]"
        if not np.isnan(kappa_ci[0])
        else f"{kappa:.3f} (CI N/A)"
    )

    print("  Test Set:")
    print(f"    Accuracy: {acc_str}")
    print(f"    F1-Score: {f1_str}")
    print(f"    Kappa:    {kappa_str}")

    print(f"\nTop Features:")
    for side in ["left", "right"]:
        if side in results and "feature_importances" in results[side]:
            importances = results[side]["feature_importances"]
            sorted_importances = sorted(
                importances.items(), key=lambda item: item[1], reverse=True
            )
            if sorted_importances:
                for feat, imp in sorted_importances[:3]:
                    print(f"  {side.capitalize():5s}: {feat} ({imp:.3f})")
            else:
                print(
                    f"  {side.capitalize():5s}: "
                    "No features found or all have zero importance."
                )

    print("=" * 80)


def print_binary_classification_results(
    results: Dict[str, any], df: pd.DataFrame
) -> None:
    print("\n" + "=" * 80)
    print("BINARY IHDI CLASSIFICATION RESULTS (Test Set with 95% CI)")
    print("=" * 80)

    all_y_test = []
    all_y_pred = []
    all_test_indices = []

    for side in ["left", "right"]:
        if (
            side in results
            and "y_test" in results[side]
            and "y_pred" in results[side]
            and "test_indices" in results[side]
        ):
            all_y_test.extend(results[side]["y_test"])
            all_y_pred.extend(results[side]["y_pred"])
            all_test_indices.extend(results[side]["test_indices"])

    if not all_y_test:
        print("No test data available for binary classification.", file=sys.stderr)
        return

    all_y_test = np.array(all_y_test, dtype=int)
    all_y_pred = np.array(all_y_pred, dtype=int)
    all_test_indices = np.array(all_test_indices)

    print("\n" + "-" * 80)
    print("Binary Task 1: Grade 1 vs Grades 2-4")
    print("-" * 80)

    binary_y_test_1 = np.array([0 if y == 1 else 1 for y in all_y_test])
    binary_y_pred_1 = np.array([0 if y == 1 else 1 for y in all_y_pred])

    cm1 = confusion_matrix(binary_y_test_1, binary_y_pred_1, labels=[0, 1])
    tn1, fp1, fn1, tp1 = cm1.ravel()

    sensitivity1 = tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0
    specificity1 = tn1 / (tn1 + fp1) if (tn1 + fp1) > 0 else 0
    accuracy1 = (tp1 + tn1) / (tp1 + tn1 + fp1 + fn1)
    kappa1 = cohen_kappa_score(binary_y_test_1, binary_y_pred_1)
    f1_binary1 = f1_score(binary_y_test_1, binary_y_pred_1, pos_label=1)

    n_bootstrap = 1000
    sensitivities1 = []
    specificities1 = []
    accuracies1 = []
    kappas1 = []
    f1_binaries1 = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(
            len(binary_y_test_1), size=len(binary_y_test_1), replace=True
        )
        y_test_boot = binary_y_test_1[indices]
        y_pred_boot = binary_y_pred_1[indices]

        cm_boot = confusion_matrix(y_test_boot, y_pred_boot, labels=[0, 1])
        tn_boot, fp_boot, fn_boot, tp_boot = cm_boot.ravel()

        sensitivities1.append(
            tp_boot / (tp_boot + fn_boot) if (tp_boot +
                                              fn_boot) > 0 else np.nan
        )
        specificities1.append(
            tn_boot / (tn_boot + fp_boot) if (tn_boot +
                                              fp_boot) > 0 else np.nan
        )
        accuracies1.append(accuracy_score(y_test_boot, y_pred_boot))
        kappas1.append(cohen_kappa_score(y_test_boot, y_pred_boot))
        f1_binaries1.append(f1_score(y_test_boot, y_pred_boot, pos_label=1))

    sens_ci1 = calculate_ci_95(np.array(sensitivities1)[
                               ~np.isnan(sensitivities1)])
    spec_ci1 = calculate_ci_95(np.array(specificities1)[
                               ~np.isnan(specificities1)])
    acc_ci1 = calculate_ci_95(np.array(accuracies1)[~np.isnan(accuracies1)])
    kappa_ci1 = calculate_ci_95(np.array(kappas1)[~np.isnan(kappas1)])
    f1_binary_ci1 = calculate_ci_95(
        np.array(f1_binaries1)[~np.isnan(f1_binaries1)])

    print(f"Total samples: {len(binary_y_test_1)}")
    print(f"  Negative (Grade 1): {np.sum(binary_y_test_1 == 0)}")
    print(f"  Positive (Grades 2-4): {np.sum(binary_y_test_1 == 1)}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn1}, FP={fp1}")
    print(f"  FN={fn1}, TP={tp1}")
    print(f"\nMetrics with 95% CI:")
    print(
        f"  Sensitivity (Recall): {sensitivity1:.3f} [{sens_ci1[0]:.3f}-{sens_ci1[1]:.3f}]"
    )
    print(
        f"  Specificity: {specificity1:.3f} [{spec_ci1[0]:.3f}-{spec_ci1[1]:.3f}]")
    print(f"  Accuracy: {accuracy1:.3f} [{acc_ci1[0]:.3f}-{acc_ci1[1]:.3f}]")
    print(
        f"  Binary F1-Score: {f1_binary1:.3f} [{f1_binary_ci1[0]:.3f}-{f1_binary_ci1[1]:.3f}]"
    )
    print(
        f"  Cohen's Kappa: {kappa1:.3f} [{kappa_ci1[0]:.3f}-{kappa_ci1[1]:.3f}]")

    print("\n" + "-" * 80)
    print("Binary Task 2: Grades 1-2 vs Grades 3-4")
    print("-" * 80)

    def to_12_34_binary(y: int) -> int:
        return 0 if y in (1, 2) else 1

    binary_y_test_2 = np.array([to_12_34_binary(y) for y in all_y_test])
    binary_y_pred_2 = np.array([to_12_34_binary(y) for y in all_y_pred])

    cm2 = confusion_matrix(binary_y_test_2, binary_y_pred_2, labels=[0, 1])
    tn2, fp2, fn2, tp2 = cm2.ravel()

    sensitivity2 = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else 0
    specificity2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0
    accuracy2 = (tp2 + tn2) / (tp2 + tn2 + fp2 + fn2)
    kappa2 = cohen_kappa_score(binary_y_test_2, binary_y_pred_2)
    f1_binary2 = f1_score(binary_y_test_2, binary_y_pred_2, pos_label=1)

    sensitivities2 = []
    specificities2 = []
    accuracies2 = []
    kappas2 = []
    f1_binaries2 = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(
            len(binary_y_test_2), size=len(binary_y_test_2), replace=True
        )
        y_test_boot = binary_y_test_2[indices]
        y_pred_boot = binary_y_pred_2[indices]

        cm_boot = confusion_matrix(y_test_boot, y_pred_boot, labels=[0, 1])
        tn_boot, fp_boot, fn_boot, tp_boot = cm_boot.ravel()

        sensitivities2.append(
            tp_boot / (tp_boot + fn_boot) if (tp_boot +
                                              fn_boot) > 0 else np.nan
        )
        specificities2.append(
            tn_boot / (tn_boot + fp_boot) if (tn_boot +
                                              fp_boot) > 0 else np.nan
        )
        accuracies2.append(accuracy_score(y_test_boot, y_pred_boot))
        kappas2.append(cohen_kappa_score(y_test_boot, y_pred_boot))
        f1_binaries2.append(f1_score(y_test_boot, y_pred_boot, pos_label=1))

    sens_ci2 = calculate_ci_95(np.array(sensitivities2)[
                               ~np.isnan(sensitivities2)])
    spec_ci2 = calculate_ci_95(np.array(specificities2)[
                               ~np.isnan(specificities2)])
    acc_ci2 = calculate_ci_95(np.array(accuracies2)[~np.isnan(accuracies2)])
    kappa_ci2 = calculate_ci_95(np.array(kappas2)[~np.isnan(kappas2)])
    f1_binary_ci2 = calculate_ci_95(
        np.array(f1_binaries2)[~np.isnan(f1_binaries2)])

    print(f"Total samples: {len(binary_y_test_2)}")
    print(f"  Negative (Grades 1-2): {np.sum(binary_y_test_2 == 0)}")
    print(f"  Positive (Grades 3-4): {np.sum(binary_y_test_2 == 1)}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn2}, FP={fp2}")
    print(f"  FN={fn2}, TP={tp2}")
    print(f"\nMetrics with 95% CI:")
    print(
        f"  Sensitivity (Recall): {sensitivity2:.3f} [{sens_ci2[0]:.3f}-{sens_ci2[1]:.3f}]"
    )
    print(
        f"  Specificity: {specificity2:.3f} [{spec_ci2[0]:.3f}-{spec_ci2[1]:.3f}]")
    print(f"  Accuracy: {accuracy2:.3f} [{acc_ci2[0]:.3f}-{acc_ci2[1]:.3f}]")
    print(
        f"  Binary F1-Score: {f1_binary2:.3f} [{f1_binary_ci2[0]:.3f}-{f1_binary_ci2[1]:.3f}]"
    )
    print(
        f"  Cohen's Kappa: {kappa2:.3f} [{kappa_ci2[0]:.3f}-{kappa_ci2[1]:.3f}]")

    print("\n" + "-" * 80)
    print("Binary Task 3: Grades 1-1.5 vs Grades 2-4")
    print("-" * 80)

    df_full = pd.read_excel(INPUT_PATH, sheet_name=SHEET_NAME)
    df_full = preprocess_dataframe(df_full)

    all_sides = []
    for side in ["left", "right"]:
        if (
            side in results
            and "y_test" in results[side]
            and "test_indices" in results[side]
        ):
            all_sides.extend([side] * len(results[side]["y_test"]))

    pose_dists = []
    seg_dists = []
    for idx, side in zip(all_test_indices, all_sides):
        row = df_full.loc[idx]
        pose_col = f"pose_grade12_border_dist_{side}"
        seg_col = f"seg_grade12_border_dist_{side}"
        pose_val = (
            row[pose_col]
            if pose_col in df_full.columns and not pd.isna(row.get(pose_col))
            else np.nan
        )
        seg_val = (
            row[seg_col]
            if seg_col in df_full.columns and not pd.isna(row.get(seg_col))
            else np.nan
        )
        pose_dists.append(pose_val)
        seg_dists.append(seg_val)

    pose_dists = np.array(pose_dists, dtype=float)
    seg_dists = np.array(seg_dists, dtype=float)
    avg_dists = np.nanmean(np.vstack([pose_dists, seg_dists]), axis=0)

    def to_1_1p5_vs_2_4(y: int, avg_dist: float) -> int:
        if y == 1:
            return 0
        if y == 2 and avg_dist < GRADE15_BORDER_DIST_THRESHOLD:
            return 0
        return 1

    binary_y_test_3 = np.array(
        [to_1_1p5_vs_2_4(y, d) for y, d in zip(all_y_test, avg_dists)],
        dtype=int,
    )
    binary_y_pred_3 = np.array(
        [to_1_1p5_vs_2_4(y, d) for y, d in zip(all_y_pred, avg_dists)],
        dtype=int,
    )

    cm3 = confusion_matrix(binary_y_test_3, binary_y_pred_3, labels=[0, 1])
    tn3, fp3, fn3, tp3 = cm3.ravel()

    sensitivity3 = tp3 / (tp3 + fn3) if (tp3 + fn3) > 0 else 0
    specificity3 = tn3 / (tn3 + fp3) if (tn3 + fp3) > 0 else 0
    accuracy3 = (tp3 + tn3) / (tp3 + tn3 + fp3 + fn3)
    kappa3 = cohen_kappa_score(binary_y_test_3, binary_y_pred_3)
    f1_binary3 = f1_score(binary_y_test_3, binary_y_pred_3, pos_label=1)

    sensitivities3 = []
    specificities3 = []
    accuracies3 = []
    kappas3 = []
    f1_binaries3 = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(
            len(binary_y_test_3), size=len(binary_y_test_3), replace=True
        )
        y_test_boot = binary_y_test_3[indices]
        y_pred_boot = binary_y_pred_3[indices]

        cm_boot = confusion_matrix(y_test_boot, y_pred_boot, labels=[0, 1])
        tn_boot, fp_boot, fn_boot, tp_boot = cm_boot.ravel()

        sensitivities3.append(
            tp_boot / (tp_boot + fn_boot) if (tp_boot +
                                              fn_boot) > 0 else np.nan
        )
        specificities3.append(
            tn_boot / (tn_boot + fp_boot) if (tn_boot +
                                              fp_boot) > 0 else np.nan
        )
        accuracies3.append(accuracy_score(y_test_boot, y_pred_boot))
        kappas3.append(cohen_kappa_score(y_test_boot, y_pred_boot))
        f1_binaries3.append(f1_score(y_test_boot, y_pred_boot, pos_label=1))

    sens_ci3 = calculate_ci_95(np.array(sensitivities3)[
                               ~np.isnan(sensitivities3)])
    spec_ci3 = calculate_ci_95(np.array(specificities3)[
                               ~np.isnan(specificities3)])
    acc_ci3 = calculate_ci_95(np.array(accuracies3)[~np.isnan(accuracies3)])
    kappa_ci3 = calculate_ci_95(np.array(kappas3)[~np.isnan(kappas3)])
    f1_binary_ci3 = calculate_ci_95(
        np.array(f1_binaries3)[~np.isnan(f1_binaries3)])

    grade_1p5_count = sum(
        1
        for y, d in zip(all_y_test, avg_dists)
        if y in (1, 2) and not np.isnan(d) and d < GRADE15_BORDER_DIST_THRESHOLD
    )

    print(f"Total samples: {len(binary_y_test_3)}")
    print(f"  Negative (Grades 1-1.5): {np.sum(binary_y_test_3 == 0)}")
    print(f"  Positive (Grades 2-4): {np.sum(binary_y_test_3 == 1)}")
    print(f"  Grade 1.5 reclassified: {grade_1p5_count} samples")
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn3}, FP={fp3}")
    print(f"  FN={fn3}, TP={tp3}")
    print(f"\nMetrics with 95% CI:")
    print(
        f"  Sensitivity (Recall): {sensitivity3:.3f} [{sens_ci3[0]:.3f}-{sens_ci3[1]:.3f}]"
    )
    print(
        f"  Specificity: {specificity3:.3f} [{spec_ci3[0]:.3f}-{spec_ci3[1]:.3f}]")
    print(f"  Accuracy: {accuracy3:.3f} [{acc_ci3[0]:.3f}-{acc_ci3[1]:.3f}]")
    print(
        f"  Binary F1-Score: {f1_binary3:.3f} [{f1_binary_ci3[0]:.3f}-{f1_binary_ci3[1]:.3f}]"
    )
    print(
        f"  Cohen's Kappa: {kappa3:.3f} [{kappa_ci3[0]:.3f}-{kappa_ci3[1]:.3f}]")

    print("=" * 80)


def main() -> None:
    input_path = os.path.abspath(INPUT_PATH)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_dir = os.path.abspath(OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_excel(input_path, sheet_name=SHEET_NAME)
    df = preprocess_dataframe(df)

    split_distribution = analyze_split_distribution(df)

    columns = list(df.columns)
    cfg_left = build_side_config(columns, "left")
    cfg_right = build_side_config(columns, "right")

    # Flatten exclusion list
    all_excluded_ids = []
    for reason, datasets in EXCLUDE_DATASETS.items():
        all_excluded_ids.extend(datasets)

    # Identify indices in the full dataframe corresponding to excluded sample_ids
    # We assume sample_id is the column to match against the keys/values in outliers.json
    excluded_df_indices = df.index[df["sample_id"].isin(
        all_excluded_ids)].values

    # Count how many excluded IDs are actually in the test set
    test_mask = df["split"].str.lower() == "test"
    test_df = df[test_mask]

    # Identify excluded samples that are in the test set
    test_excluded_mask = test_df["sample_id"].isin(all_excluded_ids)
    test_excluded_samples = test_df[test_excluded_mask]["sample_id"].unique()

    # Map these back to the original keys/reasons
    exclusion_reason_counts = {reason: 0 for reason in EXCLUDE_DATASETS.keys()}

    for sample_id in test_excluded_samples:
        for reason, datasets in EXCLUDE_DATASETS.items():
            if sample_id in datasets:
                exclusion_reason_counts[reason] += 1
                break  # Assuming a sample ID is only in one list

    print("=" * 80)
    print("TEST SET EXCLUSION SUMMARY")
    print("=" * 80)
    print(f"Total samples in Test set: {len(test_df)}")
    print(
        f"Total excluded samples found in Test set: {len(test_excluded_samples)}")
    print("\nExcluded samples by reason (Test Set Only):")
    for reason, count in exclusion_reason_counts.items():
        if count > 0:
            print(f"  {reason}: {count}")
    print("=" * 80)

    summary: Dict[str, any] = {
        "input": input_path,
        "sheet": SHEET_NAME,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "random_state": RANDOM_STATE,
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "split_distribution": split_distribution,
        "left": {},
        "right": {},
    }

    for cfg in (cfg_left, cfg_right):
        try:
            result = train_for_side(
                df=df,
                cfg=cfg,
                n_estimators=N_ESTIMATORS,
                max_depth=MAX_DEPTH,
                random_state=RANDOM_STATE,
                excluded_indices=excluded_df_indices,
            )
            summary[cfg.side] = result
        except Exception as e:
            print(f"Error training for {cfg.side} side: {e}", file=sys.stderr)
            summary[cfg.side] = {"error": str(e)}

    # Save the complete fitted pipelines so inference uses the same imputation
    # and feature processing as training.  Each pipeline is retrained on all
    # available labelled data in train_for_side before reaching this point.
    fitted_models = {
        side: summary[side]["pipeline"]
        for side in ("left", "right")
        if "pipeline" in summary.get(side, {})
    }
    if fitted_models:
        joblib.dump(
            {
                "models": fitted_models,
                "features": {
                    side: summary[side]["features"]
                    for side in fitted_models
                },
                "random_state": RANDOM_STATE,
            },
            MODEL_OUTPUT_PATH,
        )
        print(f"Saved fitted random-forest model(s) to {MODEL_OUTPUT_PATH}")

    analyze_prediction_errors(df, summary)

    create_interactive_confusion_plot(df, summary, PLOTLY_OUTPUT_HTML)

    feature_importance_png = os.path.join(
        output_dir, "rf_ihdi_feature_importances.png")
    create_feature_importance_plot(summary, feature_importance_png)

    create_binary_confusion_plot(summary, BINARY_CONFUSION_PNG)

    print_high_level_stats(df, summary, split_distribution)

    print_binary_classification_results(summary, df)


if __name__ == "__main__":
    main()
