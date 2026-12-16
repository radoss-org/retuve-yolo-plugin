#!/usr/bin/env python3
"""Evaluate combined segmentation/pose predictions on the external dataset."""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import fisher_exact, pointbiserialr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ROOT = PROJECT_ROOT
EXCEL_FILE = ROOT / "external-dataset/data.xlsx"
RAW_ROOT = ROOT / "external-dataset/raw"
POSE_ROOT = ROOT / "retuve-data/external-testing-pose"
SEG_ROOT = ROOT / "retuve-data/external-testing-seg"
CLS_ROOT = ROOT / "retuve-data/external-testing-cls"
MODEL_FILE = ROOT / "results/rf_ihdi_models.joblib"
OUTPUT_DIR = ROOT / "results/external"
EXCEL_OUTPUT_DIR = OUTPUT_DIR / "excel"

MODEL_DISAGREEMENT_LIMIT = 9.0
GRADE15_BORDER_DIST_THRESHOLD = 8.0
BAD_RESULT_ERROR_THRESHOLD = 7.0
BLACK_THRESHOLD = 10
WHITE_THRESHOLD = 245
DISPLAY_CROP_BLACK_TRIGGER = 25.0
DISPLAY_CONTENT_THRESHOLD = 20
DISPLAY_AXIS_DENSITY = 0.06


def normalise_id(value: Any) -> str:
    """Return a file identifier without Excel's incidental numeric formatting."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open() as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def flatten_metrics(payload: Dict[str, Any]) -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}
    for item in payload.get("metrics", []):
        if isinstance(item, dict):
            flattened.update(item)
    return flattened


def grade12_border_distances(payload: Dict[str, Any]) -> tuple:
    """Calculate the Grade 1--2 border distances from Retuve landmarks.

    This is the geometry used while creating the random-forest training sheet,
    written locally so this evaluation script has no Retuve runtime dependency.
    """
    landmarks = payload.get("landmarks", {})

    def point(name: str) -> Optional[tuple]:
        value = landmarks.get(name)
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError, IndexError):
            return None

    left_outer, left_inner = point("pel_l_o"), point("pel_l_i")
    right_outer, right_inner = point("pel_r_o"), point("pel_r_i")
    left_h, right_h = point("h_point_l"), point("h_point_r")
    if any(value is None for value in (left_outer, left_inner, right_outer,
                                       right_inner, left_h, right_h)):
        return None, None

    def perpendicular_projection(a: tuple, b: tuple, p: tuple) -> tuple:
        vector = np.subtract(b, a)
        scale = np.dot(np.subtract(p, a), vector) / np.dot(vector, vector)
        return tuple(np.add(a, scale * vector))

    def intersection_distance(h_point: tuple, border_outer: tuple,
                              border_inner: tuple) -> Optional[float]:
        h_line_start, h_line_end = left_inner, right_inner
        border_start = perpendicular_projection(h_line_start, h_line_end, border_outer)
        gradient = np.subtract(h_line_end, h_line_start)
        border = np.subtract(border_outer, border_start)
        determinant = gradient[0] * -border[1] - gradient[1] * -border[0]
        if abs(determinant) < 1e-9:
            return None
        delta = np.subtract(border_start, h_point)
        t = (delta[0] * -border[1] - delta[1] * -border[0]) / determinant
        intersection = np.add(h_point, t * gradient)
        return float(np.linalg.norm(np.subtract(intersection, h_point)))

    return (
        intersection_distance(left_h, left_outer, left_inner),
        intersection_distance(right_h, right_outer, right_inner),
    )


def finite_prediction(metrics: Dict[str, Any], key: str) -> Optional[float]:
    try:
        value = float(metrics[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value != 0 else None


def combine_available_predictions(
    pose_value: Optional[float], seg_value: Optional[float]
) -> Optional[float]:
    """Average two valid predictions, or return the single available value."""
    values = [value for value in (pose_value, seg_value) if value is not None]
    return float(np.mean(values)) if values else None


def extreme_pixel_percentages(image_path: Path) -> tuple[float, float]:
    try:
        with Image.open(image_path) as image:
            pixels = np.asarray(image.convert("RGB"))
        black = float(np.all(pixels <= BLACK_THRESHOLD, axis=2).mean() * 100)
        white = float(np.all(pixels >= WHITE_THRESHOLD, axis=2).mean() * 100)
        return black, white
    except (OSError, ValueError):
        return float("nan"), float("nan")


def crop_black_border_for_display(image: Image.Image) -> Image.Image:
    """Crop broad near-black borders while retaining the main radiograph area."""
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    black_percentage = float(
        np.all(pixels <= BLACK_THRESHOLD, axis=2).mean() * 100
    )
    if black_percentage < DISPLAY_CROP_BLACK_TRIGGER:
        return rgb

    content = np.max(pixels, axis=2) > DISPLAY_CONTENT_THRESHOLD
    row_flags = content.mean(axis=1) >= DISPLAY_AXIS_DENSITY
    column_flags = content.mean(axis=0) >= DISPLAY_AXIS_DENSITY

    def longest_span(flags: np.ndarray) -> Optional[tuple[int, int]]:
        best = None
        start = None
        for index, present in enumerate(np.append(flags, False)):
            if present and start is None:
                start = index
            elif not present and start is not None:
                if best is None or index - start > best[1] - best[0]:
                    best = (start, index)
                start = None
        return best

    row_span = longest_span(row_flags)
    column_span = longest_span(column_flags)
    if row_span is None or column_span is None:
        return rgb
    top, bottom = row_span
    left, right = column_span
    if bottom - top < 0.1 * rgb.height or right - left < 0.1 * rgb.width:
        return rgb
    vertical_padding = max(3, round(0.02 * rgb.height))
    horizontal_padding = max(3, round(0.02 * rgb.width))
    crop_box = (
        max(0, left - horizontal_padding),
        max(0, top - vertical_padding),
        min(rgb.width, right + horizontal_padding),
        min(rgb.height, bottom + vertical_padding),
    )
    return rgb.crop(crop_box)


def calculate_extreme_pixel_percentages(
    raw_images: Dict[str, Path],
) -> tuple[Dict[str, float], Dict[str, float]]:
    """Decode raw images concurrently; image decoding dominates this report."""
    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(executor.map(extreme_pixel_percentages, raw_images.values()))
    black = {sample_id: value[0] for sample_id, value in zip(raw_images, values)}
    white = {sample_id: value[1] for sample_id, value in zip(raw_images, values)}
    return black, white


def classification_values(payload: Optional[Dict[str, Any]], side: str) -> tuple:
    item = payload.get(side) if payload else None
    if not isinstance(item, dict):
        return None, None
    grade = item.get("class_id")
    confidence = item.get("confidence")
    try:
        # Class IDs are zero-based while the training spreadsheet uses 1--4.
        grade = int(grade) + 1
    except (TypeError, ValueError):
        grade = None
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = None
    return grade, confidence


def majority_vote(values: list[Optional[int]]) -> Optional[int]:
    available = [value for value in values if value is not None]
    if not available:
        return None
    counts = Counter(available)
    highest_count = max(counts.values())
    # Match training's deterministic tie breaking: first available prediction wins.
    return next(value for value in available if counts[value] == highest_count)


def build_features(
    side: str,
    pose: Dict[str, Any],
    seg: Dict[str, Any],
    cls: Optional[Dict[str, Any]],
    pose_border: tuple,
    seg_border: tuple,
) -> Dict[str, Any]:
    """Build one RF row using the patient-side convention from the old evaluator."""
    opposite = "right" if side == "left" else "left"
    pose_grade = finite_prediction(pose, f"ihdi_grade_{opposite}")
    seg_grade = finite_prediction(seg, f"ihdi_grade_{opposite}")
    cls_grade, cls_confidence = classification_values(cls, opposite)
    pose_dist = pose_border[1] if side == "left" else pose_border[0]
    seg_dist = seg_border[1] if side == "left" else seg_border[0]

    return {
        f"pose_ihdi_{side}": pose_grade,
        f"seg_ihdi_{side}": seg_grade,
        f"ensemble_majority_{side}": majority_vote(
            [cls_grade, int(pose_grade) if pose_grade else None,
             int(seg_grade) if seg_grade else None]
        ),
        f"pose_ace_index_{side}": finite_prediction(pose, f"ace_index_{opposite}"),
        f"pose_wiberg_index_{side}": finite_prediction(
            pose, f"wiberg_index_{opposite}"
        ),
        f"pose_ihdi_grade_{side}": pose_grade,
        f"pose_tonnis_grade_{side}": finite_prediction(
            pose, f"tonnis_grade_{opposite}"
        ),
        f"seg_ace_index_{side}": finite_prediction(seg, f"ace_index_{opposite}"),
        f"seg_wiberg_index_{side}": finite_prediction(seg, f"wiberg_index_{opposite}"),
        f"seg_ihdi_grade_{side}": seg_grade,
        f"pose_grade12_border_dist_{side}": pose_dist,
        f"seg_grade12_border_dist_{side}": seg_dist,
        f"cls_{side}_confidence": cls_confidence,
        f"cls_{side}_grade": cls_grade,
    }


def ddh_for_side(label: Any, side: str) -> Optional[int]:
    label = str(label).strip().lower()
    if label == "no ddh":
        return 0
    if label == "bilateral ddh":
        return 1
    if label == f"{side} ddh":
        return 1
    if label in {"left ddh", "right ddh"}:
        return 0
    return None


def correlation_summary(data: pd.DataFrame, grade_column: str) -> Dict[str, Any]:
    data = data.dropna(subset=["ddh", grade_column])
    if len(data) < 3 or data["ddh"].nunique() < 2 or data[grade_column].nunique() < 2:
        return {"n_hips": int(len(data)), "spearman_r": None, "spearman_p": None,
                "point_biserial_r": None, "point_biserial_p": None}
    spearman = spearmanr(data["ddh"], data[grade_column])
    point_biserial = pointbiserialr(data["ddh"], data[grade_column])
    return {
        "n_hips": int(len(data)),
        "spearman_r": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "point_biserial_r": float(point_biserial.statistic),
        "point_biserial_p": float(point_biserial.pvalue),
    }


def ai_exclusion_summary(ledger: pd.DataFrame) -> str:
    """Summarize AI failures and disagreement exclusions over all raw images."""
    complete_errors = int(ledger["status"].str.startswith("no_valid_output").sum())
    single_model_exclusions = int(
        ledger["status"].isin(
            ["evaluated_seg_only", "evaluated_pose_only", "evaluated_mixed_availability"]
        ).sum()
    )
    disagreement_exclusions = int(
        (ledger["status"] == "excluded_model_disagreement").sum()
    )
    affected = complete_errors + single_model_exclusions + disagreement_exclusions
    total = len(ledger)
    return (
        f"AI excluded/failed on {affected}/{total} images ({affected / total:.1%}): "
        f"{disagreement_exclusions} ≥{MODEL_DISAGREEMENT_LIMIT:.0f}° disagreement "
        f"exclusions + {single_model_exclusions} single-model outputs excluded by "
        f"quality control + {complete_errors} images without any usable model result"
    )


def make_ai_figure(
    data: pd.DataFrame, mae: float, icc: float, ledger: pd.DataFrame
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for side, color in (("left", "#1f77b4"), ("right", "#ff7f0e")):
        subset = data[data["side"] == side]
        axes[0].scatter(subset["manual_ai"], subset["combined_ai"], s=18,
                        alpha=0.65, label=side.title(), color=color)
    limits = [min(data[["manual_ai", "combined_ai"]].min()) - 1,
              max(data[["manual_ai", "combined_ai"]].max()) + 1]
    axes[0].plot(limits, limits, "k--", linewidth=1, label="Identity")
    axes[0].set(xlim=limits, ylim=limits, xlabel="Manual acetabular index (°)",
                ylabel="Final AI acetabular index (°)",
                title=f"Agreement (MAE {mae:.2f}°, ICC2 {icc:.3f})")
    axes[0].legend(fontsize=16)

    mean_ai = (data["manual_ai"] + data["combined_ai"]) / 2
    difference = data["combined_ai"] - data["manual_ai"]
    bias = difference.mean()
    limits_of_agreement = 1.96 * difference.std(ddof=1)
    axes[1].scatter(mean_ai, difference, s=18, alpha=0.65, color="#2ca02c")
    axes[1].axhline(bias, color="black", linewidth=1, label=f"Bias {bias:.2f}°")
    axes[1].axhline(bias + limits_of_agreement, color="black", linestyle="--")
    axes[1].axhline(bias - limits_of_agreement, color="black", linestyle="--",
                    label="95% limits of agreement")
    axes[1].set(xlabel="Mean acetabular index (°)", ylabel="Prediction − manual (°)",
                title="Bland–Altman plot")
    axes[1].legend(fontsize=16)
    for ax in axes:
        ax.title.set_fontsize(19)
        ax.xaxis.label.set_fontsize(17)
        ax.yaxis.label.set_fontsize(17)
        ax.tick_params(axis="both", labelsize=16)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUTPUT_DIR / "acetabular_index_agreement.png", dpi=200)
    plt.close(fig)


def make_ddh_figure(
    data: pd.DataFrame, ledger: pd.DataFrame, candidate_hips: int
) -> None:
    """Compare the three requested binary DDH decision rules."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.2))
    analyses = [
        ("RF IHDI ≥2\n(original grades)", (data["rf_ihdi"] >= 2).astype(int)),
        ("RF IHDI ≥2\n(with grade 1.5)", (data["rf_ihdi_with_15"] >= 2).astype(int)),
        ("Final AI >30°", (data["combined_ai"] > 30).astype(int)),
    ]
    for index, (ax, (title, prediction)) in enumerate(zip(axes, analyses)):
        cm = confusion_matrix(data["ddh"], prediction, labels=[0, 1])
        f1 = f1_score(data["ddh"], prediction, zero_division=0)
        ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["No DDH", "DDH"]
        ).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{title}\nF1 = {f1:.3f}", pad=12, fontsize=19)
        ax.xaxis.label.set_fontsize(18)
        ax.yaxis.label.set_fontsize(18)
        ax.tick_params(axis="both", labelsize=17)
        if index > 0:
            ax.set_ylabel("")
        for annotation in ax.texts:
            annotation.set_fontsize(24)
            annotation.set_fontweight("semibold")
    fig.tight_layout(w_pad=4)
    fig.subplots_adjust(wspace=0.48)
    fig.savefig(OUTPUT_DIR / "ddh_ihdi_correlation.png", dpi=200)
    plt.close(fig)


def collect_bad_result_predictors(
    raw_images: Dict[str, Path], external: pd.DataFrame,
    black_percentages: Dict[str, float],
    white_percentages: Dict[str, float],
) -> pd.DataFrame:
    """Measure candidate image-level predictors of a ≥7° AI error."""
    records = []
    for sample_id, image_path in raw_images.items():
        if sample_id not in external.index:
            continue
        row = external.loc[sample_id]
        pose_json = read_json(POSE_ROOT / sample_id / "metrics.json")
        seg_json = read_json(SEG_ROOT / sample_id / "metrics.json")
        record = {
            "sample_id": sample_id,
            "raw_image": str(image_path),
            "seg_image": str(SEG_ROOT / sample_id / "img.jpg"),
            "pose_image": str(POSE_ROOT / sample_id / "img.jpg"),
            "black_percentage": black_percentages[sample_id],
            "white_percentage": white_percentages[sample_id],
            "sample_id_1262_prefix": int(sample_id.startswith("1262")),
            "bilateral_ddh": int(str(row["DDH"]).strip().lower() == "bilateral ddh"),
            "manual_ai_left": float(row["Lt Acetabular Index in Degrees"]),
            "manual_ai_right": float(row["Rt Acetabular Index in Degrees"]),
            "max_manual_ai": float(max(
                row["Lt Acetabular Index in Degrees"],
                row["Rt Acetabular Index in Degrees"],
            )),
        }
        record["bilateral_ddh_high_ai"] = (
            record["max_manual_ai"] if record["bilateral_ddh"] else 0.0
        )
        pose = flatten_metrics(pose_json or {})
        seg = flatten_metrics(seg_json or {})
        errors, combined_values, disagreements = [], [], []
        valid = True
        for side, manual_column in (("left", "Lt Acetabular Index in Degrees"),
                                    ("right", "Rt Acetabular Index in Degrees")):
            opposite = "right" if side == "left" else "left"
            pose_ai = finite_prediction(pose, f"ace_index_{opposite}")
            seg_ai = finite_prediction(seg, f"ace_index_{opposite}")
            manual_ai = row[manual_column]
            combined_ai = combine_available_predictions(pose_ai, seg_ai)
            if combined_ai is None or pd.isna(manual_ai):
                valid = False
                break
            errors.append(abs(combined_ai - float(manual_ai)))
            combined_values.append(combined_ai)
            if pose_ai is not None and seg_ai is not None:
                disagreements.append(abs(pose_ai - seg_ai))
        if not valid:
            record.update({"complete_prediction_error": 1, "bad_result": np.nan})
        else:
            record.update({
                "complete_prediction_error": 0,
                "max_absolute_ai_error": max(errors),
                "bad_result": int(max(errors) >= BAD_RESULT_ERROR_THRESHOLD),
                "max_model_disagreement": (
                    max(disagreements) if disagreements else np.nan
                ),
                "mean_combined_ai": float(np.mean(combined_values)),
                "combined_ai_asymmetry": abs(combined_values[0] - combined_values[1]),
            })
        records.append(record)
    return pd.DataFrame(records)


def predictor_summary(data: pd.DataFrame, predictor: str) -> Dict[str, Any]:
    valid = data.dropna(subset=[predictor, "bad_result"])
    if len(valid) < 3 or valid["bad_result"].nunique() < 2:
        return {"n_images": int(len(valid)), "point_biserial_r": None,
                "point_biserial_p": None, "spearman_r": None, "spearman_p": None}
    point_biserial = pointbiserialr(valid["bad_result"], valid[predictor])
    spearman = spearmanr(valid["bad_result"], valid[predictor])
    return {
        "n_images": int(len(valid)),
        "point_biserial_r": float(point_biserial.statistic),
        "point_biserial_p": float(point_biserial.pvalue),
        "spearman_r": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def make_predictor_reference_grid(
    data: pd.DataFrame, predictor: str, title: str
) -> None:
    """Save the nine strongest examples, prioritising images with bad results."""
    candidates = data.dropna(subset=[predictor, "bad_result"]).copy()
    bad = candidates[candidates["bad_result"] == 1]
    selected = (bad if len(bad) >= 9 else candidates).nlargest(9, predictor)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for ax, (_, record) in zip(axes.flat, selected.iterrows()):
        seg_image = Path(record["seg_image"])
        pose_image = Path(record["pose_image"])
        model_image = seg_image if seg_image.exists() else pose_image
        try:
            with Image.open(model_image) as image:
                ax.imshow(crop_black_border_for_display(image))
        except (OSError, ValueError):
            ax.text(0.5, 0.5, "Unable to load image", ha="center", va="center")
        error = record.get("max_absolute_ai_error", np.nan)
        ax.set_title(
            f"{record['sample_id']} | manual AI L={record['manual_ai_left']:.1f}°, "
            f"R={record['manual_ai_right']:.1f}°\n"
            f"{predictor}={record[predictor]:.2f}; max error={error:.2f}°; "
            f"bad={int(record['bad_result'])}",
            fontsize=8,
        )
        ax.axis("off")
    for ax in axes.flat[len(selected):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    filename = f"predictor_{predictor}_reference_grid.png"
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def show_labeled_images(ax, labeled_paths) -> None:
    """Show available labeled images side by side on one axis."""
    images = []
    labels = []
    for label, path in labeled_paths:
        try:
            with Image.open(path) as result_image:
                images.append(crop_black_border_for_display(result_image).copy())
                labels.append(label)
        except (OSError, ValueError):
            continue
    if not images:
        ax.text(0.5, 0.5, "Unable to load model images", ha="center", va="center")
        return
    common_height = min(image.height for image in images)
    resized = [
        image.resize(
            (round(image.width * common_height / image.height), common_height),
            Image.Resampling.LANCZOS,
        )
        for image in images
    ]
    pair = np.concatenate([np.asarray(image) for image in resized], axis=1)
    ax.imshow(pair)
    section_width = 1 / len(labels)
    for index, label in enumerate(labels):
        ax.text(
            (index + 0.5) * section_width, 0.98, label,
            transform=ax.transAxes, ha="center", va="top",
            color="white", fontsize=8, fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 2},
        )


def show_pose_seg_results(ax, sample_id: str) -> None:
    """Show pose and segmentation result overlays side by side on one axis."""
    show_labeled_images(ax, (
        ("POSE", POSE_ROOT / sample_id / "img.jpg"),
        ("SEG", SEG_ROOT / sample_id / "img.jpg"),
    ))


def make_bland_altman_outlier_grid(
    ai_data: pd.DataFrame,
    direction: str,
) -> None:
    """Create a 4x4 reference grid for the most extreme signed AI errors."""
    review = ai_data.copy()
    review["difference"] = review["combined_ai"] - review["manual_ai"]
    if direction == "positive":
        selected = review.nlargest(16, "difference")
        heading = "Largest positive Bland–Altman differences"
    elif direction == "negative":
        selected = review.nsmallest(16, "difference")
        heading = "Largest negative Bland–Altman differences"
    else:
        raise ValueError(f"Unknown Bland–Altman direction: {direction}")

    fig, axes = plt.subplots(4, 4, figsize=(20, 11.5))
    for ax, (_, record) in zip(axes.flat, selected.iterrows()):
        show_pose_seg_results(ax, str(record["sample_id"]))
        ax.set_title(
            f"{record['sample_id']} ({record['side']})\n"
            f"manual={record['manual_ai']:.1f}°, combined={record['combined_ai']:.1f}°\n"
            f"pose={record['pose_ai']:.1f}°, seg={record['seg_ai']:.1f}°, "
            f"diff={record['difference']:+.1f}°",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle(f"{heading} — pose and segmentation overlays", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.2, w_pad=0.5)
    fig.savefig(
        OUTPUT_DIR / f"bland_altman_{direction}_outliers_4x4.png", dpi=180
    )
    plt.close(fig)


def make_model_disagreement_reference_grid(
    predictor_data: pd.DataFrame, ledger: pd.DataFrame
) -> None:
    """Show representative modes of pose/seg AI disagreement of at least 9°."""
    cases = []
    for sample_id_value in predictor_data["sample_id"]:
        sample_id = str(sample_id_value)
        pose_json = read_json(POSE_ROOT / sample_id / "metrics.json")
        seg_json = read_json(SEG_ROOT / sample_id / "metrics.json")
        if pose_json is None or seg_json is None:
            continue
        pose = flatten_metrics(pose_json)
        seg = flatten_metrics(seg_json)
        values = {}
        valid = True
        for patient_side, model_side in (("left", "right"), ("right", "left")):
            pose_ai = finite_prediction(pose, f"ace_index_{model_side}")
            seg_ai = finite_prediction(seg, f"ace_index_{model_side}")
            if pose_ai is None or seg_ai is None:
                valid = False
                break
            values[patient_side] = {
                "pose": pose_ai,
                "seg": seg_ai,
                "signed_difference": pose_ai - seg_ai,
                "difference": abs(pose_ai - seg_ai),
            }
        if not valid:
            continue
        dominant_side = max(
            ("left", "right"), key=lambda side: values[side]["difference"]
        )
        maximum = values[dominant_side]["difference"]
        if maximum < MODEL_DISAGREEMENT_LIMIT:
            continue
        direction = (
            "pose>seg"
            if values[dominant_side]["signed_difference"] > 0
            else "seg>pose"
        )
        if maximum < 12:
            magnitude_band = "9–<12°"
        elif maximum < 20:
            magnitude_band = "12–<20°"
        else:
            magnitude_band = "≥20°"
        both_hips = all(
            values[side]["difference"] >= MODEL_DISAGREEMENT_LIMIT
            for side in ("left", "right")
        )
        if both_hips:
            signs = [
                values[side]["signed_difference"] > 0
                for side in ("left", "right")
            ]
            if all(signs):
                bilateral_mode = "both: pose>seg"
            elif not any(signs):
                bilateral_mode = "both: seg>pose"
            else:
                bilateral_mode = "both: opposite directions"
        else:
            bilateral_mode = "one hip"
        cases.append({
            "sample_id": sample_id,
            "values": values,
            "dominant_side": dominant_side,
            "direction": direction,
            "magnitude_band": magnitude_band,
            "bilateral_mode": bilateral_mode,
            "maximum": maximum,
        })

    selected = []
    selected_ids = set()

    def select_largest(candidates, reason: str) -> None:
        available = [
            case for case in candidates if case["sample_id"] not in selected_ids
        ]
        if not available:
            return
        choice = max(available, key=lambda case: case["maximum"])
        choice = {**choice, "selection_reason": reason}
        selected.append(choice)
        selected_ids.add(choice["sample_id"])

    # Twelve cells cover side × direction × magnitude. The remaining four
    # deliberately capture bilateral modes and another extreme case.
    for side in ("left", "right"):
        for direction in ("pose>seg", "seg>pose"):
            for band in ("9–<12°", "12–<20°", "≥20°"):
                select_largest(
                    [
                        case for case in cases
                        if case["dominant_side"] == side
                        and case["direction"] == direction
                        and case["magnitude_band"] == band
                    ],
                    f"{side} dominant; {direction}; {band}",
                )
    for bilateral_mode in (
        "both: pose>seg", "both: seg>pose", "both: opposite directions"
    ):
        select_largest(
            [case for case in cases if case["bilateral_mode"] == bilateral_mode],
            bilateral_mode,
        )
    while len(selected) < 16:
        before = len(selected)
        select_largest(cases, "additional extreme case")
        if len(selected) == before:
            break

    fig, axes = plt.subplots(4, 4, figsize=(20, 11.5))
    for ax, case in zip(axes.flat, selected):
        show_pose_seg_results(ax, case["sample_id"])
        left = case["values"]["left"]
        right = case["values"]["right"]
        ax.set_title(
            f"{case['sample_id']} | {case['selection_reason']}\n"
            f"Patient L: P {left['pose']:.1f}° / S {left['seg']:.1f}° "
            f"(Δ {left['signed_difference']:+.1f}°)\n"
            f"Patient R: P {right['pose']:.1f}° / S {right['seg']:.1f}° "
            f"(Δ {right['signed_difference']:+.1f}°)",
            fontsize=7.5,
        )
        ax.axis("off")
    for ax in axes.flat[len(selected):]:
        ax.axis("off")
    disagreement_count = int(
        (ledger["status"] == "excluded_model_disagreement").sum()
    )
    fig.suptitle(
        f"≥9° pose/seg disagreement exclusions: {disagreement_count}/{len(ledger)} "
        f"images ({disagreement_count / len(ledger):.1%})\n"
        "Stratified by patient side, direction, magnitude, and unilateral/bilateral mode",
        fontsize=16,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.1, w_pad=0.5)
    fig.savefig(
        OUTPUT_DIR / "pose_seg_disagreement_over_9_reference_grid_4x4.png",
        dpi=180,
    )
    plt.close(fig)


def make_complete_prediction_error_reference_grid(
    ledger: pd.DataFrame, predictor_data: pd.DataFrame
) -> None:
    """Show a proportional 4x4 sample of images without a complete AI result."""
    failures = ledger[ledger["status"].str.startswith("no_valid_output")].copy()
    metadata = predictor_data[[
        "sample_id", "black_percentage", "white_percentage"
    ]].copy()
    failures = failures.merge(metadata, on="sample_id", how="left")
    counts = failures["status"].value_counts()

    # Allocate the 16 cells proportionally using the largest-remainder method.
    exact_allocations = counts / counts.sum() * 16
    allocations = np.floor(exact_allocations).astype(int)
    remaining = 16 - int(allocations.sum())
    for status in (exact_allocations - allocations).sort_values(
        ascending=False
    ).index[:remaining]:
        allocations.loc[status] += 1

    selected_frames = []
    for status, allocation in allocations.items():
        group = failures[failures["status"] == status].sort_values(
            ["black_percentage", "white_percentage", "sample_id"]
        )
        if allocation <= 0 or group.empty:
            continue
        positions = np.linspace(0, len(group) - 1, allocation).round().astype(int)
        selected_frames.append(group.iloc[positions])
    selected = pd.concat(selected_frames, ignore_index=True)

    status_labels = {
        "no_valid_output_for_one_or_both_hips": "no usable model value",
    }
    fig, axes = plt.subplots(4, 4, figsize=(20, 11.5))
    for ax, (_, record) in zip(axes.flat, selected.iterrows()):
        sample_id = str(record["sample_id"])
        status = record["status"]
        raw_path = Path(record["raw_image"])
        labeled_paths = (
            ("RAW", raw_path),
            ("POSE", POSE_ROOT / sample_id / "img.jpg"),
            ("SEG", SEG_ROOT / sample_id / "img.jpg"),
        )
        show_labeled_images(ax, labeled_paths)
        ax.set_title(
            f"{sample_id} | {status_labels.get(status, status)}\n"
            f"black={record['black_percentage']:.1f}% | "
            f"white={record['white_percentage']:.2f}%",
            fontsize=8,
        )
        ax.axis("off")
    for ax in axes.flat[len(selected):]:
        ax.axis("off")
    status_summary = ", ".join(
        f"{status_labels.get(status, status)}={count}"
        for status, count in counts.items()
    )
    fig.suptitle(
        f"No usable AI prediction: {len(failures)}/{len(ledger)} images "
        f"({len(failures) / len(ledger):.1%})\n"
        f"Proportional 4×4 sample ({status_summary}); neither model supplied every required hip value",
        fontsize=16,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.1, w_pad=0.5)
    fig.savefig(
        OUTPUT_DIR / "complete_prediction_errors_reference_grid_4x4.png",
        dpi=180,
    )
    plt.close(fig)


def make_error_predictor_summary_figure(
    ai_data: pd.DataFrame,
    predictor_data: pd.DataFrame,
    external: pd.DataFrame,
) -> pd.DataFrame:
    """Show only factors that at least double AI or DDH error risk."""
    predictors = predictor_data[[
        "sample_id", "black_percentage", "white_percentage", "bilateral_ddh",
    ]].copy()
    spreadsheet = external[["sample_id", "DDH"]].copy().reset_index(drop=True)
    data = ai_data.merge(predictors, on="sample_id", how="left").merge(
        spreadsheet, on="sample_id", how="left"
    )
    data["abs_error"] = (data["combined_ai"] - data["manual_ai"]).abs()
    data["top30"] = 0
    data.loc[data["abs_error"].nlargest(30).index, "top30"] = 1
    data["predicted_ddh"] = (data["combined_ai"] > 30).astype(int)
    data["false_positive"] = (
        (data["ddh"] == 0) & (data["predicted_ddh"] == 1)
    ).astype(int)
    data["false_negative"] = (
        (data["ddh"] == 1) & (data["predicted_ddh"] == 0)
    ).astype(int)
    error_images = predictor_data.dropna(
        subset=["max_absolute_ai_error"]
    ).copy()
    error_images["ai_error_5deg"] = error_images[
        "max_absolute_ai_error"
    ] >= 5

    # Define all continuous factors once. This avoids optimizing separate
    # thresholds for the four outcomes.
    continuous_columns = {
        "black_percentage": ("Black", "%", 1),
        "white_percentage": ("White", "%", 2),
    }
    cutoffs = {
        column: float(error_images[column].quantile(0.75))
        for column in continuous_columns
    }

    def candidate_groups(frame: pd.DataFrame, include_hip_groups: bool):
        groups = []
        for column, (name, unit, decimals) in continuous_columns.items():
            cutoff = cutoffs[column]
            groups.append((
                f"{name} ≥{cutoff:.{decimals}f}{unit}",
                frame[column] >= cutoff,
                "upper quartile",
            ))
        identifiers = frame["sample_id"].astype(str)
        groups.extend([
            (
                "Bilateral DDH",
                frame["bilateral_ddh"].fillna(False).astype(bool),
                "yes",
            ),
            ("ID 126xxx", identifiers.str.startswith("126"), "yes"),
            ("ID 1262xxx", identifiers.str.startswith("1262"), "yes"),
        ])
        if include_hip_groups:
            groups.extend([
                ("Left hip", frame["side"] == "left", "yes"),
                ("Right hip", frame["side"] == "right", "yes"),
                (
                    "Unaffected hip in unilateral DDH",
                    (frame["ddh"] == 0)
                    & frame["DDH"].isin(["left ddh", "right ddh"]),
                    "yes",
                ),
            ])
        return groups

    def relative_risk_summary(
        frame: pd.DataFrame,
        outcome: str,
        eligible: pd.Series,
        panel: str,
        include_hip_groups: bool,
    ) -> pd.DataFrame:
        rows = []
        outcome_values = frame[outcome].astype(bool)
        eligible = eligible.fillna(False).astype(bool)
        for label, exposed, definition in candidate_groups(
            frame, include_hip_groups
        ):
            exposed = exposed.fillna(False).astype(bool)
            exposed_group = eligible & exposed
            reference_group = eligible & ~exposed
            exposed_total = int(exposed_group.sum())
            reference_total = int(reference_group.sum())
            if exposed_total == 0 or reference_total == 0:
                continue
            exposed_events = int(outcome_values[exposed_group].sum())
            reference_events = int(outcome_values[reference_group].sum())
            exposed_risk = exposed_events / exposed_total
            reference_risk = reference_events / reference_total
            relative_risk = (
                exposed_risk / reference_risk if reference_risk else np.inf
            )
            _, p_value = fisher_exact([
                [exposed_events, exposed_total - exposed_events],
                [reference_events, reference_total - reference_events],
            ])
            rows.append({
                "panel": panel,
                "predictor": label,
                "definition": definition,
                "events": exposed_events,
                "total": exposed_total,
                "risk": exposed_risk,
                "reference_events": reference_events,
                "reference_total": reference_total,
                "reference_risk": reference_risk,
                "relative_risk": relative_risk,
                "fisher_p": p_value,
                "displayed": relative_risk >= 2,
            })
        return pd.DataFrame(rows)

    panel_results = [
        relative_risk_summary(
            data, "top30", pd.Series(True, index=data.index),
            "30 largest absolute AI errors", True,
        ),
        relative_risk_summary(
            data, "false_positive", data["ddh"] == 0,
            "DDH false positives", True,
        ),
        relative_risk_summary(
            data, "false_negative", data["ddh"] == 1,
            "DDH false negatives", True,
        ),
        relative_risk_summary(
            error_images, "ai_error_5deg",
            pd.Series(True, index=error_images.index),
            "≥5° combined-AI error", False,
        ),
    ]
    all_relative_risks = pd.concat(panel_results, ignore_index=True)
    all_relative_risks.to_csv(
        EXCEL_OUTPUT_DIR / "error_predictor_relative_risk.csv", index=False
    )
    panel_results[-1].to_csv(
        EXCEL_OUTPUT_DIR / "ai_error_5deg_relative_risk.csv", index=False
    )

    negative_hips = data["ddh"] == 0
    positive_hips = data["ddh"] == 1
    panel_metadata = [
        (
            "30 largest absolute AI errors",
            f"{int(data['top30'].sum())}/{len(data)} hips",
        ),
        (
            "DDH false positives",
            f"{int(data.loc[negative_hips, 'false_positive'].sum())}/"
            f"{int(negative_hips.sum())} DDH-negative hips",
        ),
        (
            "DDH false negatives",
            f"{int(data.loc[positive_hips, 'false_negative'].sum())}/"
            f"{int(positive_hips.sum())} DDH-positive hips",
        ),
        (
            "≥5° combined-AI error on either hip",
            f"{int(error_images['ai_error_5deg'].sum())}/{len(error_images)} images",
        ),
    ]

    # A single grouped forest plot uses the available vertical space much more
    # efficiently than four equally sized panels with different row counts.
    fig, ax = plt.subplots(figsize=(13, 9))
    colors = ["#4c78a8", "#e45756", "#f2a541", "#72b7b2"]
    plotted_rows = []
    group_headers = []
    y_position = 0.0
    for group_index, (summary, (title, outcome_count)) in enumerate(zip(
        panel_results, panel_metadata
    )):
        shown = summary[
            summary["displayed"] & np.isfinite(summary["relative_risk"])
        ].sort_values("relative_risk", ascending=False)
        group_headers.append((y_position, title, outcome_count, colors[group_index]))
        y_position += 0.75
        group_start = y_position - 0.45
        for _, row in shown.iterrows():
            plotted_rows.append((y_position, row, colors[group_index]))
            y_position += 1.0
        group_end = y_position - 0.35
        if group_index % 2 == 0:
            ax.axhspan(group_start, group_end, color="#f5f5f5", zorder=0)
        y_position += 0.55

    risks = np.array([
        float(row["relative_risk"]) for _, row, _ in plotted_rows
    ])
    for position, row, color in plotted_rows:
        risk = float(row["relative_risk"])
        ax.hlines(position, 1, risk, color=color, linewidth=4, zorder=2)
        ax.scatter(risk, position, color=color, s=60, zorder=3)
        ax.annotate(
            f"RR {risk:.2f}  ({int(row['events'])}/{int(row['total'])})",
            (risk, position),
            xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=9,
        )
    for position, title, outcome_count, color in group_headers:
        ax.text(
            0.0, position,
            f"{title} — outcome: {outcome_count}",
            transform=ax.get_yaxis_transform(),
            ha="left", va="center", color=color,
            fontweight="bold", fontsize=10,
        )

    ax.axvline(2, color="black", linestyle="--", linewidth=1)
    ax.text(
        2, -0.55, "2× display threshold", ha="center", va="bottom", fontsize=8
    )
    ax.set_xscale("log")
    ax.set_xlim(0.85, risks.max() * 1.65)
    ax.set_ylim(y_position - 0.1, -0.85)
    ax.set_yticks(
        [position for position, _, _ in plotted_rows],
        [row["predictor"] for _, row, _ in plotted_rows],
    )
    ax.set_xlabel("Relative risk (log scale)")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "Factors associated with at least twice the external-dataset error risk\n"
        "Manual labels, metadata, and deterministic image properties only\n"
        "Continuous factors compare the upper quartile with the remaining 75%",
        fontsize=14,
        pad=18,
    )
    fig.subplots_adjust(left=0.31, right=0.91, top=0.84, bottom=0.09)
    fig.savefig(OUTPUT_DIR / "error_predictor_summary.png", dpi=200)
    plt.close(fig)
    return all_relative_risks


def make_coverage_figure(ledger: pd.DataFrame) -> None:
    counts = ledger["status"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(counts.index.str.replace("_", " "), counts.values, color="#4c78a8")
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Images", title="External dataset coverage (every raw image)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "prediction_coverage.png", dpi=200)
    plt.close(fig)


def make_acetabulavision_comparison_figure(
    ledger: pd.DataFrame,
    all_valid_data: pd.DataFrame,
    ai_data: pd.DataFrame,
    ddh_data: pd.DataFrame,
) -> None:
    """Summarize the descriptive comparison with AcetabulaVision in one figure."""
    published = {
        "mae": 4.75974,
        "accuracy": 0.738096,
        "precision": 0.314961,
        "recall": 0.540541,
        "f1": 0.39801,
    }

    def classification_metrics(data: pd.DataFrame) -> Dict[str, float]:
        prediction = (data["combined_ai"] > 30).astype(int)
        return {
            "accuracy": float(accuracy_score(data["ddh"], prediction)),
            "precision": float(
                precision_score(data["ddh"], prediction, zero_division=0)
            ),
            "recall": float(
                recall_score(data["ddh"], prediction, zero_division=0)
            ),
            "f1": float(f1_score(data["ddh"], prediction, zero_division=0)),
        }

    ungated = classification_metrics(all_valid_data)
    quality_controlled = classification_metrics(ddh_data)
    ungated_mae = float(
        (all_valid_data["combined_ai"] - all_valid_data["manual_ai"]).abs().mean()
    )
    quality_controlled_mae = float(
        (ai_data["combined_ai"] - ai_data["manual_ai"]).abs().mean()
    )

    labels = ["AcetabulaVision", "Ours\nall valid", "Ours\nquality-controlled"]
    colors = ["#9aa0a6", "#4c78a8", "#e45756"]
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.8), gridspec_kw={"width_ratios": [0.8, 1.55, 1.0]}
    )

    # Panel A: lower is better.
    mae_values = [published["mae"], ungated_mae, quality_controlled_mae]
    bars = axes[0].bar(labels, mae_values, color=colors, width=0.68)
    axes[0].bar_label(bars, labels=[f"{value:.2f}°" for value in mae_values],
                      padding=4, fontsize=11, fontweight="semibold")
    axes[0].set_ylim(0, max(mae_values) * 1.22)
    axes[0].set_ylabel("Mean absolute error (degrees)")
    axes[0].set_title("A  Acetabular-index error\n(lower is better)", loc="left")

    # Panel B: show every reported binary-classification measure on one scale.
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1"]
    series = [published, ungated, quality_controlled]
    x = np.arange(len(metric_keys))
    width = 0.24
    for index, (name, values, color) in enumerate(zip(labels, series, colors)):
        heights = [100 * values[key] for key in metric_keys]
        metric_bars = axes[1].bar(
            x + (index - 1) * width, heights, width,
            label=name.replace("\n", " "), color=color,
        )
        axes[1].bar_label(
            metric_bars, labels=[f"{value:.1f}" for value in heights],
            padding=3, fontsize=8, rotation=90,
        )
    axes[1].set_xticks(x, metric_labels)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Performance (%)")
    axes[1].set_title("B  DDH classification using AI >30°", loc="left")
    legend_handles, legend_labels = axes[1].get_legend_handles_labels()

    # Panel C: coverage denominators differ by analysis and are therefore explicit.
    total_images = len(ledger)
    total_hips = 2 * total_images
    coverage_labels = [
        "Published\nmethod",
        "Ours: all-valid\nAI images",
        "Ours: QC\nAI images",
        "Ours: QC\nDDH hips",
    ]
    coverage = [
        np.nan,
        100 * all_valid_data["sample_id"].nunique() / total_images,
        100 * ai_data["sample_id"].nunique() / total_images,
        100 * len(ddh_data) / total_hips,
    ]
    coverage_bars = axes[2].bar(
        coverage_labels,
        [0 if np.isnan(value) else value for value in coverage],
        color=["#d9d9d9", colors[1], colors[2], colors[2]],
        width=0.68,
    )
    for bar, value in zip(coverage_bars, coverage):
        label = "Not\nreported" if np.isnan(value) else f"{value:.1f}%"
        axes[2].annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom", fontsize=10, fontweight="semibold",
        )
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Evaluable coverage (%)")
    axes[2].set_title("C  Coverage of released AV-DDH", loc="left")

    for ax in axes:
        ax.grid(axis="y", alpha=0.2, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.title.set_fontsize(13)

    fig.suptitle(
        "Descriptive comparison with AcetabulaVision",
        fontsize=18, fontweight="semibold", y=0.99,
    )
    fig.text(
        0.5, 0.925,
        "Same dataset lineage; original partitions are unavailable, so this is not "
        "an independent head-to-head validation",
        ha="center", fontsize=11, color="#444444",
    )
    fig.legend(
        legend_handles, legend_labels, frameon=False, ncol=3,
        loc="upper center", bbox_to_anchor=(0.5, 0.895), fontsize=9,
    )
    fig.text(
        0.5, 0.015,
        "All-valid accepts a single component model when necessary. QC AI requires "
        "both models to differ by <9°; QC DDH requires agreement across the 30° threshold.",
        ha="center", fontsize=9, color="#444444",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.18, wspace=0.34)
    fig.savefig(
        OUTPUT_DIR / "acetabulavision_comparison.png", dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_one_page_summary(
    ledger: pd.DataFrame,
    all_valid_data: pd.DataFrame,
    ai_data: pd.DataFrame,
    ddh_data: pd.DataFrame,
    ddh_candidate_hips: int,
    mae: float,
    icc: float,
    correlations: Dict[str, Any],
    relative_risks: pd.DataFrame,
) -> None:
    """Write a concise narrative summary with references to report figures."""
    total_images = len(ledger)
    evaluated_images = int((ledger["status"] == "evaluated_both").sum())
    single_model_images = int(
        ledger["status"].isin(
            ["evaluated_seg_only", "evaluated_pose_only", "evaluated_mixed_availability"]
        ).sum()
    )
    disagreement_exclusions = int(
        (ledger["status"] == "excluded_model_disagreement").sum()
    )
    complete_errors = int(ledger["status"].str.startswith("no_valid_output").sum())
    missing_manual = int((ledger["status"] == "missing_manual_ai").sum())
    failure_counts = ledger["status"].value_counts()
    failure_parts = []
    for status, label in (
        (
            "no_valid_output_for_one_or_both_hips",
            "no usable pose or segmentation value for one or both hips",
        ),
    ):
        count = int(failure_counts.get(status, 0))
        if count:
            failure_parts.append(f"{count} had {label}")
    failure_breakdown = "; ".join(failure_parts)
    difference = ai_data["combined_ai"] - ai_data["manual_ai"]
    all_valid_difference = all_valid_data["combined_ai"] - all_valid_data["manual_ai"]
    all_valid_ddh_prediction = (all_valid_data["combined_ai"] > 30).astype(int)
    all_valid_ddh = {
        "accuracy": float(accuracy_score(all_valid_data["ddh"], all_valid_ddh_prediction)),
        "precision": float(precision_score(all_valid_data["ddh"], all_valid_ddh_prediction, zero_division=0)),
        "recall": float(recall_score(all_valid_data["ddh"], all_valid_ddh_prediction, zero_division=0)),
        "f1": float(f1_score(all_valid_data["ddh"], all_valid_ddh_prediction, zero_division=0)),
    }

    ddh_rules = {
        "RF IHDI grade 1 vs 2–4": (ddh_data["rf_ihdi"] >= 2).astype(int),
        "RF IHDI grades 1–1.5 vs 2–4": (
            ddh_data["rf_ihdi_with_15"] >= 2
        ).astype(int),
        "Combined AI >30°": (ddh_data["combined_ai"] > 30).astype(int),
    }
    ddh_f1 = {
        name: float(f1_score(ddh_data["ddh"], prediction, zero_division=0))
        for name, prediction in ddh_rules.items()
    }

    risk_lines = []
    displayed = relative_risks[relative_risks["displayed"]].copy()
    for panel in displayed["panel"].drop_duplicates():
        rows = displayed[displayed["panel"] == panel].sort_values(
            "relative_risk", ascending=False
        )
        factors = ", ".join(
            f"{row['predictor']} (RR {row['relative_risk']:.2f}; "
            f"{int(row['events'])}/{int(row['total'])})"
            for _, row in rows.iterrows()
        )
        risk_lines.append(f"  - {panel}: {factors}.")

    text = f"""EXTERNAL DATASET RESULTS — ONE-PAGE SUMMARY

Dataset and coverage
The external dataset contains {total_images} radiographs. A final AI value was unavailable for {complete_errors}/{total_images} images ({complete_errors / total_images:.1%}): {failure_breakdown}. A single valid model output was accepted for the ungated comparison, adding {single_model_images} images. Of all raw images, {all_valid_data['sample_id'].nunique()} had a final AI value and manual measurements ({all_valid_data['sample_id'].nunique() / total_images:.1%}). Quality control then required both models and excluded {disagreement_exclusions}/{total_images} images ({disagreement_exclusions / total_images:.1%}) because pose and segmentation differed by at least {MODEL_DISAGREEMENT_LIMIT:.0f}° on one or both hips. This left {evaluated_images} images ({len(ai_data)} hips) for quality-controlled AI agreement; {missing_manual} images lacked manual AI measurements. See prediction_coverage.png, complete_prediction_errors_reference_grid_4x4.png, and pose_seg_disagreement_over_9_reference_grid_4x4.png.

Acetabular-index agreement
Across all valid outputs, the final acetabular index (mean of pose and segmentation when both were valid, otherwise the single valid value) had MAE {all_valid_difference.abs().mean():.2f}°. After quality control required both models and <{MODEL_DISAGREEMENT_LIMIT:.0f}° disagreement, MAE was {mae:.2f}°, ICC2 {icc:.3f}, and mean prediction-minus-manual bias {difference.mean():+.2f}°. See acetabular_index_agreement.png, bland_altman_positive_outliers_4x4.png, and bland_altman_negative_outliers_4x4.png.

DDH classification
Across all valid outputs, final-AI >30° classification had accuracy {all_valid_ddh['accuracy']:.3f}, precision {all_valid_ddh['precision']:.3f}, recall {all_valid_ddh['recall']:.3f}, and F1 {all_valid_ddh['f1']:.3f}. Quality-controlled DDH did not use the {MODEL_DISAGREEMENT_LIMIT:.0f}° numerical exclusion; it required both models to lie on the same side of 30°. This retained {len(ddh_data)}/{ddh_candidate_hips} valid hips ({len(ddh_data) / ddh_candidate_hips:.1%}). F1 was {ddh_f1['RF IHDI grade 1 vs 2–4']:.3f} for RF IHDI grade 1 vs 2–4, {ddh_f1['RF IHDI grades 1–1.5 vs 2–4']:.3f} when grade 1.5 was included with grade 1, and {ddh_f1['Combined AI >30°']:.3f} for quality-controlled final AI >30°. DDH-label Spearman correlation was {correlations['rf_ihdi']['spearman_r']:.3f} for RF IHDI and {correlations['rf_ihdi_with_15']['spearman_r']:.3f} with grade 1.5. See ddh_ihdi_correlation.png.

Error-associated factors
The risk analysis shows only associations with relative risk ≥2 and uses manual labels, metadata, or deterministic image properties—not AI-output-derived predictors. Continuous image properties compare the upper quartile with the remaining 75%.
{chr(10).join(risk_lines)}
These are exploratory associations rather than validated exclusion rules. ID-prefix estimates are based on small subgroups and should be interpreted cautiously. See error_predictor_summary.png and the associated reference grids.

Overall interpretation
Accepting a single valid model output substantially improved ungated coverage. The stricter quality-controlled analyses continued to require both models, using numerical agreement for continuous measurement and threshold agreement for DDH classification.
"""
    (OUTPUT_DIR / "summary.txt").write_text(text, encoding="utf-8")


def calculate_icc2(data: pd.DataFrame) -> float:
    """Two-way random-effects, absolute-agreement, single-measure ICC."""
    ratings = data[["manual_ai", "combined_ai"]].to_numpy(dtype=float)
    n_targets, n_raters = ratings.shape
    grand_mean = ratings.mean()
    target_means = ratings.mean(axis=1)
    rater_means = ratings.mean(axis=0)
    ms_targets = (
        n_raters * np.square(target_means - grand_mean).sum() / (n_targets - 1)
    )
    ms_raters = (
        n_targets * np.square(rater_means - grand_mean).sum() / (n_raters - 1)
    )
    residuals = (
        ratings - target_means[:, None] - rater_means[None, :] + grand_mean
    )
    ms_error = np.square(residuals).sum() / (
        (n_targets - 1) * (n_raters - 1)
    )
    return float(
        (ms_targets - ms_error)
        / (
            ms_targets
            + (n_raters - 1) * ms_error
            + n_raters * (ms_raters - ms_error) / n_targets
        )
    )


def run_icc_calibration_experiment(
    ai_data: pd.DataFrame, predictor_data: pd.DataFrame
) -> Dict[str, Any]:
    """Test simple threshold-free calibration with grouped out-of-fold predictions."""
    # Calibration variants explicitly require both component-model values.
    data = ai_data.dropna(subset=["pose_ai", "seg_ai"]).merge(
        predictor_data[["sample_id", "black_percentage", "max_model_disagreement"]],
        on="sample_id",
        how="left",
    )
    opposite = data[["sample_id", "side", "combined_ai"]].copy()
    opposite["side"] = opposite["side"].map({"left": "right", "right": "left"})
    opposite = opposite.rename(columns={"combined_ai": "other_hip_ai"})
    data = data.merge(opposite, on=["sample_id", "side"], how="left")
    data["right_side"] = (data["side"] == "right").astype(int)
    target = data["manual_ai"].to_numpy()
    groups = data["sample_id"].to_numpy()
    folds = GroupKFold(n_splits=5)

    specifications = {
        "linear_pose_seg": (
            LinearRegression(), ["pose_ai", "seg_ai"]
        ),
        "robust_pose_seg": (
            HuberRegressor(max_iter=1000), ["pose_ai", "seg_ai"]
        ),
        "linear_pose_seg_other_hip": (
            LinearRegression(), ["pose_ai", "seg_ai", "other_hip_ai"]
        ),
        "linear_image_model_context": (
            make_pipeline(StandardScaler(), Ridge(alpha=10)),
            [
                "pose_ai", "seg_ai", "other_hip_ai", "black_percentage",
                "max_model_disagreement", "right_side",
            ],
        ),
    }
    prediction_table = data[["sample_id", "side", "manual_ai"]].copy()
    results: Dict[str, Any] = {
        "baseline": {
            "mae_degrees": float(
                (data["combined_ai"] - data["manual_ai"]).abs().mean()
            ),
            "icc2": calculate_icc2(data),
        }
    }
    for name, (model, feature_names) in specifications.items():
        oof_prediction = np.zeros(len(data))
        for train_idx, test_idx in folds.split(data, target, groups):
            model.fit(data.iloc[train_idx][feature_names], target[train_idx])
            oof_prediction[test_idx] = model.predict(
                data.iloc[test_idx][feature_names]
            )
        evaluated = data[["sample_id", "side", "manual_ai"]].copy()
        evaluated["combined_ai"] = oof_prediction
        results[name] = {
            "features": feature_names,
            "mae_degrees": float(np.mean(np.abs(oof_prediction - target))),
            "icc2": calculate_icc2(evaluated),
            "mean_bias_degrees": float(np.mean(oof_prediction - target)),
        }
        prediction_table[name] = oof_prediction

        if name in {"linear_pose_seg", "robust_pose_seg"}:
            model.fit(data[feature_names], target)
            results[name]["full_data_formula"] = {
                "intercept": float(model.intercept_),
                "coefficients": {
                    feature: float(coefficient)
                    for feature, coefficient in zip(feature_names, model.coef_)
                },
            }
    prediction_table.to_csv(
        EXCEL_OUTPUT_DIR / "icc_calibration_oof_predictions.csv", index=False
    )
    return results


def main() -> None:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Random-forest model not found: {MODEL_FILE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EXCEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    external = pd.read_excel(EXCEL_FILE)
    external["sample_id"] = external["File Number"].map(normalise_id)
    external = external.set_index("sample_id", drop=False)
    model_bundle = joblib.load(MODEL_FILE)

    raw_images = {
        path.stem: path for path in RAW_ROOT.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    ledger_rows = []
    ai_rows = []

    for sample_id in sorted(raw_images):
        row = external.loc[sample_id] if sample_id in external.index else None
        pose_json = read_json(POSE_ROOT / sample_id / "metrics.json")
        seg_json = read_json(SEG_ROOT / sample_id / "metrics.json")
        cls_json = read_json(CLS_ROOT / f"{sample_id}.json")
        status = "evaluated_both"
        if row is None:
            status = "missing_spreadsheet_row"
        else:
            pose = flatten_metrics(pose_json or {})
            seg = flatten_metrics(seg_json or {})
            pose_ai = [finite_prediction(pose, f"ace_index_{side}") for side in ("left", "right")]
            seg_ai = [finite_prediction(seg, f"ace_index_{side}") for side in ("left", "right")]
            if any(
                pose_value is None and seg_value is None
                for pose_value, seg_value in zip(pose_ai, seg_ai)
            ):
                status = "no_valid_output_for_one_or_both_hips"
            elif pd.isna(row["Lt Acetabular Index in Degrees"]) or pd.isna(row["Rt Acetabular Index in Degrees"]):
                status = "missing_manual_ai"
            else:
                if any(
                    abs(pose_value - seg_value) >= MODEL_DISAGREEMENT_LIMIT
                    for pose_value, seg_value in zip(pose_ai, seg_ai)
                    if pose_value is not None and seg_value is not None
                ):
                    status = "excluded_model_disagreement"
                elif all(value is not None for value in pose_ai) and all(
                    value is not None for value in seg_ai
                ):
                    status = "evaluated_both"
                elif all(value is None for value in pose_ai):
                    status = "evaluated_seg_only"
                elif all(value is None for value in seg_ai):
                    status = "evaluated_pose_only"
                else:
                    status = "evaluated_mixed_availability"
                try:
                    pose_border = grade12_border_distances(pose_json or {})
                    seg_border = grade12_border_distances(seg_json or {})
                except Exception:
                    pose_border = (None, None)
                    seg_border = (None, None)
                for side, manual_column in (("left", "Lt Acetabular Index in Degrees"),
                                            ("right", "Rt Acetabular Index in Degrees")):
                    features = build_features(side, pose, seg, cls_json, pose_border, seg_border)
                    border_distances = [
                        value for value in (
                            features[f"pose_grade12_border_dist_{side}"],
                            features[f"seg_grade12_border_dist_{side}"],
                        ) if value is not None and np.isfinite(value)
                    ]
                    average_border = (
                        float(np.mean(border_distances))
                        if border_distances else np.nan
                    )
                    pose_value = features[f"pose_ace_index_{side}"]
                    seg_value = features[f"seg_ace_index_{side}"]
                    combined_ai = combine_available_predictions(
                        pose_value, seg_value
                    )
                    prediction_source = (
                        "both" if pose_value is not None and seg_value is not None
                        else "pose" if pose_value is not None else "seg"
                    )
                    record = {
                        "sample_id": sample_id, "side": side,
                        "manual_ai": float(row[manual_column]), "combined_ai": combined_ai,
                        "pose_ai": pose_value,
                        "seg_ai": seg_value,
                        "prediction_source": prediction_source,
                        "ddh": ddh_for_side(row["DDH"], side),
                        "_features": features,
                        "_average_border": average_border,
                    }
                    ai_rows.append(record)
        ledger_rows.append({"sample_id": sample_id, "raw_image": str(raw_images[sample_id]), "status": status})

    ledger = pd.DataFrame(ledger_rows)
    # Predict each patient side in one batch.  The fitted pipeline uses n_jobs=-1,
    # so per-hip calls are needlessly slow and repeatedly create worker pools.
    for side in ("left", "right"):
        side_rows = [record for record in ai_rows if record["side"] == side]
        if not side_rows:
            continue
        feature_names = model_bundle["features"][side]
        feature_frame = pd.DataFrame([
            {name: record["_features"].get(name) for name in feature_names}
            for record in side_rows
        ])
        predictions = model_bundle["models"][side].predict(feature_frame)
        for record, prediction in zip(side_rows, predictions):
            record["rf_ihdi"] = int(prediction)
            record["rf_ihdi_with_15"] = (
                1.5 if prediction == 2 and np.isfinite(record["_average_border"])
                and record["_average_border"] < GRADE15_BORDER_DIST_THRESHOLD
                else float(prediction)
            )
            del record["_features"]
            del record["_average_border"]

    all_prediction_data = pd.DataFrame(ai_rows)
    # Quality-controlled continuous analysis requires both component models.
    evaluated_ids = set(
        ledger.loc[ledger["status"] == "evaluated_both", "sample_id"]
    )
    ai_data = all_prediction_data[
        all_prediction_data["sample_id"].isin(evaluated_ids)
    ].copy()
    both_available = (
        all_prediction_data["pose_ai"].notna()
        & all_prediction_data["seg_ai"].notna()
    )
    threshold_agreement = (
        (all_prediction_data["pose_ai"] > 30)
        == (all_prediction_data["seg_ai"] > 30)
    )
    # Quality-controlled DDH analysis also requires both models, with agreement
    # across the AcetabulaVision 30-degree decision threshold.
    ddh_gate = both_available & threshold_agreement
    ddh_data = all_prediction_data[ddh_gate].copy()
    ledger.to_csv(EXCEL_OUTPUT_DIR / "image_coverage.csv", index=False)
    ai_data.to_csv(
        EXCEL_OUTPUT_DIR / "acetabular_index_predictions.csv", index=False
    )
    ddh_data.to_csv(EXCEL_OUTPUT_DIR / "ddh_ihdi_predictions.csv", index=False)
    all_prediction_data.to_csv(
        EXCEL_OUTPUT_DIR / "all_valid_predictions.csv", index=False
    )

    icc2 = calculate_icc2(ai_data)
    mae = float((ai_data["combined_ai"] - ai_data["manual_ai"]).abs().mean())
    correlations = {
        "rf_ihdi": correlation_summary(ddh_data, "rf_ihdi"),
        "rf_ihdi_with_15": correlation_summary(ddh_data, "rf_ihdi_with_15"),
    }
    black_percentages, white_percentages = calculate_extreme_pixel_percentages(
        raw_images
    )
    predictor_data = collect_bad_result_predictors(
        raw_images, external, black_percentages, white_percentages
    )
    relative_risks = make_error_predictor_summary_figure(
        ai_data, predictor_data, external
    )
    predictor_data.to_csv(
        EXCEL_OUTPUT_DIR / "bad_result_predictors.csv", index=False
    )
    reference_grid_predictors = [
        "bilateral_ddh_high_ai",
        "black_percentage",
        "sample_id_1262_prefix",
        "max_model_disagreement",
    ]
    for predictor in reference_grid_predictors:
        make_predictor_reference_grid(
            predictor_data,
            predictor,
            f"Candidate predictor: {predictor.replace('_', ' ')}",
        )
    make_bland_altman_outlier_grid(ai_data, "positive")
    make_bland_altman_outlier_grid(ai_data, "negative")
    make_model_disagreement_reference_grid(predictor_data, ledger)
    make_complete_prediction_error_reference_grid(ledger, predictor_data)
    run_icc_calibration_experiment(ai_data, predictor_data)
    make_ai_figure(ai_data, mae, icc2, ledger)
    make_ddh_figure(ddh_data, ledger, len(all_prediction_data))
    make_coverage_figure(ledger)
    make_acetabulavision_comparison_figure(
        ledger, all_prediction_data, ai_data, ddh_data
    )
    write_one_page_summary(
        ledger,
        all_prediction_data,
        ai_data,
        ddh_data,
        len(all_prediction_data),
        mae,
        icc2,
        correlations,
        relative_risks,
    )

    print(f"Wrote external evaluation results to {OUTPUT_DIR}")
    print(f"MAE: {mae:.2f}°; ICC2: {icc2:.3f}")
    complete_errors = int(ledger["status"].str.startswith("no_valid_output").sum())
    print(f"No valid final output: {complete_errors} / {len(ledger)}")
    for name, result in correlations.items():
        print(f"{name}: Spearman r={result['spearman_r']}, p={result['spearman_p']}, n={result['n_hips']}")


if __name__ == "__main__":
    main()
