import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

# NEW IMPORTS FOR GRADE12 BORDER DIST
from retuve.hip_xray.classes import LandmarksXRay
from retuve.hip_xray.metrics.ihdi import _get_ihdi_lines
from retuve.utils import find_perpendicular_point, point_left_right

# Constants
MANUAL_DIR = Path(
    "retuve-data/testing-manual"
)
SEG_DIR = Path(
    "retuve-data/testing-seg"
)
POSE_DIR = Path(
    "retuve-data/testing-pose"
)
CLS_DIR = Path(
    "retuve-data/testing-cls"
)
SPLITS_FILE = Path(
    "config/dataset_splits.json"
)
OUTPUT_FILE = Path(
    "runs/ihdi_ensemble.xlsx"
)


def read_json(path: Path) -> Any:
    with path.open("r") as f:
        return json.load(f)


def extract_ihdi_from_metrics_json(
    metrics_json: Any,
) -> Tuple[Optional[int], Optional[int]]:
    try:
        metrics_list: List[Dict[str, Any]] = metrics_json.get("metrics", [])
        left: Optional[int] = None
        right: Optional[int] = None
        for item in metrics_list:
            if not isinstance(item, dict):
                continue
            if "ihdi_grade_left" in item:
                value = item["ihdi_grade_left"]
                left = int(value) if value is not None else None
            if "ihdi_grade_right" in item:
                value = item["ihdi_grade_right"]
                right = int(value) if value is not None else None
        return left, right
    except Exception:
        return None, None


def extract_metrics_map(metrics_json: Any) -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}
    try:
        metrics_list: List[Dict[str, Any]] = metrics_json.get("metrics", [])
        for item in metrics_list:
            if isinstance(item, dict):
                for k, v in item.items():
                    flattened[k] = v
    except Exception:
        pass
    return flattened


def extract_classification_from_json(
    cls_json: Any,
) -> Tuple[Optional[str], Optional[float], Optional[str], Optional[float]]:
    def _side(obj: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
        if not obj:
            return None, None
        grade_str = obj.get("class_name")
        conf = obj.get("confidence")
        if conf is not None:
            try:
                conf = float(conf)
            except Exception:
                conf = None
        return grade_str, conf

    left_obj = cls_json.get("left", {}) if isinstance(cls_json, dict) else {}
    right_obj = cls_json.get("right", {}) if isinstance(cls_json, dict) else {}
    lg, lc = _side(left_obj)
    rg, rc = _side(right_obj)
    return lg, lc, rg, rc


def parse_grade_from_text(grade_text: Optional[str]) -> Optional[int]:
    if grade_text is None:
        return None
    match = re.search(r"(\d+)", str(grade_text))
    if not match:
        return None
    try:
        grade = int(match.group(1))
        return grade
    except Exception:
        return None


def compute_majority_vote(left_values: List[Optional[int]]) -> Optional[int]:
    values = [v for v in left_values if v is not None]
    if not values:
        return None
    counter = Counter(values)
    [(most_common_value, count)] = counter.most_common(1)
    if len(counter) == 1:
        return most_common_value
    top_count = count
    num_with_top = sum(1 for v, c in counter.items() if c == top_count)
    if num_with_top == 1:
        return most_common_value
    for v in left_values:
        if v is not None:
            return v
    return None


def collect_manual(
    manual_dir: Path,
) -> Dict[str, Tuple[Optional[int], Optional[int]]]:
    results = {}
    if not manual_dir.exists():
        return results
    for sample_dir in sorted([p for p in manual_dir.iterdir() if p.is_dir()]):
        sample_id = sample_dir.name
        metrics_path = sample_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        data = read_json(metrics_path)
        left, right = extract_ihdi_from_metrics_json(data)
        results[sample_id] = (left, right)
    return results


def collect_model_dir(
    base_dir: Path,
) -> Dict[str, Tuple[Optional[int], Optional[int]]]:
    results = {}
    if not base_dir.exists():
        return results
    for sample_dir in sorted([p for p in base_dir.iterdir() if p.is_dir()]):
        sample_id = sample_dir.name
        metrics_path = sample_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        data = read_json(metrics_path)
        left, right = extract_ihdi_from_metrics_json(data)
        results[sample_id] = (left, right)
    return results


def collect_model_metrics(base_dir: Path) -> Dict[str, Dict[str, Any]]:
    results = {}
    if not base_dir.exists():
        return results
    for sample_dir in sorted([p for p in base_dir.iterdir() if p.is_dir()]):
        sample_id = sample_dir.name
        metrics_path = sample_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        data = read_json(metrics_path)
        flat = extract_metrics_map(data)
        results[sample_id] = flat
    return results


def collect_cls(
    cls_dir: Path,
) -> Dict[str, Tuple[Optional[str], Optional[float], Optional[str], Optional[float]]]:
    results = {}
    if not cls_dir.exists():
        return results
    for json_path in sorted(
        [p for p in cls_dir.iterdir() if p.is_file() and p.suffix == ".json"]
    ):
        sample_id = json_path.stem
        data = read_json(json_path)
        lg, lc, rg, rc = extract_classification_from_json(data)
        results[sample_id] = (lg, lc, rg, rc)
    return results


def read_splits(splits_file: Path) -> Tuple[Set[str], Set[str], Set[str]]:
    train_ids = set()
    val_ids = set()
    test_ids = set()
    if not splits_file.exists():
        return train_ids, val_ids, test_ids
    data = read_json(splits_file)
    splits = data.get("splits", {}) if isinstance(data, dict) else {}
    train = splits.get("train", []) if isinstance(splits, dict) else []
    val = splits.get("val", []) if isinstance(splits, dict) else []
    test = splits.get("test", []) if isinstance(splits, dict) else []
    for sid in train:
        train_ids.add(str(sid))
    for sid in val:
        val_ids.add(str(sid))
    for sid in test:
        test_ids.add(str(sid))
    return train_ids, val_ids, test_ids


# NEW: compute grade12 border distance (left and right) from a metrics.json
def calculate_gradient_intersection_distance(
    h_point, h_line_start, h_line_end, border_p1, border_p2
):
    """
    Calculates the distance from h_point to the intersection with the line segment
    (border_p1, border_p2), moving along a path defined by the gradient
    of (h_line_start, h_line_end).
    """
    if (
        h_point is None
        or h_line_start is None
        or h_line_end is None
        or border_p1 is None
        or border_p2 is None
    ):
        return None

    # 1. Vector for the gradient (H-line slope)
    grad_vx = h_line_end[0] - h_line_start[0]
    grad_vy = h_line_end[1] - h_line_start[1]

    # 2. Vector for the border line (Target line)
    border_vx = border_p2[0] - border_p1[0]
    border_vy = border_p2[1] - border_p1[1]

    # We are solving for intersection of two lines:
    # Line 1 (Projected from H): P = h_point + t * grad_v
    # Line 2 (Border):           Q = border_p1 + u * border_v
    #
    # x: h_x + t*grad_vx = b_x + u*border_vx
    # y: h_y + t*grad_vy = b_y + u*border_vy
    #
    # Rearranging for Cramer's rule:
    # t*grad_vx - u*border_vx = b_x - h_x
    # t*grad_vy - u*border_vy = b_y - h_y

    det = grad_vx * (-border_vy) - grad_vy * (-border_vx)

    # Check for parallel lines
    if abs(det) < 1e-9:
        return None

    diff_x = border_p1[0] - h_point[0]
    diff_y = border_p1[1] - h_point[1]

    # Solve for t (scalar for the gradient vector)
    # t = (diff_x * (-border_vy) - diff_y * (-border_vx)) / det
    t = (diff_x * (-border_vy) - diff_y * (-border_vx)) / det

    # The intersection point
    intersection_x = h_point[0] + t * grad_vx
    intersection_y = h_point[1] + t * grad_vy

    # Euclidean distance between h_point and intersection
    distance = math.sqrt(
        (intersection_x - h_point[0]) ** 2 + (intersection_y - h_point[1]) ** 2
    )

    return distance


def compute_grade12_border_distances(
    metrics_json,
):
    if not isinstance(metrics_json, dict):
        return None, None

    landmarks_json = metrics_json.get("landmarks", {})
    if not isinstance(landmarks_json, dict):
        return None, None

    def _to_tuple(name: str):
        value = landmarks_json.get(name)
        if value is None:
            return None
        try:
            return float(value[0]), float(value[1])
        except Exception:
            return None

    # Build landmarks object
    landmarks = LandmarksXRay(
        pel_l_o=_to_tuple("pel_l_o"),
        pel_l_i=_to_tuple("pel_l_i"),
        pel_r_o=_to_tuple("pel_r_o"),
        pel_r_i=_to_tuple("pel_r_i"),
        fem_l=_to_tuple("fem_l"),
        fem_r=_to_tuple("fem_r"),
        h_point_l=_to_tuple("h_point_l"),
        h_point_r=_to_tuple("h_point_r"),
    )

    # If essential landmarks are missing, return None
    if (
        landmarks.pel_l_i is None
        or landmarks.pel_r_i is None
        or landmarks.pel_l_o is None
        or landmarks.pel_r_o is None
        or landmarks.h_point_l is None
        or landmarks.h_point_r is None
    ):
        return None, None

    # Horizontal line between inner pelvic landmarks
    h_line = (landmarks.pel_l_i, landmarks.pel_r_i)

    # LEFT SIDE
    try:
        _get_ihdi_lines(landmarks.pel_l_o, landmarks.pel_l_i, *h_line, 135)
        p_line_intercept_l = find_perpendicular_point(
            h_line[0], h_line[1], landmarks.pel_l_o
        )
        # Calculate distance from H-point along H-line gradient to the border line
        grade12_border_dist_left = calculate_gradient_intersection_distance(
            h_point=landmarks.h_point_l,
            h_line_start=h_line[0],
            h_line_end=h_line[1],
            border_p1=p_line_intercept_l,
            border_p2=landmarks.pel_l_o,
        )
    except Exception as e:
        print(f"Left side error: {e}")
        grade12_border_dist_left = None

    # RIGHT SIDE
    try:
        _get_ihdi_lines(landmarks.pel_r_o, landmarks.pel_r_i, *h_line, 135)
        p_line_intercept_r = find_perpendicular_point(
            h_line[0], h_line[1], landmarks.pel_r_o
        )
        # Calculate distance from H-point along H-line gradient to the border line
        grade12_border_dist_right = calculate_gradient_intersection_distance(
            h_point=landmarks.h_point_r,
            h_line_start=h_line[0],
            h_line_end=h_line[1],
            border_p1=p_line_intercept_r,
            border_p2=landmarks.pel_r_o,
        )
    except Exception as e:
        print(f"Right side error: {e}")
        grade12_border_dist_right = None

    return round(grade12_border_dist_left, 2), round(grade12_border_dist_right, 2)


def main() -> None:
    manual = collect_manual(MANUAL_DIR)
    seg = collect_model_dir(SEG_DIR)
    pose = collect_model_dir(POSE_DIR)
    seg_metrics = collect_model_metrics(SEG_DIR)
    pose_metrics = collect_model_metrics(POSE_DIR)
    cls = collect_cls(CLS_DIR)
    train_ids, val_ids, test_ids = read_splits(SPLITS_FILE)

    sample_ids = sorted(
        set().union(
            manual.keys(),
            seg.keys(),
            pose.keys(),
            cls.keys(),
            seg_metrics.keys(),
            pose_metrics.keys(),
        )
    )

    # Track samples not in train, val, or test splits
    uncategorized_samples = []
    # Track samples not in manual but also uncategorized
    non_manual_uncategorized = []

    rows = []
    for sid in sample_ids:
        split = None
        if sid in train_ids:
            split = "train"
        elif sid in val_ids:
            split = "val"
        elif sid in test_ids:
            split = "test"
        else:
            # Track uncategorized samples
            uncategorized_samples.append(sid)
            # Check if this sample is in manual
            if sid in manual:
                # This is an error condition - manual sample not in splits
                non_manual_uncategorized.append(sid)
                continue
            else:
                # Not in manual and not in splits - skip without error
                continue

        real_l, real_r = manual.get(sid, (None, None))
        pose_l, pose_r = pose.get(sid, (None, None))
        seg_l, seg_r = seg.get(sid, (None, None))
        cls_l_grade_text, cls_l_conf, cls_r_grade_text, cls_r_conf = cls.get(
            sid, (None, None, None, None)
        )

        cls_l_grade_num = parse_grade_from_text(cls_l_grade_text)
        cls_r_grade_num = parse_grade_from_text(cls_r_grade_text)

        ens_left = compute_majority_vote([cls_l_grade_num, pose_l, seg_l])
        ens_right = compute_majority_vote([cls_r_grade_num, pose_r, seg_r])

        # Load raw metrics.json for grade12 border distances
        pose_json_path = POSE_DIR / sid / "metrics.json"
        seg_json_path = SEG_DIR / sid / "metrics.json"
        pose_json = read_json(pose_json_path) if pose_json_path.exists() else None
        seg_json = read_json(seg_json_path) if seg_json_path.exists() else None

        pose_grade12_left, pose_grade12_right = (
            compute_grade12_border_distances(pose_json)
            if pose_json is not None
            else (None, None)
        )
        seg_grade12_left, seg_grade12_right = (
            compute_grade12_border_distances(seg_json)
            if seg_json is not None
            else (None, None)
        )

        row = {
            "sample_id": sid,
            "split": split,
            "real_ihdi_left": real_l,
            "real_ihdi_right": real_r,
            "pose_ihdi_left": pose_l,
            "pose_ihdi_right": pose_r,
            "seg_ihdi_left": seg_l,
            "seg_ihdi_right": seg_r,
            "cls_left_grade": cls_l_grade_text,
            "cls_left_confidence": cls_l_conf,
            "cls_right_grade": cls_r_grade_text,
            "cls_right_confidence": cls_r_conf,
            "ensemble_majority_left": ens_left,
            "ensemble_majority_right": ens_right,
            # NEW: grade 1–2 border distances
            "pose_grade12_border_dist_left": pose_grade12_left,
            "pose_grade12_border_dist_right": pose_grade12_right,
            "seg_grade12_border_dist_left": seg_grade12_left,
            "seg_grade12_border_dist_right": seg_grade12_right,
        }

        for k, v in pose_metrics.get(sid, {}).items():
            row[f"pose_{k}"] = v
        for k, v in seg_metrics.get(sid, {}).items():
            if not k.lower().startswith("tonnis"):
                row[f"seg_{k}"] = v

        rows.append(row)

    # Raise error if there are manual samples not in train, val, or test splits
    if non_manual_uncategorized:
        print(
            f"Error: Found {len(non_manual_uncategorized)} manual samples not in train, val, or test splits:",
            file=sys.stderr,
        )
        for sid in non_manual_uncategorized[:10]:
            print(f"  - {sid}", file=sys.stderr)
        if len(non_manual_uncategorized) > 10:
            print(
                f"  ... and {len(non_manual_uncategorized) - 10} more",
                file=sys.stderr,
            )
        print(
            f"\nPlease update your splits file to include these manual samples.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.DataFrame(rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    preferred_order = [
        "sample_id",
        "split",
        "real_ihdi_left",
        "real_ihdi_right",
        "pose_ihdi_left",
        "pose_ihdi_right",
        "seg_ihdi_left",
        "seg_ihdi_right",
        "cls_left_grade",
        "cls_left_confidence",
        "cls_right_grade",
        "cls_right_confidence",
        "ensemble_majority_left",
        "ensemble_majority_right",
        # NEW: grade 1–2 border distances (replacing old landmark dists)
        "pose_grade12_border_dist_left",
        "pose_grade12_border_dist_right",
        "seg_grade12_border_dist_left",
        "seg_grade12_border_dist_right",
    ]

    ordered_cols = [c for c in preferred_order if c in df.columns] + [
        c for c in df.columns if c not in preferred_order
    ]

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        df[ordered_cols].to_excel(writer, index=False, sheet_name="results")

    print(f"Wrote Excel with {len(df)} rows to: {OUTPUT_FILE}")

    # Report non-manual samples that were skipped
    non_manual_skipped = [sid for sid in uncategorized_samples if sid not in manual]
    if non_manual_skipped:
        print(
            f"\nSkipped {len(non_manual_skipped)} non-manual samples not in train, val, or test splits:"
        )
        for sid in non_manual_skipped[:10]:
            print(f"  - {sid}")
        if len(non_manual_skipped) > 10:
            print(f"  ... and {len(non_manual_skipped) - 10} more")


if __name__ == "__main__":
    main()
