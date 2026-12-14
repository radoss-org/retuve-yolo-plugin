"""Run Retuve X-ray triangle-segmentation inference and persist metrics + landmarks JSON per image."""

import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from retuve.defaults.hip_configs import default_xray
from retuve.funcs import analyse_hip_xray_2D
from retuve_yolo_plugin.xray import WEIGHTS as DEFAULT_WEIGHTS
from retuve_yolo_plugin.xray import yolo_predict_xray

IMAGE_DIR = Path("open-hip-dysplasia/mtddh_xray_2d/data")
OUTPUT_DIR = Path("retuve-data/testing-seg")
WEIGHTS_PATH = Path(DEFAULT_WEIGHTS)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
LM_KEYS = ["pel_l_o", "pel_l_i", "pel_r_o", "pel_r_i", "fem_l", "fem_r", "h_point_l", "h_point_r"]


def _convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_numpy(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _landmarks_dict(lm) -> dict:
    out = {}
    for k in LM_KEYS:
        v = getattr(lm, k, None) if lm is not None else None
        out[k] = [int(round(float(v[0]))), int(round(float(v[1])))] if v is not None else None
    return out


def main() -> None:
    logging.getLogger("retuve").setLevel(logging.ERROR)
    default_xray.device = DEVICE
    model = YOLO(str(WEIGHTS_PATH), task="segment").to(DEVICE)
    files = sorted(p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for fpath in tqdm(files, desc="seg-infer"):
        case_dir = OUTPUT_DIR / fpath.stem
        metrics_file = case_dir / "metrics.json"
        if metrics_file.exists():
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            img = Image.open(fpath).convert("RGB")
            hip, out_img, dev_metrics = analyse_hip_xray_2D(
                img,
                keyphrase=default_xray,
                modes_func=yolo_predict_xray,
                modes_func_kwargs_dict={"model": model},
            )
            if out_img is not None:
                out_img.save(case_dir / "img.jpg")
            payload = _convert_numpy(hip.json_dump(default_xray, dev_metrics))
            payload["landmarks"] = _landmarks_dict(getattr(hip, "landmarks", None))
            metrics_file.write_text(json.dumps(payload))
        except Exception as exc:
            logging.error("Failed %s: %s", fpath.name, exc)


if __name__ == "__main__":
    main()
