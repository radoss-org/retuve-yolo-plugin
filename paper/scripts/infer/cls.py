"""Run direct IHDI YOLO11n classification detector and save left/right JSON predictions."""

import json
from pathlib import Path

import torch
from tqdm import tqdm
from ultralytics import YOLO

import retuve_yolo_plugin

IMAGE_DIR = Path("open-hip-dysplasia/mtddh_xray_2d/data")
OUTPUT_DIR = Path("retuve-data/testing-cls")
WEIGHTS_PATH = Path(retuve_yolo_plugin.__file__).parent / "weights/v2.0/hip-yolo-xray-cls.pt"
CONF_THRESHOLD = 0.25
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main() -> None:
    model = YOLO(str(WEIGHTS_PATH)).to(DEVICE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    for fpath in tqdm(files, desc="cls-infer"):
        results = model.predict(source=str(fpath), conf=CONF_THRESHOLD, verbose=False)
        r = results[0]
        record = {
            "image_path": fpath.name,
            "num_detections": 0,
            "left": None,
            "right": None,
            "error": None,
        }
        boxes = r.boxes
        if boxes is None:
            record["error"] = "no detections"
        else:
            xywh_list = boxes.xywh.cpu().tolist()
            conf_list = [float(x) for x in boxes.conf.cpu().tolist()]
            cls_list = [int(x) for x in boxes.cls.cpu().tolist()]
            num_dets = len(xywh_list)
            record["num_detections"] = num_dets
            if num_dets == 0:
                record["error"] = "no detections"
            elif num_dets == 1:
                record["error"] = "only one detection"
            else:
                width = r.orig_shape[1] if hasattr(r, "orig_shape") else r.orig_img.shape[1]
                names = r.names if hasattr(r, "names") else {}
                best = {"left": None, "right": None}
                for xywh, conf, cls_id in zip(xywh_list, conf_list, cls_list):
                    side = "left" if xywh[0] < (width / 2.0) else "right"
                    cand = {
                        "class_id": cls_id,
                        "class_name": names.get(cls_id, str(cls_id)),
                        "confidence": conf,
                        "box_xywh": [float(v) for v in xywh],
                    }
                    if best[side] is None or conf > best[side]["confidence"]:
                        best[side] = cand
                record["left"] = best["left"]
                record["right"] = best["right"]
                missing = [s for s in ("left", "right") if best[s] is None]
                if missing:
                    record["error"] = f"missing side(s): {', '.join(missing)}"

        (OUTPUT_DIR / f"{fpath.stem}.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
