"""Train the YOLO11n-seg triangle-segmentation model used in the CMIG DDH radiograph study."""

import warnings

import torch
from ultralytics import YOLO

DATA_CONFIG = "paper/configs/seg.yaml"
BASE_MODEL = "yolo11n-seg.pt"
PROJECT_DIR = "runs"
RUN_NAME = "yolo-seg"
EPOCHS = 100
PATIENCE = 15
IMGSZ = 800
BATCH_SIZE = 16
SEED = 0
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _patch_albumentations() -> None:
    """Attach the radiograph-specific Albumentations transforms used in training."""
    try:
        import albumentations as A
        from ultralytics.data.augment import Albumentations as _Albumentations
        from ultralytics.utils import LOGGER, colorstr
    except ImportError as exc:
        warnings.warn(f"Skipping custom Albumentations patch: {exc}", RuntimeWarning)
        return

    original_init = _Albumentations.__init__

    def _xray_seg_albu_init(self, p=1.0):
        original_init(self, p)
        existing = list(self.transform.transforms) if getattr(self, "transform", None) else []
        xray_transforms = [
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.5),
            A.RandomGamma(gamma_limit=(75, 125), p=0.4),
            A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.3),
            A.GaussNoise(var_limit=(5.0, 15.0), p=0.25),
            A.MultiplicativeNoise(multiplier=(0.95, 1.05), per_channel=False, elementwise=True, p=0.25),
            A.Blur(blur_limit=3, p=0.2),
            A.Sharpen(alpha=(0.1, 0.4), lightness=(0.7, 1.3), p=0.25),
            A.ElasticTransform(alpha=15, sigma=7, alpha_affine=7, p=0.2),
            A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.15),
            A.Resize(height=IMGSZ, width=IMGSZ, always_apply=True),
        ]
        all_transforms = existing + xray_transforms
        self.contains_spatial = True
        self.transform = A.Compose(
            all_transforms,
            bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
        )
        if hasattr(self.transform, "set_random_seed"):
            self.transform.set_random_seed(torch.initial_seed())
        LOGGER.info(colorstr("albumentations: ") + "xray-seg transforms enabled")

    _Albumentations.__init__ = _xray_seg_albu_init


def main() -> None:
    _patch_albumentations()
    print(f"Training segmentation model on device={DEVICE}")
    model = YOLO(BASE_MODEL)
    model.train(
        data=DATA_CONFIG,
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        seed=SEED,
        deterministic=True,
        device=DEVICE,
        project=PROJECT_DIR,
        name=RUN_NAME,
        fliplr=0.5,
        degrees=5,
        mosaic=0,
        auto_augment=None,
        erasing=0.1,
        hsv_h=0,
        hsv_s=0,
        hsv_v=0.1,
        augment=True,
        mixup=0,
        copy_paste=0,
    )


if __name__ == "__main__":
    main()
