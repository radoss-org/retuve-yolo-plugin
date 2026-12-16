"""Compute internal MTDDH acetabular-index and component IHDI metrics with 95% CIs."""

import json
import re
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

MANUAL_DIR = Path("retuve-data/testing-manual")
POSE_DIR = Path("retuve-data/testing-pose")
SEG_DIR = Path("retuve-data/testing-seg")
CLS_DIR = Path("retuve-data/testing-cls")
SPLITS_FILE = Path("open-hip-dysplasia/mtddh_xray_2d/dataset_splits.json")
OUTLIERS_FILE = Path("open-hip-dysplasia/mtddh_xray_2d/outliers.json")

AGREEMENT_THRESHOLD_DEG = 9.0
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


def icc_a1(x, y):
    """Single-measure, two-way random-effects absolute-agreement ICC(A,1) with analytical 95% CI."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    x, y = x[mask], y[mask]
    n = len(x)
    k = 2
    Y = np.column_stack([x, y])
    grand_mean = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_total = np.sum((Y - grand_mean) ** 2)
    ss_err = ss_total - ss_rows - ss_cols

    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))

    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    alpha = 0.05
    vn = (k - 1) * (n - 1) * ((k * icc * (msc / mse) + n * (1 + (k - 1) * icc) - k * icc) ** 2)
    vd = (n - 1) * (k**2) * (icc**2) * ((msc / mse) ** 2) + ((n * (1 + (k - 1) * icc) - k * icc) ** 2)
    v = vn / vd
    f2u = stats.f.ppf(1 - alpha / 2, n - 1, v)
    f2l = stats.f.ppf(1 - alpha / 2, v, n - 1)
    ci_lo = (n * (msr - f2u * mse)) / (f2u * (k * msc + (k * n - k - n) * mse) + n * msr)
    ci_hi = (n * (f2l * msr - mse)) / (k * msc + (k * n - k - n) * mse + n * f2l * msr)
    return n, float(icc), float(ci_lo), float(ci_hi)


def _load_metrics(mdir: Path, cid: str) -> dict:
    mf = mdir / cid / "metrics.json"
    if not mf.exists():
        return {}
    d = json.loads(mf.read_text())
    out = {}
    for item in d.get("metrics", []):
        if isinstance(item, dict):
            out.update(item)
    return out


def _load_cls_grade(cid: str, side: str) -> int:
    cf = CLS_DIR / f"{cid}.json"
    if not cf.exists():
        return 4
    d = json.loads(cf.read_text())
    entry = d.get(side)
    if not isinstance(entry, dict):
        return 4
    m = re.search(r"(\d+)", str(entry.get("class_name", "")))
    return int(m.group(1)) if m else 4


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, fn) -> tuple[float, float, float]:
    point = float(fn(y_true, y_pred))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_true)
    vals = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, size=n)
        vals.append(float(fn(y_true[idx], y_pred[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    splits = json.loads(SPLITS_FILE.read_text())["splits"]
    outliers = json.loads(OUTLIERS_FILE.read_text())
    excluded = {x for ids in outliers.values() for x in ids}
    test_ids = [cid for cid in splits["test"] if cid not in excluded]
    print(f"Internal test images after exclusions: {len(test_ids)} ({2 * len(test_ids)} hips)")

    # 1. Acetabular index
    rows = []
    for cid in test_ids:
        mm = _load_metrics(MANUAL_DIR, cid)
        mp = _load_metrics(POSE_DIR, cid)
        ms = _load_metrics(SEG_DIR, cid)
        for side in ("left", "right"):
            m_ai = mm.get(f"ace_index_{side}")
            p_ai = mp.get(f"ace_index_{side}")
            s_ai = ms.get(f"ace_index_{side}")
            if m_ai is not None:
                rows.append((cid, side, float(m_ai), None if p_ai is None else float(p_ai), None if s_ai is None else float(s_ai)))

    print("\n=== Acetabular Index (Test Set) ===")
    for name, idx in [("Pose", 3), ("Seg", 4)]:
        xs = np.array([r[2] for r in rows if r[idx] is not None], dtype=float)
        ys = np.array([r[idx] for r in rows if r[idx] is not None], dtype=float)
        errs = ys - xs
        nz = (xs != 0) & (ys != 0)
        r_nz = float(np.corrcoef(xs[nz], ys[nz])[0, 1])
        n_icc, icc, lo, hi = icc_a1(xs, ys)
        print(
            f"  {name:14s}: n={len(xs)} (nz={n_icc}) MAE={np.mean(np.abs(errs)):.2f} deg, "
            f"bias={np.mean(errs):+.2f} (+/-{np.std(errs):.2f}) deg, r={r_nz:.3f}, "
            f"ICC(A,1)={icc:.3f} [{lo:.3f}-{hi:.3f}]"
        )

    valid_both = [r for r in rows if r[3] is not None and r[4] is not None and r[3] != 0 and r[4] != 0]
    kept = [r for r in valid_both if abs(r[3] - r[4]) <= AGREEMENT_THRESHOLD_DEG]
    flagged = len(rows) - len(kept)
    xs = np.array([r[2] for r in kept], dtype=float)
    ys_s = np.array([r[4] for r in kept], dtype=float)
    ys_p = np.array([r[3] for r in kept], dtype=float)
    for name, ys in [("Filtered Seg", ys_s), ("Filtered Pose", ys_p)]:
        errs = ys - xs
        n_icc, icc, lo, hi = icc_a1(xs, ys)
        print(
            f"  {name:14s} (thr<={AGREEMENT_THRESHOLD_DEG:.1f} deg, kept={len(kept)}/{len(rows)}, flagged={flagged}): "
            f"MAE={np.mean(np.abs(errs)):.2f} deg, bias={np.mean(errs):+.2f} (+/-{np.std(errs):.2f}) deg, "
            f"ICC(A,1)={icc:.3f} [{lo:.3f}-{hi:.3f}]"
        )

    # 2. Component IHDI grading (failures encoded as Grade 4)
    y_true, y_pose, y_seg, y_cls = [], [], [], []
    for cid in test_ids:
        mm = _load_metrics(MANUAL_DIR, cid)
        mp = _load_metrics(POSE_DIR, cid)
        ms = _load_metrics(SEG_DIR, cid)
        for side in ("left", "right"):
            gt = mm.get(f"ihdi_grade_{side}")
            if gt is None or gt == 0:
                continue
            y_true.append(int(round(gt)))
            pg = mp.get(f"ihdi_grade_{side}")
            sg = ms.get(f"ihdi_grade_{side}")
            y_pose.append(int(round(pg)) if pg and pg > 0 else 4)
            y_seg.append(int(round(sg)) if sg and sg > 0 else 4)
            y_cls.append(_load_cls_grade(cid, side))

    y_true = np.array(y_true)
    print(f"\n=== Component IHDI Grading (n={len(y_true)} hips, seed={BOOTSTRAP_SEED}, {BOOTSTRAP_RESAMPLES} resamples) ===")
    for name, pred in [("Pose", np.array(y_pose)), ("Seg", np.array(y_seg)), ("Cls", np.array(y_cls))]:
        acc = _bootstrap_ci(y_true, pred, accuracy_score)
        f1 = _bootstrap_ci(y_true, pred, lambda a, b: f1_score(a, b, average="macro", zero_division=0))
        kap = _bootstrap_ci(y_true, pred, cohen_kappa_score)
        print(
            f"  {name:5s}: Acc={acc[0]:.3f} [{acc[1]:.3f}-{acc[2]:.3f}]  "
            f"Macro-F1={f1[0]:.3f} [{f1[1]:.3f}-{f1[2]:.3f}]  "
            f"Kappa={kap[0]:.3f} [{kap[1]:.3f}-{kap[2]:.3f}]"
        )


if __name__ == "__main__":
    main()
