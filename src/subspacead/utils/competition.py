from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score


def _to_path(value) -> Path:
    return value if isinstance(value, Path) else Path(value)


def save_raw_anomaly_map(
    dataset_root,
    outdir,
    image_path,
    anomaly_map: np.ndarray,
) -> Path:
    dataset_root = _to_path(dataset_root)
    outdir = _to_path(outdir)
    image_path = _to_path(image_path)

    try:
        relative_path = image_path.relative_to(dataset_root)
    except ValueError:
        relative_path = Path(*image_path.parts[-4:])

    save_path = (outdir / "raw_anomaly_maps" / relative_path).with_suffix(".npy")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, np.asarray(anomaly_map, dtype=np.float32))
    return save_path


def _load_mask(mask_path: Path, target_size: tuple[int, int]) -> np.ndarray:
    mask = Image.open(mask_path).convert("L")
    mask = mask.resize(target_size, resample=Image.Resampling.NEAREST)
    return (np.asarray(mask) > 0).astype(np.uint8)


def _load_map(map_path: Path, target_size: tuple[int, int]) -> np.ndarray:
    arr = np.load(map_path)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D map in {map_path}, got shape {arr.shape}")
    resized = cv2.resize(arr, target_size, interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32)


def _collect_saved_maps(maps_root, class_names, split_name="test"):
    maps_root = _to_path(maps_root)
    for class_name in class_names:
        class_root = maps_root / class_name / split_name
        if not class_root.exists():
            continue
        for map_path in sorted(class_root.rglob("*.npy")):
            if map_path.is_file():
                yield class_name, map_path


def _class_quantile_stats(values: np.ndarray, q_low=0.01, q_high=0.995) -> dict:
    if values.size == 0:
        return {"q_low": 0.0, "q_high": 1.0}
    return {
        "q_low": float(np.quantile(values, q_low)),
        "q_high": float(np.quantile(values, q_high)),
    }


def _normalize_map(arr: np.ndarray, stats: dict, mode: str) -> np.ndarray:
    eps = 1e-8
    arr = np.asarray(arr, dtype=np.float32)
    if mode == "raw_clip":
        return np.clip(arr, 0.0, 1.0)
    if mode == "per_image_minmax":
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        return np.clip((arr - lo) / (hi - lo + eps), 0.0, 1.0)
    if mode in {"class_quantile", "global_quantile"}:
        lo = float(stats["q_low"])
        hi = float(stats["q_high"])
        return np.clip((arr - lo) / (hi - lo + eps), 0.0, 1.0)
    raise ValueError(f"Unknown normalization_mode: {mode}")


def compute_pixel_ap_from_saved_maps(
    data_root,
    maps_root,
    class_names,
    target_size=(224, 224),
    normalization_mode="class_quantile",
):
    data_root = _to_path(data_root)
    maps_root = _to_path(maps_root)
    target_size = tuple(target_size)

    class_name_list = list(class_names)
    rows = []
    per_class_cache = {}

    for class_name in class_name_list:
        class_map_paths = list(_collect_saved_maps(maps_root, [class_name], split_name="test"))
        if not class_map_paths:
            continue

        class_y_true = []
        class_y_score = []
        class_image_count = 0

        for _, map_path in class_map_paths:
            class_image_count += 1
            rel_parts = map_path.relative_to(maps_root / class_name / "test").parts
            split_folder = rel_parts[0] if rel_parts else "good"
            image_stem = map_path.stem
            score_map = _load_map(map_path, target_size)

            if split_folder == "good":
                mask = np.zeros(target_size[::-1], dtype=np.uint8)
            else:
                mask_path = data_root / class_name / "ground_truth" / split_folder / f"{image_stem}_mask.png"
                if not mask_path.exists():
                    raise FileNotFoundError(f"Missing mask for {map_path}: {mask_path}")
                mask = _load_mask(mask_path, target_size)

            class_y_true.append(mask.ravel())
            class_y_score.append(score_map.ravel())

        if normalization_mode == "global_quantile":
            per_class_cache[class_name] = {
                "maps": class_y_score,
                "labels": class_y_true,
                "count": class_image_count,
            }
        else:
            valid_scores = np.concatenate(class_y_score)
            per_class_cache[class_name] = {
                "stats": _class_quantile_stats(valid_scores),
                "maps": class_y_score,
                "labels": class_y_true,
                "count": class_image_count,
            }

    if normalization_mode == "global_quantile":
        all_scores = []
        for payload in per_class_cache.values():
            all_scores.extend(payload["maps"])
        stats = _class_quantile_stats(np.concatenate(all_scores)) if all_scores else {"q_low": 0.0, "q_high": 1.0}
        for class_name, payload in per_class_cache.items():
            payload["stats"] = stats

    for class_name, payload in per_class_cache.items():
        y_true = np.concatenate(payload["labels"]).astype(np.uint8)
        y_score = np.concatenate(payload["maps"]).astype(np.float32)
        y_score_norm = _normalize_map(y_score, payload["stats"], normalization_mode)

        ap = average_precision_score(y_true, y_score_norm) if y_true.any() else 0.0
        auroc = roc_auc_score(y_true, y_score_norm) if (y_true.min() != y_true.max()) else np.nan
        rows.append(
            {
                "Class": class_name,
                "Pixel AP": float(ap),
                "Pixel AUROC": float(auroc) if np.isfinite(auroc) else np.nan,
                "Positive Pixel Ratio": float(y_true.mean()) if y_true.size else 0.0,
                "Num Images": int(payload["count"]),
                "Num Positive Pixels": int(y_true.sum()),
                "q_low": float(payload["stats"]["q_low"]),
                "q_high": float(payload["stats"]["q_high"]),
                "normalization_mode": normalization_mode,
            }
        )

    if rows:
        overall_true = np.concatenate([np.concatenate(v["labels"]) for v in per_class_cache.values()]).astype(np.uint8)
        overall_score = np.concatenate([np.concatenate(v["maps"]) for v in per_class_cache.values()]).astype(np.float32)
        if normalization_mode == "global_quantile":
            overall_stats = next(iter(per_class_cache.values()))["stats"]
            overall_norm = _normalize_map(overall_score, overall_stats, normalization_mode)
        else:
            overall_norm_parts = []
            for class_name, payload in per_class_cache.items():
                class_score = np.concatenate(payload["maps"]).astype(np.float32)
                overall_norm_parts.append(_normalize_map(class_score, payload["stats"], normalization_mode))
            overall_norm = np.concatenate(overall_norm_parts)

        overall_ap = average_precision_score(overall_true, overall_norm) if overall_true.any() else 0.0
        overall_auroc = roc_auc_score(overall_true, overall_norm) if (overall_true.min() != overall_true.max()) else np.nan
        rows.append(
            {
                "Class": "OVERALL",
                "Pixel AP": float(overall_ap),
                "Pixel AUROC": float(overall_auroc) if np.isfinite(overall_auroc) else np.nan,
                "Positive Pixel Ratio": float(overall_true.mean()) if overall_true.size else 0.0,
                "Num Images": int(sum(v["count"] for v in per_class_cache.values())),
                "Num Positive Pixels": int(overall_true.sum()),
                "q_low": np.nan,
                "q_high": np.nan,
                "normalization_mode": normalization_mode,
            }
        )

    return pd.DataFrame(rows)


def float_matrix_to_q8rle(x: np.ndarray) -> str:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {x.shape}")
    h, w = x.shape
    q = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)
    flat = q.T.reshape(-1)

    parts = ["q8rle", str(h), str(w)]
    if flat.size == 0:
        return " ".join(parts)

    start = 0
    current = int(flat[0])
    for idx in range(1, flat.size):
        value = int(flat[idx])
        if value != current:
            parts.extend([str(current), str(idx - start)])
            start = idx
            current = value
    parts.extend([str(current), str(flat.size - start)])
    return " ".join(parts)


def q8rle_to_float_matrix(s: str) -> np.ndarray:
    tokens = s.split()
    if len(tokens) < 3 or tokens[0] != "q8rle":
        raise ValueError("Invalid q8rle string")
    h = int(tokens[1])
    w = int(tokens[2])
    values = list(map(int, tokens[3:]))
    if len(values) % 2 != 0:
        raise ValueError("Malformed q8rle payload")

    flat = []
    for value, run_len in zip(values[0::2], values[1::2]):
        flat.extend([value] * run_len)
    arr = np.asarray(flat, dtype=np.uint8)
    if arr.size != h * w:
        raise ValueError(f"Decoded size mismatch: expected {h * w}, got {arr.size}")
    return (arr.reshape((w, h)).T.astype(np.float32)) / 255.0


def validate_q8rle_roundtrip():
    sample = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    encoded = float_matrix_to_q8rle(sample)
    decoded = q8rle_to_float_matrix(encoded)
    if decoded.shape != sample.shape:
        raise AssertionError(f"roundtrip shape mismatch: {decoded.shape}")
    if decoded.min() < 0.0 or decoded.max() > 1.0:
        raise AssertionError("roundtrip values out of range")
    return True


def create_submission_from_saved_maps(
    leaderboard_root,
    maps_root,
    output_csv,
    class_norm_stats,
    normalization_mode="class_quantile",
):
    leaderboard_root = _to_path(leaderboard_root)
    maps_root = _to_path(maps_root)
    output_csv = _to_path(output_csv)

    if isinstance(class_norm_stats, pd.DataFrame):
        stats_lookup = {
            row["Class"]: {"q_low": row["q_low"], "q_high": row["q_high"]}
            for _, row in class_norm_stats.iterrows()
            if row["Class"] != "OVERALL"
        }
    else:
        stats_lookup = class_norm_stats

    rows = []
    image_paths = []
    for class_dir in sorted([p for p in leaderboard_root.iterdir() if p.is_dir()]):
        test_dir = class_dir / "test" / "good"
        if test_dir.exists():
            image_paths.extend(sorted(test_dir.glob("*.png")))
            image_paths.extend(sorted(test_dir.glob("*.jpg")))
            image_paths.extend(sorted(test_dir.glob("*.jpeg")))
            image_paths.extend(sorted(test_dir.glob("*.bmp")))

    expected_ids = {p.stem for p in image_paths}

    for map_path in sorted(maps_root.rglob("*.npy")):
        rel = map_path.relative_to(maps_root)
        parts = rel.parts
        if len(parts) < 4:
            continue
        class_name = parts[0]
        stats = stats_lookup.get(class_name)
        if stats is None:
            raise KeyError(f"Missing normalization stats for {class_name}")
        raw_map = _load_map(map_path, (224, 224))
        norm_map = _normalize_map(raw_map, stats, normalization_mode)
        encoded = float_matrix_to_q8rle(norm_map)
        image_id = map_path.stem
        rows.append({"ID": image_id, "Label": encoded})

    submission = pd.DataFrame(rows)
    if submission.empty:
        raise ValueError("No submission rows were created")
    if list(submission.columns) != ["ID", "Label"]:
        raise ValueError("submission.csv must have columns ID and Label")
    if submission["ID"].duplicated().any():
        raise ValueError("Duplicate IDs found in submission.csv")
    submission_ids = set(submission["ID"])
    if expected_ids:
        if len(submission_ids) != len(expected_ids):
            raise ValueError(
                f"Submission row count mismatch: expected {len(expected_ids)}, got {len(submission_ids)}"
            )
        missing_ids = expected_ids - submission_ids
        extra_ids = submission_ids - expected_ids
        if missing_ids:
            raise ValueError(f"Missing IDs in submission.csv: {sorted(missing_ids)[:5]}")
        if extra_ids:
            raise ValueError(f"Unexpected IDs in submission.csv: {sorted(extra_ids)[:5]}")
    for label in submission["Label"]:
        decoded = q8rle_to_float_matrix(label)
        if decoded.shape != (224, 224):
            raise ValueError(f"Invalid decoded shape: {decoded.shape}")
        if decoded.min() < 0.0 or decoded.max() > 1.0:
            raise ValueError("Decoded values out of range [0, 1]")

    submission.to_csv(output_csv, index=False)
    return submission