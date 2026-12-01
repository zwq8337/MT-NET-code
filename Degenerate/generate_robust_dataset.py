# -*- coding: utf-8 -*-
"""
HP-4 robustness dataset generator.
Reads the original test split and class mapping from dataset2/data.yaml.
Creates clean + synthetic-corruption test datasets with labels preserved.
"""
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import yaml

PROJECT = Path(r"D:\Ultralytics\Ultralytics_Z")
DATA_YAML = PROJECT / "dataset2" / "data.yaml"
OUT_ROOT = PROJECT / "HP4_Robustness" / "robust_datasets"
SEED = 2026

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_dataset_path(value, yaml_path: Path, dataset_root: Path):
    """Resolve a split entry using Ultralytics-style path semantics."""
    p = Path(str(value))
    if p.is_absolute():
        return p.resolve()
    return (dataset_root / p).resolve()


def get_dataset_root(cfg, yaml_path: Path):
    root_value = cfg.get("path")
    if root_value is None:
        return yaml_path.parent.resolve()
    root = Path(str(root_value))
    return root.resolve() if root.is_absolute() else (yaml_path.parent / root).resolve()


def split_entries(value):
    if isinstance(value, (str, Path)):
        return [value]
    if isinstance(value, list):
        return value
    raise TypeError(f"data.yaml 的 test 必须是字符串或路径列表，当前类型：{type(value).__name__}")


def image_and_label_roots(image_entry: Path):
    """
    Convert .../images/test (or .../images) to matching .../labels/test.
    This deliberately requires an 'images' path component instead of guessing.
    """
    parts = list(image_entry.parts)
    indexes = [i for i, part in enumerate(parts) if part.lower() == "images"]
    if not indexes:
        raise ValueError(
            f"无法从测试图片路径推导标签目录：{image_entry}\n"
            "路径中未发现名为 images 的目录。请检查 data.yaml 的 test 路径及数据集结构。"
        )
    idx = indexes[-1]
    label_parts = parts.copy()
    label_parts[idx] = "labels"
    return image_entry, Path(*label_parts)


def validate_label_file(label_path: Path, nc: int, image_path: Path):
    """Validate YOLO detection labels and class IDs before copying them."""
    text = label_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return  # An empty label file is a valid image with no objects.
    for line_no, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"标签格式错误：{label_path} 第 {line_no} 行应为 5 列 "
                f"(class x_center y_center width height)，实际 {len(fields)} 列"
            )
        try:
            class_id = int(float(fields[0]))
            coords = [float(x) for x in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"标签包含非数值内容：{label_path} 第 {line_no} 行") from exc
        if class_id < 0 or class_id >= nc:
            raise ValueError(
                f"类别 ID 越界：图片 {image_path}，标签 {label_path}，"
                f"class_id={class_id}，但 nc={nc}，合法范围为 0 到 {nc - 1}"
            )
        if any(x < 0 or x > 1 for x in coords):
            raise ValueError(
                f"归一化坐标超出 [0,1]：{label_path} 第 {line_no} 行：{coords}"
            )


def collect_pairs(cfg, yaml_path: Path):
    dataset_root = get_dataset_root(cfg, yaml_path)
    test_value = cfg.get("test")
    if test_value is None:
        raise KeyError(f"{yaml_path} 中没有 test 字段，HP-4 必须使用独立测试集。")

    pairs = []
    seen = set()
    missing_labels = []
    for raw_entry in split_entries(test_value):
        image_entry = resolve_dataset_path(raw_entry, yaml_path, dataset_root)
        image_root, label_root = image_and_label_roots(image_entry)

        if image_root.is_file():
            image_files = [image_root]
            # If test points to a single image, labels are parallel to its path.
            rel_base = image_root.parent
            label_base = label_root.parent
        elif image_root.is_dir():
            image_files = sorted(
                p for p in image_root.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
            rel_base = image_root
            label_base = label_root
        else:
            raise FileNotFoundError(f"测试图片路径不存在：{image_root}")

        if not image_files:
            raise RuntimeError(f"测试路径中没有找到图片：{image_root}")

        for img_path in image_files:
            rel = img_path.relative_to(rel_base)
            label_path = label_base / rel.with_suffix(".txt")
            key = str(img_path.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            if not label_path.is_file():
                missing_labels.append((img_path, label_path))
            pairs.append((img_path, label_path, rel))

    if missing_labels:
        sample = "\n".join(f"图片：{a}\n应有标签：{b}" for a, b in missing_labels[:8])
        raise FileNotFoundError(
            f"发现 {len(missing_labels)} 张测试图片缺少对应标签文件。"
            "脚本不会擅自把缺失标签当作负样本。\n" + sample
        )
    if not pairs:
        raise RuntimeError("测试集为空。")
    return pairs


def corrupt_image(img, mode, severity, rng):
    if mode == "clean":
        return img.copy()

    if mode == "noise":
        # Gaussian noise sigma is defined on the 0-255 pixel scale.
        noise = rng.normal(0.0, float(severity), img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if mode == "blur":
        k = int(severity)
        return cv2.GaussianBlur(img, (k, k), 0)

    if mode == "contrast":
        alpha = float(severity)
        return np.clip(127.5 + alpha * (img.astype(np.float32) - 127.5), 0, 255).astype(np.uint8)

    raise ValueError(f"未知扰动类型：{mode}")


def write_data_yaml(original_cfg, out_dir: Path):
    # Use absolute split paths and preserve the original names/nc mapping.
    cfg_out = {
        "path": str(out_dir.resolve()),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
    }
    if "names" in original_cfg:
        cfg_out["names"] = original_cfg["names"]
    if "nc" in original_cfg:
        cfg_out["nc"] = original_cfg["nc"]
    if "names" not in cfg_out and "nc" not in cfg_out:
        raise KeyError("原始 data.yaml 中既没有 names，也没有 nc，无法确认类别映射。")

    with (out_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_out, f, allow_unicode=True, sort_keys=False)


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"找不到 data.yaml：{DATA_YAML}")

    with DATA_YAML.open("r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    print("===== 原始数据集配置 =====")
    print(f"data.yaml : {DATA_YAML}")
    print(f"path      : {cfg.get('path')}")
    print(f"test      : {cfg.get('test')}")
    print(f"names     : {cfg.get('names')}")
    print(f"nc        : {cfg.get('nc')}")

    names = cfg.get("names")
    if isinstance(names, list):
        nc = len(names)
    elif isinstance(names, dict):
        nc = len(names)
    else:
        raise KeyError("原始 data.yaml 必须包含 names 列表或字典，才能检查标签类别 ID。")
    if "nc" in cfg and int(cfg["nc"]) != nc:
        raise ValueError(f"data.yaml 的 nc={cfg['nc']}，但 names 定义了 {nc} 类。")

    pairs = collect_pairs(cfg, DATA_YAML)
    for img_path, label_path, _ in pairs:
        validate_label_file(label_path, nc, img_path)
    print(f"测试图片数量：{len(pairs)}")
    print(f"测试标签数量：{len(pairs)}")

    conditions = [
        ("clean", "clean", None),
        ("noise_10", "noise", 10),
        ("noise_20", "noise", 20),
        ("noise_30", "noise", 30),
        ("blur_3", "blur", 3),
        ("blur_7", "blur", 7),
        ("contrast_08", "contrast", 0.8),
        ("contrast_06", "contrast", 0.6),
    ]

    # Each image uses the same per-image RNG stream across noise severities,
    # making the noise levels paired/reproducible. This is one fixed realization.
    for condition_name, mode, severity in conditions:
        out_dir = OUT_ROOT / condition_name
        image_out = out_dir / "images" / "test"
        label_out = out_dir / "labels" / "test"
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        print(f"\n生成：{condition_name}")
        for index, (img_path, label_path, rel) in enumerate(pairs):
            target_img = image_out / rel
            target_label = label_out / rel.with_suffix(".txt")
            target_img.parent.mkdir(parents=True, exist_ok=True)
            target_label.parent.mkdir(parents=True, exist_ok=True)

            if mode == "clean":
                shutil.copy2(img_path, target_img)
            else:
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"OpenCV 无法读取图片：{img_path}")
                rng = np.random.default_rng(SEED + index)
                result = corrupt_image(img, mode, severity, rng)
                if not cv2.imwrite(str(target_img), result):
                    raise RuntimeError(f"图片写入失败：{target_img}")

            shutil.copy2(label_path, target_label)

        write_data_yaml(cfg, out_dir)
        print(f"完成：{out_dir}（{len(pairs)} 张）")

    print("\n全部鲁棒性测试集生成完成。")
    print(f"输出根目录：{OUT_ROOT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
