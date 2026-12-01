# -*- coding: utf-8 -*-
"""
HP-4 robustness evaluation.
Evaluates YOLO26n and MT-NET best.pt on the same generated test datasets.
"""
from pathlib import Path
import csv
import sys
import yaml

from ultralytics import YOLO

PROJECT = Path(r"D:\Ultralytics\Ultralytics_Z")
ROBUST_ROOT = PROJECT / "HP4_Robustness" / "robust_datasets"
RESULT_ROOT = PROJECT / "HP4_Robustness" / "results"

MODELS = {
    "YOLO26n": PROJECT / "runs" / "detect" / "train" / "exp" / "weights" / "best.pt",
    "MT-NET": PROJECT / "runs" / "detect" / "train" / "exp5" / "weights" / "best.pt",
}

CONDITIONS = [
    "clean",
    "noise_10", "noise_20", "noise_30",
    "blur_3", "blur_7",
    "contrast_08", "contrast_06",
]

# Validation settings. conf=0.001 is commonly used for AP calculation.
VAL_ARGS = {
    "imgsz": 640,
    "batch": 4,
    "conf": 0.001,
    "iou": 0.7,
    "max_det": 300,
    "device": 0,
    "workers": 4,
    "plots": False,
    "save_json": False,
    "verbose": False,
}


def validate_dataset_yaml(data_yaml: Path):
    if not data_yaml.is_file():
        raise FileNotFoundError(f"数据集 YAML 不存在：{data_yaml}")
    with data_yaml.open("r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"YAML 内容不是字典：{data_yaml}")
    if "test" not in cfg:
        raise KeyError(f"{data_yaml} 缺少 test 字段")
    if "names" not in cfg:
        raise KeyError(f"{data_yaml} 缺少 names 字段，无法核对类别映射")

    names = cfg["names"]
    if isinstance(names, list):
        nc = len(names)
        normalized = {i: str(v) for i, v in enumerate(names)}
    elif isinstance(names, dict):
        normalized = {int(k): str(v) for k, v in names.items()}
        nc = len(normalized)
    else:
        raise TypeError(f"不支持的 names 格式：{type(names).__name__}")

    if "nc" in cfg and int(cfg["nc"]) != nc:
        raise ValueError(f"{data_yaml} 中 nc={cfg['nc']}，但 names 有 {nc} 类")
    if sorted(normalized) != list(range(nc)):
        raise ValueError(f"类别 ID 必须连续从 0 开始，当前 names={normalized}")
    return normalized


def get_metric(metrics, candidates):
    """Read metrics across common Ultralytics result object variants."""
    for obj in (metrics, getattr(metrics, "box", None)):
        if obj is None:
            continue
        for name in candidates:
            value = getattr(obj, name, None)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
    return None


def main():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

    for model_name, weights in MODELS.items():
        if not weights.is_file():
            raise FileNotFoundError(f"{model_name} 权重不存在：{weights}")

    available = [c for c in CONDITIONS if (ROBUST_ROOT / c / "data.yaml").is_file()]
    missing = [c for c in CONDITIONS if c not in available]
    if missing:
        raise FileNotFoundError(
            "以下鲁棒性数据集尚未生成或缺少 data.yaml："
            + ", ".join(missing)
            + f"\n请先运行 generate_robust_dataset.py。根目录：{ROBUST_ROOT}"
        )

    # Check all generated YAML files use identical category ID -> name mapping.
    reference_names = validate_dataset_yaml(ROBUST_ROOT / "clean" / "data.yaml")
    for condition in available:
        names = validate_dataset_yaml(ROBUST_ROOT / condition / "data.yaml")
        if names != reference_names:
            raise ValueError(f"{condition} 的类别映射与 clean 不一致：{names} vs {reference_names}")

    print("类别映射检查通过：")
    for class_id, class_name in reference_names.items():
        print(f"  {class_id}: {class_name}")

    output_csv = RESULT_ROOT / "robustness_metrics.csv"
    rows = []

    for model_name, weights in MODELS.items():
        print(f"\n========== 模型：{model_name} ==========")
        model = YOLO(str(weights))

        # Verify checkpoint class names against the dataset mapping when available.
        checkpoint_names = getattr(model, "names", None)
        if isinstance(checkpoint_names, dict):
            checkpoint_names = {int(k): str(v) for k, v in checkpoint_names.items()}
        elif isinstance(checkpoint_names, list):
            checkpoint_names = {i: str(v) for i, v in enumerate(checkpoint_names)}
        if checkpoint_names is not None and checkpoint_names != reference_names:
            raise ValueError(
                f"{model_name} 权重中的类别映射与数据集不一致："
                f"权重={checkpoint_names}，数据集={reference_names}。"
                "请先确认训练时的类别顺序，不能直接进行模型对比。"
            )

        for condition in CONDITIONS:
            data_yaml = ROBUST_ROOT / condition / "data.yaml"
            run_name = f"{model_name}_{condition}"
            print(f"\n验证：{run_name}")

            metrics = model.val(
                data=str(data_yaml),
                split="test",
                project=str(RESULT_ROOT / "val_runs"),
                name=run_name,
                exist_ok=True,
                **VAL_ARGS,
            )

            precision = get_metric(metrics, ("mp", "precision"))
            recall = get_metric(metrics, ("mr", "recall"))
            map50 = get_metric(metrics, ("map50",))
            map5095 = get_metric(metrics, ("map", "map50_95"))

            row = {
                "model": model_name,
                "condition": condition,
                "precision": precision,
                "recall": recall,
                "mAP50": map50,
                "mAP50_95": map5095,
            }
            rows.append(row)
            print(
                f"P={precision}, R={recall}, "
                f"mAP50={map50}, mAP50-95={map5095}"
            )

    fieldnames = ["model", "condition", "precision", "recall", "mAP50", "mAP50_95"]
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Calculate relative mAP50 degradation against each model's own clean result.
    clean_map = {
        row["model"]: row["mAP50"]
        for row in rows
        if row["condition"] == "clean" and row["mAP50"] is not None
    }
    degradation_csv = RESULT_ROOT / "robustness_map50_degradation.csv"
    with degradation_csv.open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["model", "condition", "clean_mAP50", "condition_mAP50", "degradation_percent"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            baseline = clean_map.get(row["model"])
            current = row["mAP50"]
            if baseline is None or current is None or baseline == 0:
                degradation = None
            else:
                degradation = (baseline - current) / baseline * 100.0
            writer.writerow({
                "model": row["model"],
                "condition": row["condition"],
                "clean_mAP50": baseline,
                "condition_mAP50": current,
                "degradation_percent": degradation,
            })

    print("\n全部验证完成。")
    print(f"指标表：{output_csv}")
    print(f"mAP50 相对下降表：{degradation_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
