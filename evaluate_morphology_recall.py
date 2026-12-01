from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ===== 路径 =====
root = Path(r"D:\Ultralytics\Ultralytics_Z\dataset2")
img_dir = root / "images" / "test"
lbl_dir = root / "labels" / "test"

names = ["2#-open", "cords_defects", "impurity", "belt_cuobian"]

# ===== 参数 =====
IMG_SIZE = 640
CONF = 0.25          # 召回统计的置信度阈值
IOU_MATCH = 0.5      # GT 与预测匹配的 IoU
THIN_RATIO = 3.0     # 长宽比 >= 3 算细长

# ===== 工具 =====
def load_gt(img_path):
    im = cv2.imread(str(img_path))
    if im is None:
        return None
    H, W = im.shape[:2]
    lbl = lbl_dir / (img_path.stem + ".txt")
    if not lbl.exists():
        return None

    boxes, classes, ratios = [], [], []
    for line in lbl.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, x, y, w, h = map(float, parts)
        bw, bh = w * W, h * H
        x1 = (x - w / 2) * W
        y1 = (y - h / 2) * H
        boxes.append([x1, y1, x1 + bw, y1 + bh])
        classes.append(int(c))
        ratios.append(max(bw, bh) / max(min(bw, bh), 1e-6))
    return boxes, classes, ratios


def iou(a, b):
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def match_one(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes):
    """返回被匹配到的 GT 索引集合"""
    order = np.argsort(-pred_scores)
    matched = set()
    for i in order:
        best_j, best_iou = -1, IOU_MATCH
        for j, gt_c in enumerate(gt_classes):
            if j in matched or gt_c != pred_classes[i]:
                continue
            v = iou(pred_boxes[i], gt_boxes[j])
            if v >= best_iou:
                best_iou = v
                best_j = j
        if best_j >= 0:
            matched.add(best_j)
    return matched


def eval_model(weight, tag):
    model = YOLO(weight)

    # group -> [matched, total]
    stats = {"thin": [0, 0], "compact": [0, 0]}
    # (class, group) -> [matched, total]
    per_class = {(c, g): [0, 0] for c in range(4) for g in ("thin", "compact")}

    for img_path in sorted(img_dir.glob("*")):
        gt = load_gt(img_path)
        if gt is None:
            continue
        gt_boxes, gt_classes, gt_ratios = gt

        r = model.predict(str(img_path), imgsz=IMG_SIZE, conf=CONF,
                          iou=0.7, max_det=300, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy()
        ps = r.boxes.conf.cpu().numpy()
        pc = r.boxes.cls.cpu().numpy().astype(int)

        matched = match_one(pb, ps, pc, gt_boxes, gt_classes)

        for j, (c, ratio) in enumerate(zip(gt_classes, gt_ratios)):
            g = "thin" if ratio >= THIN_RATIO else "compact"
            stats[g][1] += 1
            per_class[(c, g)][1] += 1
            if j in matched:
                stats[g][0] += 1
                per_class[(c, g)][0] += 1

    print(f"\n===== {tag} =====")
    for g in ("thin", "compact"):
        m, t = stats[g]
        print(f"{g:8s}: {m}/{t} = {m / max(t, 1) * 100:.2f}%")

    print("per-class:")
    for c in range(4):
        for g in ("thin", "compact"):
            m, t = per_class[(c, g)]
            if t == 0:
                continue
            print(f"  {names[c]:12s} {g:8s}: {m}/{t} = {m / max(t, 1) * 100:.2f}%")

    return stats, per_class


if __name__ == "__main__":
    weights = {
        "YOLO26n": r"D:\Ultralytics\Ultralytics_Z\runs\detect\train\exp\weights\best.pt",
        "MT-NET": r"D:\Ultralytics\Ultralytics_Z\runs\detect\train\exp5\weights\best.pt",
    }
    for tag, w in weights.items():
        eval_model(w, tag)