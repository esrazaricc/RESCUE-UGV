from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import torch

BASE = Path.home() / "rescue_ugv"

MODEL = BASE / "runs/flir/flir_person_full_v3/weights/best.pt"
DATA = BASE / "data/flir_person_full_v3"
IMAGES = DATA / "images/val"
LABELS = DATA / "labels/val"

THRESHOLDS = [0.10, 0.25, 0.40, 0.60]

if not MODEL.is_file():
    raise SystemExit("HATA: FLIR V3 modeli bulunamadi.")

if not torch.cuda.is_available():
    raise SystemExit("HATA: CUDA bulunamadi.")

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection
    return intersection / union if union else 0

def ground_truth(path, width, height):
    label = LABELS / (Path(path).stem + ".txt")
    boxes = []

    for line in label.read_text().splitlines():
        p = line.split()

        if len(p) != 5 or p[0] != "0":
            continue

        x, y, w, h = map(float, p[1:])

        boxes.append((
            (x-w/2)*width,
            (y-h/2)*height,
            (x+w/2)*width,
            (y+h/2)*height
        ))

    return boxes

def match_predictions(gt, predictions, threshold):
    matched = set()
    false_positives = 0

    for confidence, pred in predictions:
        if confidence < threshold:
            continue

        best = -1
        best_iou = 0.50

        for j, truth in enumerate(gt):
            if j in matched:
                continue

            score = iou(pred, truth)

            if score >= best_iou:
                best_iou = score
                best = j

        if best >= 0:
            matched.add(best)
        else:
            false_positives += 1

    return len(matched), false_positives

model = YOLO(str(MODEL))

results = model.predict(
    source=str(IMAGES),
    stream=True,
    imgsz=640,
    batch=2,
    conf=0.05,
    iou=0.70,
    device=0,
    verbose=False
)

stats = {
    t: defaultdict(int)
    for t in THRESHOLDS
}

seen = 0
total_people = 0

print("=== FLIR V3 GUVEN ESIGI ANALIZI ===")
print("Model: FLIR V3")
print("Goruntu: 1144")
print("IoU esigi: 0.50")
print("Guven esikleri:", THRESHOLDS)
print("Analiz basladi.", flush=True)

for result in results:
    seen += 1

    height, width = result.orig_shape
    gt = ground_truth(result.path, width, height)

    total_people += len(gt)

    predictions = []

    for box in result.boxes:
        if int(box.cls.item()) == 0:
            predictions.append((
                float(box.conf.item()),
                box.xyxy[0].cpu().tolist()
            ))

    predictions.sort(
        key=lambda x: x[0],
        reverse=True
    )

    for threshold in THRESHOLDS:
        tp, fp = match_predictions(
            gt, predictions, threshold
        )

        stats[threshold]["TP"] += tp
        stats[threshold]["FP"] += fp
        stats[threshold]["FN"] += len(gt) - tp

        if not gt:
            stats[threshold]["NEG_FP"] += fp

    if seen % 200 == 0 or seen == 1144:
        print(f"Incelenen: {seen}/1144", flush=True)

if seen != 1144 or total_people != 4470:
    raise SystemExit("HATA: Dogrulama sayilari uyusmuyor.")

print("\n=== GUVEN ESIGI KARSILASTIRMASI ===")

for threshold in THRESHOLDS:
    s = stats[threshold]

    tp = s["TP"]
    fp = s["FP"]
    fn = s["FN"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n--- ESİK {threshold:.2f} ---")
    print("Dogru insan tespiti (TP):", tp)
    print("Kacirilan insan (FN):", fn)
    print("Yanlis tespit (FP):", fp)
    print("Bos goruntulerde yanlis kutu:", s["NEG_FP"])
    print(f"Precision: %{precision*100:.2f}")
    print(f"Recall: %{recall*100:.2f}")
    print(f"F1: %{f1*100:.2f}")

print("\n=== ANALIZ TAMAMLANDI ===")
print("Sonuclar yalnizca FLIR dogrulama kumesine aittir.")
print("Bagimsiz enkaz testi yapilmadi.")
print("Model agirliklari degistirilmedi.")
print("Robot hareket ettirilmedi.")
