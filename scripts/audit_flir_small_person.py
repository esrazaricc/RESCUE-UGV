from pathlib import Path
from collections import Counter
from ultralytics import YOLO
import torch

BASE = Path.home() / "rescue_ugv"
DATA = BASE / "data/flir_person_full_v3"
IMAGES = DATA / "images/val"
LABELS = DATA / "labels/val"

MODELS = {
    "V2": BASE / "runs/flir/flir_person_pilot_v2/weights/best.pt",
    "V3": BASE / "runs/flir/flir_person_full_v3/weights/best.pt",
}

def size_group(box):
    x1, y1, x2, y2 = box
    area = max(0, x2-x1) * max(0, y2-y1)
    if area < 32**2:
        return "KUCUK"
    if area < 96**2:
        return "ORTA"
    return "BUYUK"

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
        values = line.split()

        if len(values) != 5 or values[0] != "0":
            continue

        x, y, w, h = map(float, values[1:])

        boxes.append((
            (x-w/2)*width,
            (y-h/2)*height,
            (x+w/2)*width,
            (y+h/2)*height
        ))

    return boxes

if not torch.cuda.is_available():
    raise SystemExit("CUDA bulunamadi.")

if len(list(IMAGES.glob("*.jpg"))) != 1144:
    raise SystemExit("Dogrulama goruntu sayisi hatali.")

print("=== FLIR KUCUK INSAN ANALIZI ===")
print("Goruntu: 1144")
print("Confidence esigi: 0.25")
print("Dogru eslesme IoU esigi: 0.50")
print("Boyutlar orijinal goruntu piksel alanina gore.")
print(flush=True)

for name, model_path in MODELS.items():
    if not model_path.is_file():
        raise SystemExit(f"Model bulunamadi: {model_path}")

    model = YOLO(str(model_path))

    total = Counter()
    correct = Counter()
    false_positive = 0
    negative_false_positive = 0
    seen = 0
    hard_examples = []

    results = model.predict(
        source=str(IMAGES),
        stream=True,
        imgsz=640,
        batch=2,
        device=0,
        conf=0.25,
        iou=0.70,
        verbose=False
    )

    for result in results:
        seen += 1
        height, width = result.orig_shape
        gt = ground_truth(result.path, width, height)

        predictions = []

        for box in result.boxes:
            if int(box.cls.item()) != 0:
                continue
            predictions.append((
                float(box.conf.item()),
                box.xyxy[0].cpu().tolist()
            ))

        predictions.sort(reverse=True, key=lambda p: p[0])

        for box in gt:
            total[size_group(box)] += 1

        matched = set()

        for confidence, pred in predictions:
            best_index = -1
            best_iou = 0.50

            for j, truth in enumerate(gt):
                if j in matched:
                    continue

                score = iou(pred, truth)

                if score >= best_iou:
                    best_iou = score
                    best_index = j

            if best_index >= 0:
                matched.add(best_index)
                correct[size_group(gt[best_index])] += 1
            else:
                false_positive += 1

                if not gt:
                    negative_false_positive += 1

        misses = len(gt) - len(matched)

        if misses:
            hard_examples.append((
                misses,
                Path(result.path).name
            ))

    print(f"\n=== {name} SONUCLARI ===")
    print("Incelenen goruntu:", seen)

    all_total = sum(total.values())
    all_correct = sum(correct.values())

    for group in ("KUCUK", "ORTA", "BUYUK"):
        n = total[group]
        hit = correct[group]
        recall = 100*hit/n if n else 0

        print(
            f"{group:5} | "
            f"Dogru: {hit}/{n} | "
            f"Recall: %{recall:.2f}"
        )

    recall = 100*all_correct/all_total if all_total else 0

    print("Toplam etiketli insan:", all_total)
    print("Eslesen insan:", all_correct)
    print("Eslesmeyen tahmin (FP):", false_positive)
    print(
        "Bos etiketli goruntulerde FP:",
        negative_false_positive
    )
    print("Bu esikte insan recall:", f"%{recall:.2f}")

    print("En cok insan kacirilan 5 goruntu:")
    for misses, filename in sorted(
        hard_examples, reverse=True
    )[:5]:
        print(f"  {misses} kacirilan | {filename}")

    if seen != 1144 or all_total != 4470:
        raise SystemExit("Dogrulama sayilari uyusmuyor.")

print("\n=== ANALIZ TAMAMLANDI ===")
print("Bu sonuclar conf=0.25 ve IoU=0.50 icindir.")
print("mAP veya bagimsiz enkaz basarisi degildir.")
print("Modeller degistirilmedi.")
print("Robot hareket ettirilmedi.")
