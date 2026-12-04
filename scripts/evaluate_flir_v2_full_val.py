from pathlib import Path
import json
import torch
from ultralytics import YOLO

BASE = Path.home() / "rescue_ugv"

MODEL = (
    BASE / "runs/flir/flir_person_pilot_v2/weights/best.pt"
)

DATA = (
    BASE / "data/flir_person_full_v3/data.yaml"
)

PROJECT = BASE / "runs/flir"
NAME = "pilot_v2_full_validation"
OUTPUT = PROJECT / NAME

if not MODEL.is_file():
    raise SystemExit("HATA: Pilot V2 modeli bulunamadi.")

if not DATA.is_file():
    raise SystemExit("HATA: Tam FLIR data.yaml bulunamadi.")

if OUTPUT.exists():
    raise SystemExit(
        "HATA: Degerlendirme klasoru zaten mevcut. "
        "Onceki deney korunuyor."
    )

if not torch.cuda.is_available():
    raise SystemExit("HATA: CUDA kullanilamiyor.")

print("=== FLIR PILOT V2 TAM DOGRULAMA ===", flush=True)
print("Model:", MODEL)
print("Veri:", DATA)
print("GPU:", torch.cuda.get_device_name(0))
print("Goruntu boyutu: 640")
print("Batch: 2")
print("Dogrulama goruntusu: 1144")
print("Model yeniden egitilmeyecek.\n", flush=True)

model = YOLO(str(MODEL))

metrics = model.val(
    data=str(DATA),
    split="val",
    imgsz=640,
    batch=2,
    device=0,
    workers=2,
    project=str(PROJECT),
    name=NAME,
    exist_ok=False,
    plots=False,
    verbose=False
)

results = {
    "model": str(MODEL),
    "data": str(DATA),
    "precision": float(metrics.box.mp),
    "recall": float(metrics.box.mr),
    "map50": float(metrics.box.map50),
    "map50_95": float(metrics.box.map),
}

OUTPUT.mkdir(parents=True, exist_ok=True)

(OUTPUT / "baseline_metrics.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== FLIR V2 YENI VERI SONUCLARI ===")
print(f"Precision: %{results['precision'] * 100:.2f}")
print(f"Recall: %{results['recall'] * 100:.2f}")
print(f"mAP50: %{results['map50'] * 100:.2f}")
print(f"mAP50-95: %{results['map50_95'] * 100:.2f}")
print("Sonuc klasoru:", OUTPUT)
print("Eski modeller korundu.")
print("Model egitilmedi.")
print("DOGRULAMA TAMAMLANDI.")
