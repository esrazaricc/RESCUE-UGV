from pathlib import Path
import json
import torch
from ultralytics import YOLO

BASE = Path.home() / "rescue_ugv"

DATA = BASE / "data/flir_person_full_v3"
MODEL = BASE / "runs/flir/flir_person_pilot_v2/weights/best.pt"
PROJECT = BASE / "runs/flir"
NAME = "flir_person_full_v3"
OUTPUT = PROJECT / NAME

def video_id(path):
    return path.stem.split("-frame-")[0]

print("=== FLIR V3 EGITIM ON KONTROLU ===", flush=True)

if OUTPUT.exists():
    raise SystemExit(
        "HATA: V3 deney klasoru zaten mevcut. "
        "Onceki calisma korunuyor."
    )

if not MODEL.is_file():
    raise SystemExit("HATA: Pilot V2 agirliklari bulunamadi.")

if not (DATA / "data.yaml").is_file():
    raise SystemExit("HATA: Tam veri YAML dosyasi yok.")

if not torch.cuda.is_available():
    raise SystemExit("HATA: CUDA kullanilamiyor.")

train_images = list((DATA / "images/train").glob("*.jpg"))
val_images = list((DATA / "images/val").glob("*.jpg"))

if len(train_images) != 10742 or len(val_images) != 1144:
    raise SystemExit("HATA: Goruntu sayilari uyusmuyor.")

pilot_dir = BASE / "data/flir_person_pilot/images/train"
pilot_images = list(pilot_dir.glob("*.jpg"))

if not pilot_images:
    raise SystemExit(
        "HATA: Pilot V2 egitim goruntuleri bulunamadi. "
        "Veri sizintisi kontrol edilmeden egitim baslamadi."
    )

pilot_videos = {video_id(p) for p in pilot_images}
val_videos = {video_id(p) for p in val_images}

overlap = pilot_videos & val_videos

print("Pilot egitim goruntusu:", len(pilot_images))
print("Pilot-train / full-val ortak video:", len(overlap))

if overlap:
    print("Ortak videolar:", sorted(overlap)[:10])
    raise SystemExit(
        "DURDURULDU: Pilot model yeni dogrulama "
        "videolarini gormus olabilir. "
        "Once veri ayrimini duzeltmeliyiz."
    )

print("Veri sizintisi on kontrolu: BASARILI")
print("GPU:", torch.cuda.get_device_name(0))
print("Train:", len(train_images))
print("Val:", len(val_images))
print("Baslangic modeli:", MODEL)
print("Epoch: 20")
print("Batch: 2")
print("Goruntu boyutu: 640")
print("Egitim basliyor...\n", flush=True)

model = YOLO(str(MODEL))

model.train(
    data=str(DATA / "data.yaml"),
    epochs=20,
    patience=7,
    imgsz=640,
    batch=2,
    device=0,
    workers=2,
    amp=True,
    cache=False,
    optimizer="AdamW",
    lr0=0.001,
    seed=42,
    deterministic=True,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.1,
    close_mosaic=5,
    project=str(PROJECT),
    name=NAME,
    exist_ok=False,
    plots=False,
    save=True,
    save_period=5,
    val=True
)

best = OUTPUT / "weights/best.pt"

if not best.is_file():
    raise SystemExit("HATA: best.pt olusturulamadi.")

print("\n=== EN IYI V3 MODELININ DOGRULANMASI ===")

trained_model = YOLO(str(best))

metrics = trained_model.val(
    data=str(DATA / "data.yaml"),
    split="val",
    imgsz=640,
    batch=2,
    device=0,
    workers=2,
    plots=False,
    verbose=False
)

result = {
    "model": str(best),
    "precision": float(metrics.box.mp),
    "recall": float(metrics.box.mr),
    "map50": float(metrics.box.map50),
    "map50_95": float(metrics.box.map)
}

(OUTPUT / "final_metrics.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n=== FLIR V3 EGITIM SONUCLARI ===")
print(f"Precision: %{result['precision'] * 100:.2f}")
print(f"Recall: %{result['recall'] * 100:.2f}")
print(f"mAP50: %{result['map50'] * 100:.2f}")
print(f"mAP50-95: %{result['map50_95'] * 100:.2f}")
print("Model:", best)
print("Sonuclar:", OUTPUT / "final_metrics.json")
print("Pilot V1 ve V2 korundu.")
print("Robot hareket ettirilmedi.")
