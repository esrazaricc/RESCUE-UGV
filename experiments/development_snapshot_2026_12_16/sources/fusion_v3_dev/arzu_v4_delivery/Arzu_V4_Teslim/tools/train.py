#!/usr/bin/env python3
"""Eğitim + ONNX dışa aktarma (kartla aynı ayar: opset 12, nms=False, sabit giriş).

V3 (kara, 320):  python train.py --name v3_kara_320 --data dataset_v3_egitim/data.yaml --imgsz 320 \
                   --init <V2 .pt> --epochs 60
Hava (640):      python train.py --name hava_yolo11n_640 --data dataset_hava/data.yaml --imgsz 640 \
                   --init <yolo11n.pt (COCO)> --epochs 100 --flipud 0.5
V2 dosyalarına dokunulmaz: --init yalnız okunur, çıktılar models/<name>.{pt,onnx}.
"""
import argparse
import json
import shutil

from paths import ROOT, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--flipud", type=float, default=0.0)
    a = ap.parse_args()
    from ultralytics import YOLO
    data = ROOT / a.data
    m = YOLO(a.init)
    m.train(data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, patience=25, seed=0, deterministic=True,
            workers=4, project=str(ROOT / "runs"), name=a.name, exist_ok=True, plots=True, device=0, verbose=False,
            flipud=a.flipud)
    best = ROOT / "runs" / a.name / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    pt = ROOT / "models" / f"{a.name}.pt"
    shutil.copy2(best, pt)
    onnx = YOLO(str(pt)).export(format="onnx", imgsz=a.imgsz, opset=12, nms=False, simplify=True, dynamic=False)
    shutil.move(onnx, ROOT / "models" / f"{a.name}.onnx")
    info = {"name": a.name, "pt": rel(pt), "onnx": f"models/{a.name}.onnx", "data": a.data, "imgsz": a.imgsz,
            "init_weights": a.init.split("/")[-1], "epochs": a.epochs, "batch": a.batch, "flipud": a.flipud,
            "run": f"runs/{a.name}"}
    (ROOT / "models" / f"{a.name}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print("EGITIM_BITTI", json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
