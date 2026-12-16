#!/usr/bin/env python3
"""Hava alternatif ONNX dosyalarını üretir (yeniden eğitim YOK; mevcut hava_yolo11n_640.pt ağırlıkları).

* .pt, V3 projesinden models/hava_alternatifler/ altına KOPYALANIR ve dışa aktarım kopyadan yapılır
  (ultralytics .onnx'i .pt'nin yanına yazar; V3'teki FP32 model dosyalarına dokunulmaz).
* 480/416/320 ve kırpma için 160 girişli statik ONNX (opset 12, nms=False, simplify) — V3 ile aynı ayarlar.
* 640 INT8: onnxruntime statik nicemleme, QDQ, kanal başına ağırlık. Kalibrasyon YALNIZ V3 hava EĞİTİM
  görüntülerinden (dataset_hava/train) 128 görüntü; hiçbir test görüntüsü kullanılmaz.
"""
import json
import random
import shutil

import numpy as np
from PIL import Image

from edge_pipeline import pre
from paths import ROOT, V3_PROJECT

EXCLUDED = []
ALT = ROOT / "models/hava_alternatifler"
SRC_PT = V3_PROJECT / "models/hava_yolo11n_640.pt"
SRC_ONNX = V3_PROJECT / "models/hava_yolo11n_640.onnx"


def export(sz):
    from ultralytics import YOLO
    work = ALT / f"_kaynak_{sz}.pt"
    shutil.copy2(SRC_PT, work)
    out = YOLO(str(work)).export(format="onnx", imgsz=sz, opset=12, nms=False, simplify=True, dynamic=False)
    shutil.move(out, ALT / f"hava_{sz}.onnx")
    work.unlink()


def int8():
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    imgs = sorted((V3_PROJECT / "dataset_hava/train/images").glob("*.png"))
    random.Random(7).shuffle(imgs)
    calib = imgs[:128]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {"images": pre(Image.open(p).convert("RGB"), 640)[0]}

    import onnx
    from onnx import version_converter
    op13 = ALT / "_hava_640_op13.onnx"         # kanal başına DequantizeLinear (axis) opset >= 13 ister; kopya üzerinde
    onnx.save(version_converter.convert_version(onnx.load(str(SRC_ONNX)), 13), str(op13))
    prep = ALT / "_hava_640_prep.onnx"
    quant_pre_process(str(op13), str(prep))
    op13.unlink()
    # Çıkış başının kod çözme düğümleri (DFL, sigmoid, kutu aritmetiği, concat) nicemlenmez: kutu koordinatı (0-640)
    # ile skor (0-1) aynı tensörde birleştiğinden tek ölçekli uint8 skorları sıfırlar. Tüm Conv katmanları INT8.
    head = onnx.load(str(prep)).graph.node
    excl = [n.name for n in head if n.name.startswith("/model.23/") and n.op_type != "Conv"]
    quantize_static(str(prep), str(ALT / "hava_640_int8.onnx"), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=excl)
    global EXCLUDED
    EXCLUDED = excl
    prep.unlink()
    return [p.name for p in calib]


def main():
    import sys
    ALT.mkdir(parents=True, exist_ok=True)
    if "--yalniz-int8" not in sys.argv:
        for sz in (480, 416, 320, 160):
            export(sz)
    calib = int8()
    (ALT / "alternatifler.json").write_text(json.dumps({
        "kaynak_agirlik": str(SRC_PT), "kaynak_onnx": str(SRC_ONNX), "yeniden_egitim": False,
        "int8": {"yontem": "opset 12 -> 13 (yalniz kopya), onnxruntime quantize_static, QDQ, per_channel, aktivasyon QUInt8, agirlik QInt8",
                 "kalibrasyon_kaynagi": "V3 dataset_hava/train (egitim)",
                 "nicemlenmeyen_dugumler": EXCLUDED, "kalibrasyon_goruntuleri": calib}},
        indent=1, ensure_ascii=False))
    print("OK", sorted(p.name for p in ALT.glob("*.onnx")))


if __name__ == "__main__":
    main()
