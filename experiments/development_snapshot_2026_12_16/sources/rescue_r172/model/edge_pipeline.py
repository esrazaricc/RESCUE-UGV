"""Gemstone kart hattinin bagimsiz kopyasi (ROS dugumu disaridan dosya okumasin diye).

pre() ve boxes(), RESCUE-UGV deposundaki gemstone/pilot/edge_test.py ile ayni islemi yapar:
320x320 (veya imgsz) letterbox, gri 114 dolgu, /255, ham cikti [1,5,N], guven esigi, acgozlu NMS, en fazla 20 kutu.
Tek fark: NMS IoU esigi parametredir (kartta 0.45 sabit). Esdegerlik testi: tests/test_edge_equivalence.py
"""
import numpy as np


def pre(image, size=320):
    from PIL import Image
    w, h = image.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255), (r, left, top, w, h)


def boxes(raw, meta, conf=0.65, nms_iou=0.45):
    a = np.asarray(raw)
    if a.ndim != 3 or a.shape[0] != 1 or a.shape[1] != 5 or not np.isfinite(a).all():
        raise ValueError(f"Unexpected raw output: {a.shape}")
    a = a[0].T
    a = a[(a[:, 4] >= conf) & (a[:, 2] > 0) & (a[:, 3] > 0)]
    xy = np.column_stack((a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2))
    r, l, t, w, h = meta
    xy[:, [0, 2]] = np.clip((xy[:, [0, 2]] - l) / r, 0, w)
    xy[:, [1, 3]] = np.clip((xy[:, [1, 3]] - t) / r, 0, h)
    area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
    order = np.argsort(-a[:, 4])
    result = []
    while len(order) and len(result) < 20:
        i = order[0]
        order = order[1:]
        if area[i] <= 0:
            continue
        result.append({"xyxy": xy[i].tolist(), "confidence": float(a[i, 4])})
        inter = np.maximum(0, np.minimum(xy[i, 2:], xy[order, 2:]) - np.maximum(xy[i, :2], xy[order, :2])).prod(1)
        order = order[inter / np.maximum(area[i] + area[order] - inter, 1e-9) <= nms_iou]
    return result


class OnnxVictimModel:
    """ONNX Runtime CPU, kartla ayni thread ayari."""

    def __init__(self, onnx_path, imgsz=320, threads=2):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        self.s = ort.InferenceSession(str(onnx_path), sess_options=o, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        if list(self.inp.shape) != [1, 3, imgsz, imgsz]:
            raise ValueError(f"ONNX girdi boyutu {self.inp.shape} != [1,3,{imgsz},{imgsz}]")
        self.imgsz = imgsz
        self.s.run(None, {self.inp.name: np.zeros((1, 3, imgsz, imgsz), np.float32)})

    def __call__(self, pil_image, conf, nms_iou):
        x, meta = pre(pil_image, self.imgsz)
        return boxes(self.s.run(None, {self.inp.name: x})[0], meta, conf, nms_iou)
